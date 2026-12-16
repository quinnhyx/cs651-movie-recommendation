package recommendation

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window

object ItemBasedCF {

  // Compute item-item similarity using cosine similarity
  
def computeItemSimilarity(train: DataFrame, minCommon: Int = 1, weighted: Boolean = false,  pairStrategy: String = "self_join"): DataFrame = {
  require(minCommon >= 1, "minCommon must be at least 1")
  require(pairStrategy == "self_join" || pairStrategy == "grouped", "pairStrategy must be self_join or grouped")

  // Positive feedback
  val positive = train
    .filter(col("rating") >= 4.0)
    .select("userId", "movieId")
    .distinct()

  // Assign a weight to each user's positive feedback
  val likes =
    if (weighted) {
      val numUsers = train.select("userId").distinct().count()

      val userActivity = positive
        .groupBy("userId")
        .agg(count("*").as("numLiked"))

      val userWeights = userActivity
        .withColumn(
          "w2",
          pow(
            log(
              lit(1.0) +
              lit(numUsers.toDouble) /
              (lit(1.0) + col("numLiked"))
            ),
            lit(2.0)
          )
        )
        .select("userId", "w2")

      positive.join(userWeights, Seq("userId"))
    } else {
      positive.withColumn("w2", lit(1.0))
    }

  // Generate undirected movie pairs
  val pairs =
    if (pairStrategy == "grouped") {
      // Collect each user's positively rated movies into a sorted array.
      val grouped = likes
        .groupBy("userId")
        .agg(
          sort_array(
            collect_list(
              struct(
                col("movieId"),
                col("w2")
              )
            )
          ).as("movies")
        )
        .filter(size(col("movies")) >= 2)

      // Enumerate the first movie in each pair.
      val firstMovies = grouped
        .select(
          col("movies"),
          posexplode(col("movies")).as(
            Seq("idx", "a")
          )
        )

      // For each first movie, generate pairs with movies appearing later in the same array.
      val generatedPairs = firstMovies
        .withColumn(
          "b",
          explode(
            slice(
              col("movies"),
              col("idx") + lit(2),
              size(col("movies"))
            )
          )
        )

      generatedPairs
        .select(
          col("a.movieId").as("movieA"),
          col("b.movieId").as("movieB"),
          col("a.w2").as("w2")
        )

    } else {
      // Original V5: Self-Join pair generation
      likes.as("a")
        .join(
          likes.as("b"),
          col("a.userId") === col("b.userId") &&
          col("a.movieId") < col("b.movieId")
        )
        .select(
          col("a.movieId").as("movieA"),
          col("b.movieId").as("movieB"),
          col("a.w2").as("w2")
        )
    }


  // Count common users and weighted overlap
  val common = pairs
    .groupBy("movieA", "movieB")
    .agg(
      count("*").as("numCommon"),
      sum("w2").as("weightedCommon")
    )
    .filter(col("numCommon") >= minCommon)

  // Compute weighted squared norms for each movie
  val movieNorms = likes
    .groupBy("movieId")
    .agg(sum("w2").as("norm2"))

  val normA = movieNorms
    .select(
      col("movieId").as("movieA"),
      col("norm2").as("normA")
    )

  val normB = movieNorms
    .select(
      col("movieId").as("movieB"),
      col("norm2").as("normB")
    )

  // Weighted cosine similarity
  val similarities = common
    .join(normA, Seq("movieA"))
    .join(normB, Seq("movieB"))
    .withColumn(
      "similarity",
      col("weightedCommon") /
        sqrt(col("normA") * col("normB"))
    )
    .select("movieA", "movieB", "similarity")

  similarities
}


  // Select top-N similar movies for each movie
  def selectSimilarItems(similarities: DataFrame, n: Int = 50): DataFrame = {
    // Convert undirected movie pairs to directed pairs
    val forward = similarities.select(
      col("movieA").as("movieId"),
      col("movieB").as("similarMovieId"),
      col("similarity"))

    val backward = similarities.select(
      col("movieB").as("movieId"),
      col("movieA").as("similarMovieId"),
      col("similarity"))

    val directed = forward.union(backward)
    // Select Top-N similar movies for each movie
    val window = Window
      .partitionBy("movieId")
      .orderBy(desc("similarity"), asc("similarMovieId"))

    val ranked = directed
      .withColumn("rank", row_number().over(window))
      .filter(col("rank") <= n)
      .drop("rank")
    ranked
  }

  // Generate candidate movies for each user based on their liked movies and similar items
  def generateCandidates(train: DataFrame, similarItems: DataFrame, beta: Double = 0.0, alpha: Double = 1.0): DataFrame = {
    require(beta >= 0.0 && !beta.isInfinity && !beta.isNaN, "beta must be a finite non-negative number")
    require(alpha > 0.0 && !alpha.isInfinity && !alpha.isNaN, "alpha must be a finite positive number")
    // Extract positive feedback
    val userLikedMovies = train.filter(col("rating") >= 4.0).select("userId", "movieId").distinct()

    // Generate candidate movies
    val candidates = userLikedMovies
      .join(similarItems, Seq("movieId"))
      .select(col("userId"), col("similarMovieId").as("movieId"), col("similarity"))

    // Aggregate similarity scores
    val scored = candidates.groupBy("userId", "movieId").agg(sum(pow(col("similarity"), lit(alpha))).as("score"))

    // Count positive ratings for each movie
    val moviePopularity = train
      .filter(col("rating") >= 4.0)
      .groupBy("movieId")
      .agg(countDistinct("userId").as("popularity"))

    // Apply popularity penalty to candidate scores
    val adjusted = scored
      .join(moviePopularity, Seq("movieId"))
      .withColumn(
      "score",
      col("score") / pow(col("popularity"), lit(beta)))
      .drop("popularity")

    // Exclude previously rated movies
    val unseen = adjusted.join(
      train.select("userId", "movieId"), Seq("userId", "movieId"),"left_anti")
    unseen
  }

  // Rank candidate movies for each user and return top-K recommendations
  def rankCandidates(candidates: DataFrame, k: Int = 10): DataFrame = {
    val window = Window
      .partitionBy("userId")
      .orderBy(desc("score"), asc("movieId"))

    val ranked = candidates
      .withColumn("rank", row_number().over(window))
      .filter(col("rank") <= k)
      .select("userId", "movieId", "score", "rank")
    ranked
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("Item-Based Collaborative Filtering")
      .getOrCreate()

    try {
      // Choose validation or test split
      val mode = args.headOption.getOrElse("validation")

      require(
        mode == "validation" || mode == "test",
        "Mode must be validation or test")

      val (trainPath, evalPath) =
        if (mode == "validation")
          ("data/splits/tuning_train", "data/splits/validation")
        else
          ("data/splits/train", "data/splits/test")

    
      val train = spark.read.parquet(trainPath)
      val evaluation = spark.read.parquet(evalPath)

      val n = if (args.length >= 2) args(1).toInt else 20
      val minCommon = if (args.length >= 3) args(2).toInt else 5
      val beta = if (args.length >= 4) args(3).toDouble else 0.0
      val alpha = if (args.length >= 5) args(4).toDouble else 1.0
      val weighted = if (args.length >= 6) args(5).toBoolean else false
      val pairStrategy = if (args.length >= 7) args(6) else "self_join"

      println(s"Pair generation strategy: $pairStrategy")
      println(s"User activity-weighted cosine: $weighted")
      require(alpha > 0.0 && !alpha.isInfinity && !alpha.isNaN, "alpha must be a finite positive number")

      println(s"Similarity weighting alpha: $alpha")
      require(beta >= 0.0 && !beta.isInfinity && !beta.isNaN, "beta must be a finite non-negative number")

      println(s"Popularity penalty beta: $beta")
      require(n > 0, "Number of similar items must be positive")
      require(minCommon >= 1, "minCommon must be at least 1")
      println(s"Top-N similar items: $n")
      println(s"Minimum common users: $minCommon")

      val start = System.nanoTime()

      val similarities = computeItemSimilarity(train, minCommon, weighted, pairStrategy).cache()
      println(s"Similarity pairs: ${similarities.count()}")
      println(f"similarityTimeSeconds: ${(System.nanoTime() - start) / 1e9}%.3f")

      val neighborStart = System.nanoTime()      
      val similarItems = selectSimilarItems(similarities, n).cache()
      println(s"Selected item neighbors: ${similarItems.count()}")
      println(f"neighborSelectionTimeSeconds: ${(System.nanoTime() - neighborStart) / 1e9}%.3f")

      val candidateStart = System.nanoTime()

      val candidates = generateCandidates(train, similarItems, beta, alpha).cache()
      println(s"Candidate pairs: ${candidates.count()}")
      println(f"candidateGenerationTimeSeconds: ${(System.nanoTime() - candidateStart) / 1e9}%.3f")

      val rankingStart = System.nanoTime()

      val recommendations = rankCandidates(candidates, 10).cache()
      println(s"Final recommendations: ${recommendations.count()}")
      println(f"rankingTimeSeconds: ${(System.nanoTime() - rankingStart) / 1e9}%.3f")
      println(s"Distinct recommended movies: ${recommendations.select("movieId").distinct().count()}")

      println(f"recommendationTimeSeconds: ${(System.nanoTime() - start) / 1e9}%.3f")

      Evaluator.evaluate(recommendations, evaluation, k = 10, relevantThreshold = 4.0).show(false)
      recommendations.unpersist()
      candidates.unpersist()
      similarItems.unpersist()
      similarities.unpersist()

    } finally {
      spark.stop()
    }
  }
}