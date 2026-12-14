package recommendation

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window

object ItemBasedCF {

  // Compute item-item similarity using cosine similarity
  def computeItemSimilarity(train: DataFrame, minCommon: Int = 1): DataFrame = {
    require(minCommon >= 1, "minCommon must be at least 1")
    // Extract positive feedback（ratings >= 4.0）
    val positive = train.filter(col("rating") >= 4.0).select("userId", "movieId").distinct()

    // Generate movie pairs
    val pairs = positive.as("a").join(positive.as("b"),
      col("a.userId") === col("b.userId") && col("a.movieId") < col("b.movieId"))
      .select(col("a.userId"), col("a.movieId").as("movieA"),col("b.movieId").as("movieB"))

    // Count cooccurences for each movie pair
    val common = pairs.groupBy("movieA", "movieB").agg(count("*").as("numCommon"))
      .filter(col("numCommon") >= minCommon)

    // Count total likes for each movie
    val movieCounts = positive.groupBy("movieId").agg(count("*").as("numLikes"))

    // Calculate cosine similarity
    val similarities = common.join(
      movieCounts
        .withColumnRenamed("movieId", "movieA")
        .withColumnRenamed("numLikes", "numLikesA"), Seq("movieA"))
      .join(
        movieCounts
        .withColumnRenamed("movieId", "movieB")
        .withColumnRenamed("numLikes", "numLikesB"),Seq("movieB"))
        .withColumn("similarity", col("numCommon") / sqrt(col("numLikesA") * col("numLikesB")))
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

      require(alpha > 0.0 && !alpha.isInfinity && !alpha.isNaN, "alpha must be a finite positive number")

      println(s"Similarity weighting alpha: $alpha")
      require(beta >= 0.0 && !beta.isInfinity && !beta.isNaN, "beta must be a finite non-negative number")

      println(s"Popularity penalty beta: $beta")
      require(n > 0, "Number of similar items must be positive")
      require(minCommon >= 1, "minCommon must be at least 1")
      println(s"Top-N similar items: $n")
      println(s"Minimum common users: $minCommon")

      val start = System.nanoTime()

      val similarities = computeItemSimilarity(train, minCommon).cache()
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