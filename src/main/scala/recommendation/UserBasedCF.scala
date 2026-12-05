package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.SparkSession

object UserBasedCF {

  def computeSimilarity(
      train: DataFrame,
      minCommonMovies: Int = 5,
      method: String = "cosine"
  ): DataFrame = {

    require(
      minCommonMovies > 0,
      "minCommonMovies must be positive"
    )

    val ratings = method match {

      case "cosine" =>
        train.withColumn(
          "similarityRating",
          col("rating")
        )

      case "centered_cosine" =>
        val userMeans = train
          .groupBy("userId")
          .agg(avg("rating").as("meanRating"))

        train
          .join(userMeans, Seq("userId"), "inner")
          .withColumn(
            "similarityRating",
            col("rating") - col("meanRating")
          )

      case _ =>
        throw new IllegalArgumentException(
          s"Invalid similarity method: $method"
        )
    }

    // Find co-rated movies
    val pairs = ratings.as("a")
      .join(
        ratings.as("b"),
        col("a.movieId") === col("b.movieId") &&
        col("a.userId") < col("b.userId")
      )
      .select(
        col("a.userId").as("userA"),
        col("b.userId").as("userB"),
        col("a.similarityRating").as("ratingA"),
        col("b.similarityRating").as("ratingB")
      )

    // Compute similarity
    val agg = pairs
      .groupBy("userA", "userB")
      .agg(
        count("*").as("numCommon"),
        sum(col("ratingA") * col("ratingB")).as("dotProduct"),
        sum(col("ratingA") * col("ratingA")).as("normA"),
        sum(col("ratingB") * col("ratingB")).as("normB")
      )
      .filter(col("numCommon") >= minCommonMovies)
      .filter(col("normA") > 0 && col("normB") > 0)
      .withColumn(
        "similarity",
        col("dotProduct") /
          (sqrt(col("normA")) * sqrt(col("normB")))
      )
      .filter(col("similarity") > 0)
      .select("userA", "userB", "similarity", "numCommon")

    // Generate bidirectional similarities
    val forward = agg.select(
      col("userA").as("userId"),
      col("userB").as("neighborId"),
      col("similarity"),
      col("numCommon")
    )

    val backward = agg.select(
      col("userB").as("userId"),
      col("userA").as("neighborId"),
      col("similarity"),
      col("numCommon")
    )

    forward.union(backward)
  }

  def selectNeighbors(
      similarities: DataFrame,
      numNeighbors: Int = 50
  ): DataFrame = {

    require(
      numNeighbors > 0,
      "numNeighbors must be positive"
    )

    val window = Window
      .partitionBy("userId")
      .orderBy(desc("similarity"), asc("neighborId"))

    similarities
      .withColumn("rank", row_number().over(window))
      .filter(col("rank") <= numNeighbors)
      .select("userId", "neighborId", "similarity")
  }

  def recommend(
      train: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 50,
      minCommonMovies: Int = 5,
      minNeighborSupport: Int = 5,
      similarityMethod: String = "cosine",
      predictionMethod: String = "weighted_average"
  ): DataFrame = {

    val similarities = computeSimilarity(train, minCommonMovies, similarityMethod)
    recommendFromSimilarities(train, similarities, k, numNeighbors,
      minNeighborSupport, predictionMethod)
      .select("userId", "movieId", "score", "rank")
  }

  def recommendFromSimilarities(
      train: DataFrame,
      similarities: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 50,
      minNeighborSupport: Int = 5,
      predictionMethod: String = "weighted_average"
  ): DataFrame = {

    require(k > 0, "k must be positive")

    require(
      minNeighborSupport > 0,
      "minNeighborSupport must be positive"
    )

    require(
      minNeighborSupport <= numNeighbors,
      "minNeighborSupport cannot exceed numNeighbors"
    )

    require(
      Set("weighted_average", "centered_prediction")
        .contains(predictionMethod),
      "Invalid prediction method"
    )

    // 2. Select neighbors
    val neighbors = selectNeighbors(
      similarities,
      numNeighbors
    )

    // 3. Compute user mean ratings
    val userMeans = train
      .groupBy("userId")
      .agg(avg("rating").as("meanRating"))

    // 4. Prepare ratings for prediction
    val predictionRatings = predictionMethod match {

      case "weighted_average" =>
        train.withColumn(
          "predictionRating",
          col("rating")
        )

      case "centered_prediction" =>
        train
          .join(userMeans, Seq("userId"), "inner")
          .withColumn(
            "predictionRating",
            col("rating") - col("meanRating")
          )
    }

    // 5. Generate candidate movies
    val candidate = predictionRatings.as("train")
      .join(
        neighbors.as("neighbors"),
        col("train.userId") === col("neighbors.neighborId")
      )
      .select(
        col("neighbors.userId"),
        col("train.movieId"),
        (
          col("train.predictionRating") *
          col("neighbors.similarity")
        ).as("weightedRating"),
        col("neighbors.similarity")
      )
      .join(
        train.select("userId", "movieId"),
        Seq("userId", "movieId"),
        "left_anti"
      )

    // 6. Aggregate weighted ratings
    val aggregated = candidate
      .groupBy("userId", "movieId")
      .agg(
        sum("weightedRating").as("weightedSum"),
        sum(abs(col("similarity"))).as("similaritySum"),
        count("*").as("numSupportingNeighbors")
      )
      .filter(
        col("numSupportingNeighbors") >= minNeighborSupport
      )
      .filter(col("similaritySum") > 0)
      .withColumn(
        "weightedPrediction",
        col("weightedSum") / col("similaritySum")
      )

    // 7. Compute final prediction scores
    val predictions = predictionMethod match {

      case "weighted_average" =>
        aggregated.withColumn(
          "score",
          round(col("weightedPrediction"), 10)
        )

      case "centered_prediction" =>
        aggregated
          .join(userMeans, Seq("userId"), "inner")
          .withColumn(
            "score",
            round(
              col("meanRating") + col("weightedPrediction"),
              10
            )
          )
    }

    // 8. Generate Top-K recommendations
    val window = Window
      .partitionBy("userId")
      .orderBy(desc("score"), asc("movieId"))

    predictions
      .withColumn("rank", row_number().over(window))
      .filter(col("rank") <= k)
      .select("userId", "movieId", "score", "rank", "numSupportingNeighbors")
  }

  def diagnose(
    train: DataFrame,
    validation: DataFrame,
    k: Int = 10,
    numNeighbors: Int = 50,
    minCommonMovies: Int = 5,
    minNeighborSupport: Int = 5
  ): Unit = {

    println("\n========================================")
    println("User-Based CF Diagnostic Experiment")
    println("========================================")

    // 1. Compute similarities and select neighbors
    val similarities = computeSimilarity(
      train,
      minCommonMovies,
      "centered_cosine"
    )

    val neighbors = selectNeighbors(
      similarities,
      numNeighbors
    )
      .join(
        similarities.select(
          "userId",
          "neighborId",
          "numCommon"
        ),
        Seq("userId", "neighborId"),
        "inner"
      )
      .cache()

    // 2. Diagnose neighbor quality
    println("\n[1] Neighbor Statistics")

    neighbors.agg(
      count("*").as("TotalNeighborPairs"),
      avg("numCommon").as("AvgCommonMovies"),
      min("numCommon").as("MinCommonMovies"),
      max("numCommon").as("MaxCommonMovies"),
      avg("similarity").as("AvgSimilarity"),
      expr(
        "percentile_approx(numCommon, 0.5)"
      ).as("MedianCommonMovies"),
      expr(
        "percentile_approx(similarity, 0.5)"
      ).as("MedianSimilarity"),
      avg(
        when(col("numCommon") <= 10, 1.0)
          .otherwise(0.0)
      ).as("FractionCommonMoviesLE10")
    ).show(false)

    // 3. Generate candidate movies
    val candidates = train.as("train")
      .join(
        neighbors.as("neighbors"),
        col("train.userId") === col("neighbors.neighborId")
      )
      .select(
        col("neighbors.userId"),
        col("train.movieId"),
        (
          col("train.rating") *
          col("neighbors.similarity")
        ).as("weightedRating"),
        col("neighbors.similarity")
      )
      .join(
        train.select("userId", "movieId"),
        Seq("userId", "movieId"),
        "left_anti"
      )

    // 4. Aggregate predictions before support filtering
    val allPredictions = candidates
      .groupBy("userId", "movieId")
      .agg(
        sum("weightedRating").as("weightedSum"),
        sum("similarity").as("similaritySum"),
        count("*").as("numSupportingNeighbors")
      )
      .withColumn(
        "score",
        round(
          col("weightedSum") / col("similaritySum"),
          10
        )
      )
      .cache()

    val predictions = allPredictions
      .filter(
        col("numSupportingNeighbors") >= minNeighborSupport
      )
      .cache()

    // 5. Generate Top-K recommendations
    val rankingWindow = Window
      .partitionBy("userId")
      .orderBy(desc("score"), asc("movieId"))

    val topK = predictions
      .withColumn(
        "rank",
        row_number().over(rankingWindow)
      )
      .filter(col("rank") <= k)
      .cache()

    // 6. Diagnose recommendation support
    println("\n[2] Top-K Neighbor Support")

    topK.agg(
      avg("numSupportingNeighbors").as("AvgSupport"),
      min("numSupportingNeighbors").as("MinSupport"),
      max("numSupportingNeighbors").as("MaxSupport"),
      expr(
        "percentile_approx(numSupportingNeighbors, 0.5)"
      ).as("MedianSupport"),
      avg(
        when(col("numSupportingNeighbors") <= 10, 1.0)
          .otherwise(0.0)
      ).as("FractionSupportLE10")
    ).show(false)

    // 7. Identify relevant validation movies
    val relevant = validation
      .filter(col("rating") >= 4.0)
      .select("userId", "movieId")
      .distinct()
      .cache()

    val relevantCounts = relevant
      .groupBy("userId")
      .agg(
        count("*").as("numRelevant")
      )
      .cache()

    // 8. Candidate recall helper
    def candidateRecall(
        candidateSet: DataFrame,
        stage: String
    ): Unit = {

      val candidatePairs = candidateSet
        .select("userId", "movieId")
        .distinct()

      val hits = candidatePairs
        .join(
          relevant,
          Seq("userId", "movieId"),
          "inner"
        )
        .groupBy("userId")
        .agg(
          count("*").as("numHits")
        )

      val candidateCounts = candidatePairs
        .groupBy("userId")
        .agg(
          count("*").as("numCandidates")
        )

      val perUser = relevantCounts
        .join(hits, Seq("userId"), "left")
        .join(candidateCounts, Seq("userId"), "left")
        .na.fill(
          0L,
          Seq("numHits", "numCandidates")
        )
        .withColumn(
          "recall",
          col("numHits").cast("double") /
            col("numRelevant")
        )

      println(s"\nStage: $stage")

      perUser.agg(
        avg("recall").as("CandidateRecall"),
        avg("numCandidates").as("AvgCandidateCount"),
        avg("numHits").as("AvgRelevantCandidates"),
        avg(
          when(col("numHits") > 0, 1.0)
            .otherwise(0.0)
        ).as("RelevantUserCoverage"),
        count("*").as("EvaluatedUsers")
      ).show(false)
    }

    // 9. Diagnose candidate recall at different stages
    println("\n[3] Candidate Recall Analysis")

    candidateRecall(
      allPredictions,
      "Before Support Filtering"
    )

    candidateRecall(
      predictions,
      "After Support Filtering"
    )

    candidateRecall(
      topK,
      "Final Top-K"
    )

    // 10. Compute movie popularity using training data only
    val moviePopularity = train
      .groupBy("movieId")
      .agg(
        count("*").as("ratingCount"),
        sum(
          when(col("rating") >= 4.0, 1L)
            .otherwise(0L)
        ).as("positiveCount")
      )
      .cache()

    // 11. Generate popularity baseline recommendations
    val baselineRecommendations =
      PopularityBaseline.recommend(
        train,
        k,
        "positive_count"
      )

    // 12. Popularity statistics helper
    def popularityStats(
        recommendations: DataFrame,
        method: String
    ): Unit = {

      println(s"\nMethod: $method")

      recommendations
        .join(
          moviePopularity,
          Seq("movieId"),
          "inner"
        )
        .agg(
          avg("ratingCount").as("AvgMovieRatingCount"),
          avg("positiveCount").as("AvgPositiveRatingCount"),
          expr(
            "percentile_approx(ratingCount, 0.5)"
          ).as("MedianMovieRatingCount"),
          min("ratingCount").as("MinMovieRatingCount"),
          max("ratingCount").as("MaxMovieRatingCount"),
          countDistinct("movieId").as("UniqueMovies")
        )
        .show(false)
    }

    // 13. Compare recommendation popularity
    println("\n[4] Recommendation Popularity")

    popularityStats(
      topK,
      "Centered Cosine CF"
    )

    popularityStats(
      baselineRecommendations,
      "Positive Count Baseline"
    )

    popularityStats(
      relevant,
      "Validation Relevant Movies"
    )

    // 14. Verify diagnostic recommendations
    println("\n[5] Final Recommendation Metrics")

    Evaluator.evaluate(
      topK,
      validation,
      k = k,
      relevantThreshold = 4.0
    ).show(false)

    // 15. Release cached data
    neighbors.unpersist()
    allPredictions.unpersist()
    predictions.unpersist()
    topK.unpersist()
    relevant.unpersist()
    relevantCounts.unpersist()
    moviePopularity.unpersist()

    println("\nDiagnostic experiment completed!")
  }

  def applyShrinkage(
      similarities: DataFrame,
      lambda: Double = 0.0
  ): DataFrame = {
    require(lambda >= 0.0, "Shrinkage lambda must be non-negative")
    if (lambda == 0.0) similarities
    else similarities.withColumn(
      "similarity",
      col("similarity") * col("numCommon") /
        (col("numCommon") + lit(lambda))
    )
  }

  def runShrinkageExperiment(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 50,
      minCommonMovies: Int = 5,
      minNeighborSupport: Int = 5
  ): Unit = {
    println("\nSimilarity Shrinkage Experiment")
    println("Computing original similarities...")

    val similarities = computeSimilarity(
      train, minCommonMovies, "centered_cosine"
    ).persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)

    try {
      println(s"Total similarity pairs: ${similarities.count()}")

      Seq(0.0, 10.0, 25.0, 50.0).foreach { lambda =>
        println("\n========================================")
        println(s"Shrinkage Lambda: $lambda")
        println(s"K: $k")
        println(s"Number of Neighbors: $numNeighbors")
        println(s"Minimum Common Movies: $minCommonMovies")
        println(s"Minimum Neighbor Support: $minNeighborSupport")
        println("========================================")

        val adjustedSimilarities = applyShrinkage(similarities, lambda)
        val selectedNeighbors = selectNeighbors(adjustedSimilarities, numNeighbors)
          .join(
            similarities.select("userId", "neighborId", "numCommon",
              "similarity").withColumnRenamed("similarity", "originalSimilarity"),
            Seq("userId", "neighborId"), "inner"
          )

        println("\n[1] Neighbor Statistics")
        selectedNeighbors.agg(
          count("*").as("TotalNeighborPairs"),
          avg("numCommon").as("AvgCommonMovies"),
          expr("percentile_approx(numCommon, 0.5)").as("MedianCommonMovies"),
          avg("originalSimilarity").as("AvgOriginalSimilarity"),
          avg("similarity").as("AvgAdjustedSimilarity"),
          avg(when(col("numCommon") <= 10, 1.0).otherwise(0.0))
            .as("FractionCommonMoviesLE10")
        ).show(false)

        val recommendations = recommendFromSimilarities(
          train, adjustedSimilarities, k, numNeighbors,
          minNeighborSupport, "weighted_average"
        ).cache()

        try {
          println("\n[2] Recommendation Support")
          recommendations.agg(
            avg("numSupportingNeighbors").as("AvgSupport"),
            expr("percentile_approx(numSupportingNeighbors, 0.5)").as("MedianSupport"),
            avg(when(col("numSupportingNeighbors") <= 10, 1.0).otherwise(0.0))
              .as("FractionSupportLE10"),
            countDistinct("movieId").as("UniqueRecommendedMovies")
          ).show(false)

          println("\n[3] Recommendation Metrics")
          Evaluator.evaluate(recommendations, validation,
            k = k, relevantThreshold = 4.0).show(false)
        } finally {
          recommendations.unpersist()
        }
      }
    } finally {
      similarities.unpersist()
    }
    println("\nShrinkage experiment completed!")
  }

  def runRankingExperiment(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 50,
      minCommonMovies: Int = 5,
      minNeighborSupport: Int = 5
  ): Unit = {
    require(k > 0 && minNeighborSupport > 0 &&
      minNeighborSupport <= numNeighbors, "Invalid ranking parameters")

    println("\nPositive-feedback Ranking Experiment")
    println(s"K: $k, Neighbors: $numNeighbors, Min Common: $minCommonMovies, Min Support: $minNeighborSupport")
    println("Similarity: centered_cosine, Shrinkage: 0.0")

    val similarities = computeSimilarity(train, minCommonMovies, "centered_cosine")
    val neighbors = selectNeighbors(similarities, numNeighbors)

    // All methods share the same unseen candidate movies.
    val candidates = train.as("train")
      .join(neighbors.as("neighbors"),
        col("train.userId") === col("neighbors.neighborId"))
      .select(
        col("neighbors.userId"),
        col("train.movieId"),
        col("train.rating").as("rating"),
        col("neighbors.similarity"))
      .join(train.select("userId", "movieId"),
        Seq("userId", "movieId"), "left_anti")

    val aggregated = candidates
      .groupBy("userId", "movieId")
      .agg(
        sum(col("rating") * col("similarity")).as("weightedSum"),
        sum(abs(col("similarity"))).as("similaritySum"),
        count("*").as("numSupportingNeighbors"),
        sum(when(col("rating") >= 4.0, 1L).otherwise(0L)).as("positiveCount"),
        sum(when(col("rating") >= 4.0, col("similarity"))
          .otherwise(0.0)).as("weightedPositiveCount"))
      .filter(col("numSupportingNeighbors") >= minNeighborSupport)
      .filter(col("similaritySum") > 0)
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)

    try {
      println(s"Shared candidate pairs: ${aggregated.count()}")
      val methods = Seq(
        "weighted_average",
        "positive_count",
        "weighted_positive_count",
        "weighted_positive_ratio")
      val window = Window.partitionBy("userId")
        .orderBy(desc("score"), asc("movieId"))

      methods.foreach { method =>
        println("\n========================================")
        println(s"Ranking Method: $method")
        println("========================================")

        val score = method match {
          case "weighted_average" => col("weightedSum") / col("similaritySum")
          case "positive_count" => col("positiveCount").cast("double")
          case "weighted_positive_count" => col("weightedPositiveCount")
          case "weighted_positive_ratio" => col("weightedPositiveCount") / col("similaritySum")
        }

        val recommendations = aggregated
          .withColumn("score", round(score, 10))
          .withColumn("rank", row_number().over(window))
          .filter(col("rank") <= k)
          .cache()

        try {
          println("\n[1] Recommendation Support")
          recommendations.agg(
            avg("numSupportingNeighbors").as("AvgSupport"),
            avg("positiveCount").as("AvgPositiveSupport"),
            expr("percentile_approx(numSupportingNeighbors, 0.5)").as("MedianSupport"),
            countDistinct("movieId").as("UniqueRecommendedMovies")
          ).show(false)

          println("\n[2] Recommendation Metrics")
          Evaluator.evaluate(recommendations, validation,
            k = k, relevantThreshold = 4.0).show(false)
        } finally {
          recommendations.unpersist()
        }
      }
    } finally {
      aggregated.unpersist()
    }
    println("\nRanking experiment completed!")
  }

  def runNeighborExperimentForCount(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      numNeighbors: Int,
      similarities: DataFrame,
      minCommonMovies: Int = 5,
      minNeighborSupport: Int = 5,
      extended: Boolean = false,
      selectedNeighbors: Option[DataFrame] = None
  ): Unit = {
    require(k > 0 && minNeighborSupport > 0 &&
      minNeighborSupport <= numNeighbors, "Invalid ranking parameters")

    println("\nNeighbor Count Experiment")
    println(s"K: $k, Neighbors: $numNeighbors, Min Common: $minCommonMovies, Min Support: $minNeighborSupport")
    println("Similarity: centered_cosine, Shrinkage: 0.0")

    val candidateStart = System.nanoTime()
    val neighbors = selectedNeighbors.getOrElse(selectNeighbors(similarities, numNeighbors))

    // All methods share the same unseen candidate movies.
    val candidates = train.as("train")
      .join(neighbors.as("neighbors"),
        col("train.userId") === col("neighbors.neighborId"))
      .select(
        col("neighbors.userId"),
        col("train.movieId"),
        col("train.rating").as("rating"),
        col("neighbors.similarity"))
      .join(train.select("userId", "movieId"),
        Seq("userId", "movieId"), "left_anti")

    val aggregated = candidates
      .groupBy("userId", "movieId")
      .agg(
        sum(col("rating") * col("similarity")).as("weightedSum"),
        sum(abs(col("similarity"))).as("similaritySum"),
        count("*").as("numSupportingNeighbors"),
        sum(when(col("rating") >= 4.0, 1L).otherwise(0L)).as("positiveCount"),
        sum(when(col("rating") >= 4.0, col("similarity"))
          .otherwise(0.0)).as("weightedPositiveCount"))
      .filter(col("numSupportingNeighbors") >= minNeighborSupport)
      .filter(col("similaritySum") > 0)
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)

    try {
      println(s"Shared candidate pairs: ${aggregated.count()}")
      println(f"candidateGenerationTimeSeconds: ${(System.nanoTime() - candidateStart) / 1e9}%.3f")
      val methods = if (extended) Seq("positive_count")
        else Seq("positive_count", "weighted_positive_count")
      val window = Window.partitionBy("userId")
        .orderBy(desc("score"), asc("movieId"))

      methods.foreach { method =>
        println("\n========================================")
        println(s"Ranking Method: $method")
        println("========================================")

        val rankingStart = System.nanoTime()
        val score = method match {
          case "positive_count" => col("positiveCount").cast("double")
          case "weighted_positive_count" => col("weightedPositiveCount")
        }

        val recommendations = aggregated
          .withColumn("score", round(score, 10))
          .withColumn("rank", row_number().over(window))
          .filter(col("rank") <= k)
          .cache()

        try {
          println("\n[1] Recommendation Support")
          recommendations.agg(
            avg("numSupportingNeighbors").as("AvgSupport"),
            avg("positiveCount").as("AvgPositiveSupport"),
            expr("percentile_approx(numSupportingNeighbors, 0.5)").as("MedianSupport"),
            countDistinct("movieId").as("UniqueRecommendedMovies")
          ).show(false)

          println("\n[2] Recommendation Metrics")
          Evaluator.evaluate(recommendations, validation,
            k = k, relevantThreshold = 4.0).show(false)
          println(f"rankingEvaluationTimeSeconds: ${(System.nanoTime() - rankingStart) / 1e9}%.3f")
        } finally {
          recommendations.unpersist()
        }
      }
    } finally {
      aggregated.unpersist()
    }

  }

  def runNeighborTuning(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      minCommonMovies: Int = 5,
      minNeighborSupport: Int = 5,
      extended: Boolean = false
  ): Unit = {
    val similarityStart = System.nanoTime()
    val similarities = computeSimilarity(train, minCommonMovies, "centered_cosine")
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)
    try {
      println(s"Total similarity pairs: ${similarities.count()}")
      println(f"similarityTimeSeconds: ${(System.nanoTime() - similarityStart) / 1e9}%.3f")
      val counts = if (extended) Seq(200, 300, 500, 1000)
        else Seq(10, 25, 50, 100, 200)
      counts.foreach { n =>
        runNeighborExperimentForCount(train, validation, k, n,
          similarities, minCommonMovies, minNeighborSupport, extended)
      }
    } finally {
      similarities.unpersist()
    }
    println("\nNeighbor tuning completed!")
  }

  def runSupportTuning(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 1000,
      minCommonMovies: Int = 5
  ): Unit = {
    val similarityStart = System.nanoTime()
    val similarities = computeSimilarity(train, minCommonMovies, "centered_cosine")
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)
    try {
      println(s"Total similarity pairs: ${similarities.count()}")
      println(f"similarityTimeSeconds: ${(System.nanoTime() - similarityStart) / 1e9}%.3f")
      println(s"Support Tuning: K=$k, Neighbors=$numNeighbors, Min Common=$minCommonMovies")
    val candidateStart = System.nanoTime()
    val neighbors = selectNeighbors(similarities, numNeighbors)

    // All methods share the same unseen candidate movies.
    val candidates = train.as("train")
      .join(neighbors.as("neighbors"),
        col("train.userId") === col("neighbors.neighborId"))
      .select(
        col("neighbors.userId"),
        col("train.movieId"),
        col("train.rating").as("rating"),
        col("neighbors.similarity"))
      .join(train.select("userId", "movieId"),
        Seq("userId", "movieId"), "left_anti")

    val aggregated = candidates
      .groupBy("userId", "movieId")
      .agg(
        sum(col("rating") * col("similarity")).as("weightedSum"),
        sum(abs(col("similarity"))).as("similaritySum"),
        count("*").as("numSupportingNeighbors"),
        sum(when(col("rating") >= 4.0, 1L).otherwise(0L)).as("positiveCount"),
        sum(when(col("rating") >= 4.0, col("similarity"))
          .otherwise(0.0)).as("weightedPositiveCount"))
      .filter(col("similaritySum") > 0)
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)

    try {
      println(s"Shared candidate pairs before support filtering: ${aggregated.count()}")
      println(f"candidateGenerationTimeSeconds: ${(System.nanoTime() - candidateStart) / 1e9}%.3f")
      val window = Window.partitionBy("userId").orderBy(desc("score"), asc("movieId"))
      Seq(1, 3, 5, 10, 20, 50, 100).filter(_ <= numNeighbors).foreach { support =>
        println("\n========================================")
        println(s"Minimum Neighbor Support: $support")
        println("Ranking Method: positive_count")
        val filtered = aggregated.filter(col("numSupportingNeighbors") >= support)
        println(s"Candidate pairs after support filtering: ${filtered.count()}")
        val rankingStart = System.nanoTime()
        val recommendations = filtered
          .withColumn("score", round(col("positiveCount").cast("double"), 10))
          .withColumn("rank", row_number().over(window))
          .filter(col("rank") <= k).cache()
        try {
          println("\n[1] Recommendation Support")
          recommendations.agg(
            avg("numSupportingNeighbors").as("AvgSupport"),
            avg("positiveCount").as("AvgPositiveSupport"),
            expr("percentile_approx(numSupportingNeighbors, 0.5)").as("MedianSupport"),
            countDistinct("movieId").as("UniqueRecommendedMovies")
          ).show(false)
          println("\n[2] Recommendation Metrics")
          Evaluator.evaluate(recommendations, validation, k = k, relevantThreshold = 4.0).show(false)
          println(f"rankingEvaluationTimeSeconds: ${(System.nanoTime() - rankingStart) / 1e9}%.3f")
        } finally {
          recommendations.unpersist()
        }
      }
    } finally {
      aggregated.unpersist()
    }
    } finally {
      similarities.unpersist()
    }
    println("\nSupport tuning completed!")
  }

  def runCommonTuning(
      train: DataFrame,
      validation: DataFrame,
      k: Int = 10,
      numNeighbors: Int = 1000,
      minNeighborSupport: Int = 5
  ): Unit = {
    val similarityStart = System.nanoTime()
    val similarities = computeSimilarity(train, 3, "centered_cosine")
      .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)
    try {
      println(s"Total similarity pairs (Min Common = 3): ${similarities.count()}")
      println(f"similarityTimeSeconds: ${(System.nanoTime() - similarityStart) / 1e9}%.3f")
      val users = train.select("userId").distinct()
      Seq(3, 5, 10, 20, 30).foreach { threshold =>
        println("\n========================================")
        println(s"Minimum Common Movies: $threshold")
        val filtered = similarities.filter(col("numCommon") >= threshold)
        println(s"Similarity pairs after filtering: ${filtered.count()}")
        val selectionStart = System.nanoTime()
        val window = Window.partitionBy("userId")
          .orderBy(desc("similarity"), asc("neighborId"))
        val neighbors = filtered.withColumn("rank", row_number().over(window))
          .filter(col("rank") <= numNeighbors)
          .drop("rank")
          .persist(org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK)
        try {
          println(s"Selected neighbor pairs: ${neighbors.count()}")
          println(f"neighborSelectionTimeSeconds: ${(System.nanoTime() - selectionStart) / 1e9}%.3f")
          println("\n[Neighbor Statistics]")
          neighbors.agg(
            avg("numCommon").as("AvgCommonMovies"),
            expr("percentile_approx(numCommon, 0.5)").as("MedianCommonMovies"),
            avg("similarity").as("AvgSimilarity")
          ).show(false)
          val counts = neighbors.groupBy("userId").agg(count("*").as("actualNeighbors"))
          users.join(counts, Seq("userId"), "left")
            .na.fill(0L, Seq("actualNeighbors"))
            .agg(
              avg("actualNeighbors").as("AvgActualNeighbors"),
              min("actualNeighbors").as("MinActualNeighbors"),
              sum(when(col("actualNeighbors") === 0, 1L).otherwise(0L)).as("UsersWithoutNeighbors"),
              avg(when(col("actualNeighbors") === numNeighbors, 1.0).otherwise(0.0)).as("FullNeighborCoverage")
            ).show(false)
          runNeighborExperimentForCount(train, validation, k, numNeighbors,
            filtered, threshold, minNeighborSupport, extended = true,
            selectedNeighbors = Some(neighbors))
        } finally {
          neighbors.unpersist()
        }
      }
    } finally {
      similarities.unpersist()
    }
    println("\nCommon movies tuning completed!")
  }

  def runAdvancedRanking(train: DataFrame, validation: DataFrame, k: Int = 10): Unit = {
    val storage = org.apache.spark.storage.StorageLevel.MEMORY_AND_DISK
    val start = System.nanoTime()
    val similarities = computeSimilarity(train, 5, "centered_cosine").persist(storage)
    try {
      println(s"Similarity pairs: ${similarities.count()}")
      println(f"similarityTimeSeconds: ${(System.nanoTime()-start)/1e9}%.3f")
      val candidateStart = System.nanoTime()
      val neighbors = selectNeighbors(similarities, 1000)
      val means = train.groupBy("userId").agg(avg("rating").as("neighborMean"))
      val ratings = train.join(means, Seq("userId"))
      val votes = ratings.as("r").join(neighbors.as("n"), col("r.userId") === col("n.neighborId"))
        .select(col("n.userId").as("userId"), col("r.movieId").as("movieId"),
          col("r.rating"), col("r.neighborMean"), col("n.similarity"))
        .join(train.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      val powers = Seq(0.5, 1.0, 2.0, 3.0, 5.0)
      val powerAggs = powers.zipWithIndex.map { case (a, i) =>
        sum(when(col("rating") >= 4.0, pow(col("similarity"), a)).otherwise(0.0)).as(s"power$i")
      }
      val baseAggs = Seq(count("*").as("numSupportingNeighbors"),
        sum(when(col("rating") >= 4.0, 1L).otherwise(0L)).as("positiveCount"),
        sum(greatest(col("rating") - 3.0, lit(0.0))).as("strength"),
        sum(col("rating") - 3.0).as("signed"),
        sum(col("rating") - col("neighborMean")).as("centeredSum"))
      val aggs = baseAggs ++ powerAggs
      val popularity = train.groupBy("movieId").agg(
        sum(when(col("rating") >= 4.0, 1L).otherwise(0L)).as("globalPositive"),
        count("*").as("globalRatings"))
      val candidates = votes.groupBy("userId", "movieId").agg(aggs.head, aggs.tail: _*)
        .filter(col("numSupportingNeighbors") >= 5)
        .join(popularity, Seq("movieId")).persist(storage)
      try {
        println(s"Shared candidate pairs: ${candidates.count()}")
        println(f"candidateGenerationTimeSeconds: ${(System.nanoTime()-candidateStart)/1e9}%.3f")
        val relevant = validation.filter(col("rating") >= 4.0).select("userId", "movieId").distinct()
        val totals = relevant.groupBy("userId").agg(count("*").as("numRelevant"))
        val hits = candidates.select("userId", "movieId").join(relevant, Seq("userId", "movieId"))
          .groupBy("userId").agg(count("*").as("hits"))
        println("\n[Oracle diagnostics: validation only]")
        totals.join(hits, Seq("userId"), "left").na.fill(0L, Seq("hits"))
          .withColumn("candidateRecall", col("hits").cast("double") / col("numRelevant"))
          .withColumn("oracleRecall", least(col("hits"), lit(k)).cast("double") / col("numRelevant"))
          .withColumn("oracleDCG", expr(s"aggregate(sequence(1, $k), cast(0 as double), (a, j) -> a + IF(j <= hits, 1.0 / log2(j + 1), 0.0))"))
          .withColumn("idealDCG", expr(s"aggregate(sequence(1, $k), cast(0 as double), (a, j) -> a + IF(j <= numRelevant, 1.0 / log2(j + 1), 0.0))"))
          .agg(avg("candidateRecall").as("CandidateRecall"), avg("oracleRecall").as("OracleRecallAtK"),
            avg(col("oracleDCG") / col("idealDCG")).as("OracleNDCGAtK"), count("*").as("EvaluatedUsers")).show(false)
        val methods: Seq[(String, org.apache.spark.sql.Column)] =
          Seq("positive_count" -> col("positiveCount").cast("double")) ++
          powers.zipWithIndex.map { case (a,i) => s"power_$a" -> col(s"power$i") } ++
          Seq(0.1, 0.25, 0.5, 0.75, 1.0).map { b =>
            s"popularity_beta_$b" -> (col("positiveCount") / pow(greatest(col("globalPositive"), lit(1L)), b))
          } ++ Seq("rating_strength" -> col("strength"), "signed_feedback" -> col("signed"),
            "centered_sum" -> col("centeredSum"))
        val window = Window.partitionBy("userId").orderBy(desc("score"), asc("movieId"))
        val activity = train.groupBy("userId").agg(count("*").as("activity"))
        methods.foreach { case (name, score) =>
          println(s"\nRanking Method: $name")
          val rankingStart = System.nanoTime()
          val rec = candidates.withColumn("score", round(score, 10))
            .withColumn("rank", row_number().over(window)).filter(col("rank") <= k).persist(storage)
          try {
            Evaluator.evaluate(rec, validation, k = k, relevantThreshold = 4.0).show(false)
            rec.agg(countDistinct("movieId").as("UniqueRecommendedMovies"),
              avg("globalRatings").as("AvgGlobalRatingCount"), avg("globalPositive").as("AvgGlobalPositiveCount"),
              avg("numSupportingNeighbors").as("AvgSupport")).show(false)
            println(f"rankingEvaluationTimeSeconds: ${(System.nanoTime()-rankingStart)/1e9}%.3f")
            if (name == "positive_count") {
              val groups = activity.withColumn("activityGroup", when(col("activity") < 50, "under_50")
                .when(col("activity") < 200, "50_to_199").otherwise("200_plus"))
              Seq("under_50", "50_to_199", "200_plus").foreach { g =>
                println(s"Activity group: $g")
                val users = groups.filter(col("activityGroup") === g).select("userId")
                Evaluator.evaluate(rec.join(users, Seq("userId")), validation.join(users, Seq("userId")),
                  k = k, relevantThreshold = 4.0).show(false)
              }
            }
          } finally rec.unpersist()
        }
      } finally candidates.unpersist()
    } finally similarities.unpersist()
    println("Advanced ranking completed!")
  }

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("User-Based CF")
      .getOrCreate()

    try {

      val mode = args.headOption.getOrElse("validation")

      require(
        mode == "validation" || mode == "test",
        "Mode must be validation or test"
      )

      val (trainPath, evaluationPath) = mode match {

        case "validation" =>
          ("data/splits/tuning_train", "data/splits/validation")

        case "test" =>
          ("data/splits/train", "data/splits/test")
      }

      println(s"Evaluation Mode: $mode")
      println(s"Training Data: $trainPath")
      println(s"Evaluation Data: $evaluationPath")

      val train = spark.read.parquet(trainPath)
      val test = spark.read.parquet(evaluationPath)

      val k = 10
      val numNeighbors = 50
      val minCommonMovies = 5
      val minNeighborSupport = 5

      val experiments = Seq(
        ("cosine", "weighted_average"),
        ("centered_cosine", "weighted_average"),
        ("centered_cosine", "centered_prediction")
      )

      if (args.contains("diagnostic")) {

        require(
          mode == "validation",
          "Diagnostic experiments must use validation data"
        )

        diagnose(
          train,
          test,
          k,
          numNeighbors,
          minCommonMovies,
          minNeighborSupport
        )

        return
      }

      if (args.contains("shrinkage")) {
        require(mode == "validation",
          "Shrinkage experiments must use validation data")
        runShrinkageExperiment(train, test, k, numNeighbors,
          minCommonMovies, minNeighborSupport)
        return
      }

      if (args.contains("ranking")) {
        require(mode == "validation", "Ranking experiments must use validation data")
        runRankingExperiment(train, test, k, numNeighbors,
          minCommonMovies, minNeighborSupport)
        return
      }

      if (args.contains("advanced")) {
        require(mode == "validation", "Advanced ranking must use validation data")
        runAdvancedRanking(train, test, k)
        return
      }

      if (args.contains("common")) {
        require(mode == "validation", "Common movies tuning must use validation data")
        runCommonTuning(train, test, k, 1000, minNeighborSupport)
        return
      }

      if (args.contains("support")) {
        require(mode == "validation", "Support tuning must use validation data")
        runSupportTuning(train, test, k, 1000, minCommonMovies)
        return
      }

      if (args.contains("neighbors_extended")) {
        require(mode == "validation", "Neighbor tuning must use validation data")
        runNeighborTuning(train, test, k, minCommonMovies, minNeighborSupport,
          extended = true)
        return
      }

      if (args.contains("neighbors")) {
        require(mode == "validation", "Neighbor tuning must use validation data")
        runNeighborTuning(train, test, k, minCommonMovies, minNeighborSupport)
        return
      }

      experiments.foreach {
        case (similarityMethod, predictionMethod) =>

          println("\n========================================")
          println(s"Similarity Method: $similarityMethod")
          println(s"Prediction Method: $predictionMethod")
          println(s"K: $k")
          println(s"Number of Neighbors: $numNeighbors")
          println(s"Minimum Common Movies: $minCommonMovies")
          println(s"Minimum Neighbor Support: $minNeighborSupport")
          println("========================================")

          val recommendations = recommend(
            train,
            k,
            numNeighbors,
            minCommonMovies,
            minNeighborSupport,
            similarityMethod,
            predictionMethod
          ).cache()

          recommendations
            .orderBy("userId", "rank")
            .show(20, false)

          val metrics = Evaluator.evaluate(
            recommendations,
            test,
            k = k,
            relevantThreshold = 4.0
          )

          metrics.show(false)

          recommendations.unpersist()
      }

    } finally {
      spark.stop()
    }
  }
}