package recommendation

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.storage.StorageLevel

object UserBasedCF {
  private val storage = StorageLevel.MEMORY_AND_DISK
  private val K = 10
  private val Neighbors = 1500
  private val Support = 5
  private val Relevant = 4.0

  // Shared positive-feedback statistics; norms use the full liked set.
  def computePositiveOverlap(train: DataFrame, minCommon: Int, optimized: Boolean = false): DataFrame = {
    require(minCommon > 0)
    val nUsers = train.select("userId").distinct().count()
    val positive = train.filter(col("rating") >= Relevant)
      .select("userId", "movieId").distinct()
    val weights = positive.groupBy("movieId").agg(count("*").as("frequency"))
      .withColumn("w2", pow(log((lit(nUsers.toDouble) + 1.0) /
        (col("frequency") + 1.0)) + 1.0, 2.0))
    val weightTable = weights.select("movieId", "w2")
    val likes = positive.join(if (optimized) broadcast(weightTable) else weightTable, Seq("movieId"))
      .persist(storage)
    try {
      val norms = likes.groupBy("userId").agg(sum("w2").as("norm2"))
      val normA = norms.select(col("userId").as("userA"), col("norm2").as("normA"))
      val normB = norms.select(col("userId").as("userB"), col("norm2").as("normB"))
      val overlap = likes.as("a").join(likes.as("b"),
        col("a.movieId") === col("b.movieId") && col("a.userId") < col("b.userId"))
        .select(col("a.userId").as("userA"), col("b.userId").as("userB"), col("a.w2").as("w2"))
        .groupBy("userA", "userB")
        .agg(count("*").as("numCommon"), sum("w2").as("weightedOverlap"))
        .filter(col("numCommon") >= minCommon)
        .join(if (optimized) broadcast(normA) else normA, Seq("userA"))
        .join(if (optimized) broadcast(normB) else normB, Seq("userB"))
        .persist(storage)
      try {
        println(s"Shared undirected positive pairs: ${overlap.count()}")
        overlap
      } catch { case e: Throwable => overlap.unpersist(); throw e }
    } finally likes.unpersist()
  }

  def computeSimilarity(overlap: DataFrame, minCommon: Int): DataFrame = {
    val scored = overlap.filter(col("numCommon") >= minCommon)
      .withColumn("similarity", col("weightedOverlap") / sqrt(col("normA") * col("normB")))
    scored.select(col("userA").as("userId"), col("userB").as("neighborId"), col("similarity"))
      .union(scored.select(col("userB").as("userId"), col("userA").as("neighborId"), col("similarity")))
  }

  def selectNeighbors(similarities: DataFrame, n: Int = Neighbors): DataFrame = {
    val window = Window.partitionBy("userId").orderBy(desc("similarity"), asc("neighborId"))
    similarities.withColumn("rank", row_number().over(window))
      .filter(col("rank") <= n).drop("rank")
  }

  def moviePopularity(train: DataFrame): DataFrame =
    train.groupBy("movieId").agg(count("*").as("globalRatings"),
      sum(when(col("rating") >= Relevant, 1L).otherwise(0L)).as("globalPositive"))

  def generateCandidates(train: DataFrame, neighbors: DataFrame, popularity: DataFrame,
                         alphas: Seq[Double] = Seq(0.0)): DataFrame = {
    val votes = alphas.distinct.filter(_ != 0.0).map(a =>
      sum(when(col("rating") >= Relevant, pow(col("similarity"), a)).otherwise(0.0)).as(voteColumn(a)))
    val aggregates = Seq(count("*").as("numSupportingNeighbors"),
      sum(when(col("rating") >= Relevant, 1L).otherwise(0L)).as("positiveCount")) ++ votes
    train.as("r").join(neighbors.as("n"), col("r.userId") === col("n.neighborId"))
      .select(col("n.userId").as("userId"), col("r.movieId"), col("r.rating"), col("n.similarity"))
      .join(train.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      .groupBy("userId", "movieId").agg(aggregates.head, aggregates.tail: _*)
      .filter(col("numSupportingNeighbors") >= Support).join(popularity, Seq("movieId"))
  }

  private def voteColumn(alpha: Double): String =
    if (alpha == 0.0) "positiveCount" else "vote_" + alpha.toString.replace('.', '_')

  def rankCandidates(candidates: DataFrame, beta: Double, k: Int = K, alpha: Double = 0.0, method: String = "binary"): DataFrame = {
    require(beta >= 0.0 && !beta.isInfinity && k > 0)
    val window = Window.partitionBy("userId").orderBy(desc("score"), asc("movieId"))
    candidates.withColumn("score", round(col(if (method == "binary") voteColumn(alpha) else method) /
      pow(greatest(col("globalPositive"), lit(1L)), beta), 10))
      .withColumn("rank", row_number().over(window)).filter(col("rank") <= k)
  }

  // Append popularity results only for users with fewer than k CF results.
  // Rank, not score, defines the final ordering across the two methods.
  def applyFallback(train: DataFrame, rec: DataFrame, popularity: DataFrame, k: Int = K): DataFrame = {
    val counts = rec.groupBy("userId").agg(count("*").as("existing"))
    val missing = train.select("userId").distinct().join(counts, Seq("userId"), "left")
      .na.fill(0L, Seq("existing")).filter(col("existing") < k)
    val window = Window.partitionBy("userId").orderBy(desc("globalPositive"), asc("movieId"))
    val extra = missing.crossJoin(popularity)
      .join(train.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      .join(rec.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      .withColumn("extraRank", row_number().over(window))
      .filter(col("extraRank") <= lit(k) - col("existing"))
      .withColumn("rank", (col("existing") + col("extraRank")).cast("int"))
      .withColumn("score", col("globalPositive").cast("double"))
      .select("userId", "movieId", "score", "rank")
    rec.select("userId", "movieId", "score", "rank").union(extra)
  }

  private def elapsed(start: Long): Double = (System.nanoTime() - start) / 1e9

  private def evaluate(rec: DataFrame, data: DataFrame): Unit =
    Evaluator.evaluate(rec, data, k = K, relevantThreshold = Relevant).show(false)

  // Same frozen model in both paths; only execution strategy changes.
  private def optimizedCandidates(train: DataFrame, neighbors: DataFrame,
                                  popularity: DataFrame): DataFrame = {
    val weighted = neighbors.withColumn("weight", pow(col("similarity"), 2.0))
      .select("userId", "neighborId", "weight")
    train.select("userId", "movieId", "rating").as("r")
      .join(weighted.as("n"), col("r.userId") === col("n.neighborId"))
      .select(col("n.userId").as("userId"), col("r.movieId"), col("r.rating"), col("n.weight"))
      .groupBy("userId", "movieId")
      .agg(count("*").as("numSupportingNeighbors"),
        sum(when(col("rating") >= Relevant, col("weight")).otherwise(0.0)).as("vote_2_0"))
      .filter(col("numSupportingNeighbors") >= Support)
      .join(train.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      .join(broadcast(popularity), Seq("movieId"))
  }

  // Broadcast compact ratings to avoid shuffling the larger neighbor table.
  // Preserve every rating for support, including non-positive feedback.
  private def broadcastCandidates(train: DataFrame, neighbors: DataFrame,
                                  popularity: DataFrame): DataFrame = {
    val ratings = train.select(col("userId").as("neighborId"), col("movieId"),
      (col("rating") >= Relevant).as("positive"))
    val weighted = neighbors.select(col("userId"), col("neighborId"),
      pow(col("similarity"), 2.0).as("weight"))
    weighted.join(broadcast(ratings), Seq("neighborId"))
      .groupBy("userId", "movieId")
      .agg(count("*").as("numSupportingNeighbors"),
        sum(when(col("positive"), col("weight")).otherwise(0.0)).as("vote_2_0"))
      .filter(col("numSupportingNeighbors") >= Support)
      .join(train.select("userId", "movieId"), Seq("userId", "movieId"), "left_anti")
      .join(broadcast(popularity), Seq("movieId"))
  }

  private def runFrozen(train: DataFrame, data: DataFrame, method: String,
                        fallback: Boolean): Unit = {
    val optimized = method != "original"
    val start = System.nanoTime()
    val overlap = computePositiveOverlap(train, 1, optimized)
    try {
      println(f"similarityTimeSeconds: ${elapsed(start)}%.3f")
      val nt = System.nanoTime()
      val neighbors = selectNeighbors(computeSimilarity(overlap, 1), 1500).persist(storage)
      try {
        println(s"Selected neighbor pairs: ${neighbors.count()}")
        println(f"neighborSelectionTimeSeconds: ${elapsed(nt)}%.3f")
        overlap.unpersist(blocking = true)
        val ct = System.nanoTime()
        val popularity = moviePopularity(train)
        val candidates = (if (method == "v16") broadcastCandidates(train, neighbors, popularity)
          else if (optimized) optimizedCandidates(train, neighbors, popularity)
          else generateCandidates(train, neighbors, popularity, Seq(2.0))).persist(storage)
        try {
          println(s"Candidate pairs: ${candidates.count()}")
          println(f"candidateGenerationTimeSeconds: ${elapsed(ct)}%.3f")
          neighbors.unpersist(blocking = true)
          val rt = System.nanoTime()
          val cf = rankCandidates(candidates, 0.45, alpha = 2.0)
            .select("userId", "movieId", "score", "rank").persist(storage)
          try {
            println(s"CF recommendations: ${cf.count()}")
            candidates.unpersist(blocking = true)
            val rec = if (fallback) applyFallback(train, cf, popularity).persist(storage) else cf
            try {
              if (fallback) println(s"Final recommendations: ${rec.count()}")
              println(f"rankingTimeSeconds: ${elapsed(rt)}%.3f")
              println(f"recommendationTimeSeconds: ${elapsed(start)}%.3f")
              evaluate(rec, data)
              rec.agg(countDistinct("movieId").as("UniqueRecommendedMovies")).show(false)
            } finally if (fallback) rec.unpersist(blocking = true)
          } finally cf.unpersist(blocking = true)
        } finally candidates.unpersist(blocking = true)
      } finally neighbors.unpersist(blocking = true)
    } finally overlap.unpersist(blocking = true)
  }

  def main(args: Array[String]): Unit = {
    require(args.length >= 2 && args.length <= 3,
      "Use validation original|optimized|v16 [true|false], or test optimized|v16 [true|false]")
    val mode = args(0)
    val method = args(1)
    require(mode == "validation" || mode == "test")
    require(Set("original", "optimized", "v16").contains(method))
    require(mode != "test" || method != "original")
    require(args.length == 2 || Set("true", "false").contains(args(2)))
    val fallback = args.length == 3 && args(2).toBoolean
    val spark = SparkSession.builder().appName("User-Based CF V16").getOrCreate()
    try {
      val (trainPath, evalPath) = if (mode == "validation")
        ("data/splits/tuning_train", "data/splits/validation")
      else ("data/splits/train", "data/splits/test")
      println(s"Mode: $mode; Method: $method; Fallback: $fallback")
      println(s"Training Data: $trainPath; Evaluation Data: $evalPath")
      val train = spark.read.parquet(trainPath)
      val data = spark.read.parquet(evalPath)
      runFrozen(train, data, method, fallback)
    } finally spark.stop()
  }
}
