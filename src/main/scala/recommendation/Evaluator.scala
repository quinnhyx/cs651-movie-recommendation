package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.sql.SparkSession

object Evaluator {

  def evaluate(
      recommendations: DataFrame,
      test: DataFrame,
      k: Int = 10,
      relevantThreshold: Double = 4.0
  ): DataFrame = {

    require(k > 0, "k must be positive")

    // 1. Identify relevant test movies
    val relevant = test
      .filter(col("rating") >= relevantThreshold)
      .select("userId", "movieId")
      .distinct()

    // 2. Define eligible evaluation users
    val relevantCounts = relevant
      .groupBy("userId")
      .agg(count("*").as("numRelevant"))

    // 3. Select Top-K recommendations
    val topK = recommendations
      .filter(col("rank") <= k)
      .select("userId", "movieId", "rank")

    // 4. Identify hits
    val matched = topK
      .join(
        relevant.withColumn("isRelevant", lit(1)),
        Seq("userId", "movieId"),
        "left"
      )
      .withColumn(
        "hit",
        coalesce(col("isRelevant"), lit(0))
      )

    // 5. Aggregate recommendation results
    val userHits = matched
      .withColumn(
        "dcgContribution",
        col("hit") /
          (log(col("rank") + lit(1.0)) / log(lit(2.0)))
      )
      .groupBy("userId")
      .agg(
        sum("hit").as("hits"),
        sum("dcgContribution").as("dcg"),
        count("*").as("numRecommended")
      )

    // 6. Include users with no recommendations
    val perUser = relevantCounts
      .join(userHits, Seq("userId"), "left")
      .na.fill(0, Seq("hits", "dcg", "numRecommended"))
      .withColumn(
        "precision",
        col("hits") / lit(k)
      )
      .withColumn(
        "recall",
        col("hits") / col("numRelevant")
      )

    // 7. Calculate ideal DCG
    val idcg = relevantCounts
      .withColumn(
        "idealHits",
        least(col("numRelevant"), lit(k))
      )
      .withColumn(
        "idealRank",
        explode(sequence(lit(1), col("idealHits").cast("int")))
      )
      .withColumn(
        "idealContribution",
        lit(1.0) /
          (log(col("idealRank") + lit(1.0)) / log(lit(2.0)))
      )
      .groupBy("userId")
      .agg(sum("idealContribution").as("idcg"))

    // 8. Calculate NDCG
    val metrics = perUser
      .join(idcg, Seq("userId"), "inner")
      .withColumn(
        "ndcg",
        col("dcg") / col("idcg")
      )

    // 9. Aggregate evaluation metrics
    metrics.agg(
      avg("precision").as("Precision@K"),
      avg("recall").as("Recall@K"),
      avg("ndcg").as("NDCG@K"),
      avg(
        when(col("numRecommended") > 0, 1.0)
          .otherwise(0.0)
      ).as("UserCoverage"),
      avg(
        when(col("numRecommended") === k, 1.0)
          .otherwise(0.0)
      ).as("FullKCoverage"),
      avg("numRecommended").as("AvgRecommendationCount"),
      count("*").as("EvaluatedUsers")
    )
  }
  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("Evaluator Test")
      .getOrCreate()

    import spark.implicits._

    val test = Seq(
      (1, 101, 5.0),
      (1, 102, 4.0),
      (1, 103, 2.0),
      (2, 201, 5.0),
      (2, 202, 4.0),
      (3, 301, 5.0),
      (4, 401, 2.0)
    ).toDF("userId", "movieId", "rating")

    val recommendations = Seq(
      (1, 101, 1),
      (1, 103, 2),
      (1, 102, 3),
      (2, 999, 1),
      (2, 201, 2),
      (4, 401, 1)
    ).toDF("userId", "movieId", "rank")

    val metrics = evaluate(
      recommendations,
      test,
      k = 3,
      relevantThreshold = 4.0
    )

    metrics.show(false)

    val result = metrics.first()
    val tolerance = 1e-6

    val discount = 1.0 / (math.log(3.0) / math.log(2.0))

    val expectedNDCG =
      (1.5 / (1.0 + discount) +
        discount / (1.0 + discount)) / 3.0

    val expected = Seq(
      ("Precision@K", 1.0 / 3.0),
      ("Recall@K", 0.5),
      ("NDCG@K", expectedNDCG),
      ("UserCoverage", 2.0 / 3.0),
      ("FullKCoverage", 1.0 / 3.0),
      ("AvgRecommendationCount", 5.0 / 3.0)
    )

    expected.foreach { case (name, value) =>
      val actual = result.getAs[Double](name)

      assert(
        math.abs(actual - value) < tolerance,
        s"$name failed: expected $value, got $actual"
      )

      println(s"$name: PASSED")
    }

    assert(
      result.getAs[Long]("EvaluatedUsers") == 3L,
      "EvaluatedUsers failed"
    )

    println("EvaluatedUsers: PASSED")
    println("All evaluator tests passed!")

    spark.stop()
  }
}