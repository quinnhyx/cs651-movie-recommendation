
package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._

object Evaluator {

  def evaluate(
      recommendations: DataFrame,
      test: DataFrame,
      k: Int = 10,
      relevantThreshold: Double = 4.0
  ): DataFrame = {

    require(k > 0, "k must be positive")

    // Relevant movies in the test set
    val relevant = test.filter(col("rating") >= relevantThreshold).select("userId", "movieId").distinct()

    // Number of relevant movies per user
    val relevantCounts = relevant.groupBy("userId").agg(count("*").as("numRelevant"))

    // Keep only top-K recommendations
    val topK = recommendations.filter(col("rank") <= k).select("userId", "movieId", "rank")

    // Mark whether each recommendation is relevant
    val matched = topK.join(
        relevant.withColumn("isRelevant", lit(1)),
        Seq("userId", "movieId"),
        "left"
      )
      .withColumn(
        "hit",
        coalesce(col("isRelevant"), lit(0))
      )

    // Compute per-user Precision and DCG
    val perUser = matched
      .withColumn(
        "dcgContribution",
        col("hit") /
          (log(col("rank") + lit(1.0)) / log(lit(2.0)))
      )
      .groupBy("userId")
      .agg(
        sum("hit").as("hits"),
        sum("dcgContribution").as("dcg")
      )
      .join(relevantCounts, Seq("userId"), "inner")
      .withColumn("precision", col("hits") / lit(k))
      .withColumn("recall", col("hits") / col("numRelevant"))

    // Ideal DCG for binary relevance
    val ideal = perUser
      .withColumn(
        "idealHits",
        least(col("numRelevant"), lit(k))
      )

    // Compute IDCG using rank positions 1..K
    val idcg = ideal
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

    val metrics = perUser
      .join(idcg, Seq("userId"))
      .withColumn("ndcg", col("dcg") / col("idcg"))

    metrics.agg(
      avg("precision").as("Precision@K"),
      avg("recall").as("Recall@K"),
      avg("ndcg").as("NDCG@K"),
      count("*").as("EvaluatedUsers")
    )
  }

  def main(args: Array[String]): Unit = {
    // This main method is for testing purposes. In practice, you would call the evaluate method from your recommendation pipeline.
    println("Evaluator module loaded. Use the evaluate method to compute metrics.")
  }
}
