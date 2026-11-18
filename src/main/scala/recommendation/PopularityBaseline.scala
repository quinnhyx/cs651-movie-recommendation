
package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.SparkSession

object PopularityBaseline {

  def recommend(
      train: DataFrame,
      k: Int = 10
  ): DataFrame = {

    require(k > 0, "k must be positive")

    // Count how many ratings each movie receives
    val popularity = train.groupBy("movieId").agg(count("*").as("score"))

    // All users appearing in the training data
    val users = train.select("userId").distinct()

    // Candidate movies for each user
    val candidates = users.crossJoin(popularity).join(
        train.select("userId", "movieId"),
        Seq("userId", "movieId"),
        "left_anti"
      )

    // Rank candidate movies by popularity
    val window = Window.partitionBy("userId").orderBy(desc("score"), asc("movieId"))

    candidates.withColumn("rank", row_number().over(window)).filter(col("rank") <= k).select("userId", "movieId", "score", "rank")
  }

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder().appName("Popularity Baseline").getOrCreate()

    val train = spark.read.parquet("data/splits/train")
    val test = spark.read.parquet("data/splits/test")

    val recommendations = PopularityBaseline.recommend(train, 10)

    recommendations.orderBy("userId", "rank").show(20, false)

    val metrics = Evaluator.evaluate(
      recommendations,
      test,
      k = 10,
      relevantThreshold = 4.0
    )

    metrics.show(false)

    spark.stop()
  }
}
