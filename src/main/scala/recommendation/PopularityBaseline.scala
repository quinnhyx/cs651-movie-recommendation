
package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._
import org.apache.spark.sql.SparkSession

object PopularityBaseline {

  def recommend(
      train: DataFrame,
      k: Int = 10,
      method: String = "count"
  ): DataFrame = {

    require(k > 0, "k must be positive")

    // Count how many ratings each movie receives
    val popularity = method match {
      case "count" => train.groupBy("movieId").agg(count("*").as("score"))
      case "positive_count" => train.groupBy("movieId").agg(sum(when(col("rating") >= 4.0, 1).otherwise(0)).as("score"))
      case _ => throw new IllegalArgumentException("Invalid method")
    }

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
    val methods = Seq("count", "positive_count")

    methods.foreach { method =>

      println(s"Scoring method: $method")

      val recommendations =
        PopularityBaseline.recommend(train, 10, method)

      recommendations.orderBy("userId", "rank").show(20, false)

      val metrics = Evaluator.evaluate(
        recommendations,
        test,
        k = 10,
        relevantThreshold = 4.0
      )

      metrics.show(false)
    }

    spark.stop()
  }
}
