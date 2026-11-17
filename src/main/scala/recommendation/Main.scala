
package recommendation

import org.apache.spark.sql.SparkSession

object Main {
  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("CS651 Movie Recommendation")
      .getOrCreate()

    import spark.implicits._

    val ratings = Seq(
      (1, 101, 5.0),
      (1, 102, 4.0),
      (2, 101, 4.0),
      (2, 103, 5.0)
    ).toDF("userId", "movieId", "rating")

    ratings.show()

    println("Spark test successful!")

    spark.stop()
  }
}