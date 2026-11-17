
package recommendation

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object DataLoader {

  def loadRatings(
      spark: SparkSession,
      path: String
  ): DataFrame = {

    import spark.implicits._

    spark.read.textFile(path)
      .map { line =>
        val fields = line.split("::")

        (
          fields(0).toInt,
          fields(1).toInt,
          fields(2).toDouble,
          fields(3).toLong
        )
      }
      .toDF("userId", "movieId", "rating", "timestamp")
  }
}
