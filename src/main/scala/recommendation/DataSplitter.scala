
package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object DataSplitter {

  def splitRatings(
      ratings: DataFrame,
      trainRatio: Double = 0.8,
      seed: Long = 42L
  ): (DataFrame, DataFrame) = {

    require(trainRatio > 0.0 && trainRatio < 1.0)

    val userWindow = Window
    .partitionBy("userId")
    .orderBy(
        xxhash64(
        col("userId"),
        col("movieId"),
        col("timestamp"),
        lit(seed)
        ),
        col("movieId"),
        col("timestamp")
    )

    val countWindow = Window
      .partitionBy("userId")

    val ranked = ratings
      .withColumn("rowNum", row_number().over(userWindow))
      .withColumn("userCount", count(lit(1)).over(countWindow))
      .withColumn(
        "trainCount",
        greatest(
          lit(1),
          floor(col("userCount") * trainRatio).cast("int")
        )
      )

    val train = ranked
      .filter(col("rowNum") <= col("trainCount"))
      .drop("rowNum", "userCount", "trainCount")

    val test = ranked
      .filter(col("rowNum") > col("trainCount"))
      .drop("rowNum", "userCount", "trainCount")

    (train, test)
    
  }
}
