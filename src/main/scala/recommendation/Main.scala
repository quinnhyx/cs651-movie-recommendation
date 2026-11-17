
package recommendation

import org.apache.spark.sql.SparkSession

object Main {

  def main(args: Array[String]): Unit = {

    require(
      args.length >= 1,
      "Usage: Main <ratings.dat path>"
    )

    val spark = SparkSession.builder()
      .appName("CS651 Movie Recommendation")
      .getOrCreate()

    try {
      val ratings = DataLoader.loadRatings(spark, args(0))

      println(s"Total ratings: ${ratings.count()}")

      val (train, test) =
        DataSplitter.splitRatings(ratings)

      val totalCount = ratings.count()
      val trainCount = train.count()
      val testCount = test.count()

      require(
        trainCount + testCount == totalCount,
        "Train/Test counts do not match total ratings"
      )

      val overlap = train
        .select("userId", "movieId", "rating", "timestamp")
        .intersect(
          test.select("userId", "movieId", "rating", "timestamp")
        )
        .count()

      require(overlap == 0, "Train/Test overlap detected")

      val missingUsers = test.select("userId").distinct()
        .except(train.select("userId").distinct())
        .count()

      require(missingUsers == 0, "Test contains unseen users")

      train.write.mode("overwrite").parquet("data/splits/train")
      test.write.mode("overwrite").parquet("data/splits/test")
      
      println("All split validation checks passed!")

      println(s"Train ratings: ${trainCount}")
      println(s"Test ratings: ${testCount}")

      train.show(5)
      test.show(5)
    } finally {
      spark.stop()
    }
  }
}
