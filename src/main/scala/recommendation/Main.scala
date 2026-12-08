package recommendation

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.SparkSession

object Main {

  // Validate two disjoint datasets
  def validateSplit(
      original: DataFrame,
      train: DataFrame,
      test: DataFrame,
      splitName: String
  ): Unit = {

    val totalCount = original.count()
    val trainCount = train.count()
    val testCount = test.count()

    // 1. Check total number of ratings
    require(
      trainCount + testCount == totalCount,
      s"$splitName: rating counts do not match"
    )

    // 2. Check for overlapping user-movie pairs
    val overlap = train
      .select("userId", "movieId")
      .intersect(
        test.select("userId", "movieId")
      )
      .count()

    require(
      overlap == 0,
      s"$splitName: overlapping ratings detected"
    )

    // 3. Check for unseen users
    val missingUsers = test
      .select("userId")
      .distinct()
      .except(
        train.select("userId").distinct()
      )
      .count()

    require(
      missingUsers == 0,
      s"$splitName: evaluation set contains unseen users"
    )

    println(s"$splitName validation passed!")
  }

  def main(args: Array[String]): Unit = {

    require(
      args.length >= 1,
      "Usage: Main <ratings.dat path>"
    )

    val spark = SparkSession.builder()
      .appName("CS651 Movie Recommendation")
      .getOrCreate()

    try {

      // 1. Load ratings
      val ratings = DataLoader
        .loadRatings(spark, args(0))
        .cache()

      // 2. Original Train/Test split
      val (train, test) =
        DataSplitter.splitRatings(
          ratings,
          trainRatio = 0.8,
          seed = 42L
        )

      train.cache()
      test.cache()

      validateSplit(
        ratings,
        train,
        test,
        "Train/Test"
      )

      // 3. Split training data into tuning train/validation
      val (tuningTrain, validation) =
        DataSplitter.splitRatings(
          train,
          trainRatio = 0.8,
          seed = 43L
        )

      tuningTrain.cache()
      validation.cache()

      validateSplit(
        train,
        tuningTrain,
        validation,
        "Tuning Train/Validation"
      )

      // 4. Check final three-way split
      val totalCount = ratings.count()
      val trainCount = train.count()
      val testCount = test.count()
      val tuningTrainCount = tuningTrain.count()
      val validationCount = validation.count()

      require(
        tuningTrainCount + validationCount + testCount ==
          totalCount,
        "Three-way split counts do not match total ratings"
      )

      // 5. Save all datasets
      train.write
        .mode("overwrite")
        .parquet("data/splits/train")

      test.write
        .mode("overwrite")
        .parquet("data/splits/test")

      tuningTrain.write
        .mode("overwrite")
        .parquet("data/splits/tuning_train")

      validation.write
        .mode("overwrite")
        .parquet("data/splits/validation")

      // 6. Print dataset statistics
      println("\n========================================")
      println("All split validation checks passed!")
      println("========================================")

      println(s"Total ratings: $totalCount")

      println("\nOriginal Train/Test Split:")
      println(s"Train ratings: $trainCount")
      println(s"Test ratings: $testCount")

      println("\nThree-way Split:")
      println(s"Tuning Train ratings: $tuningTrainCount")
      println(s"Validation ratings: $validationCount")
      println(s"Test ratings: $testCount")

      println("\nThree-way Split Ratios:")

      println(
        f"Tuning Train: ${tuningTrainCount.toDouble / totalCount * 100}%.2f%%"
      )

      println(
        f"Validation: ${validationCount.toDouble / totalCount * 100}%.2f%%"
      )

      println(
        f"Test: ${testCount.toDouble / totalCount * 100}%.2f%%"
      )

      // 7. Release cached datasets
      ratings.unpersist()
      train.unpersist()
      test.unpersist()
      tuningTrain.unpersist()
      validation.unpersist()

    } finally {
      spark.stop()
    }
  }
}