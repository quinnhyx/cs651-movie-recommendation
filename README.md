
# Movie Recommendation with Apache Spark

## 1. Project Overview

This project implements and evaluates movie recommendation algorithms
using Apache Spark and Scala on the MovieLens 1M dataset.

The main objectives are to:

- Implement scalable collaborative filtering algorithms.
- Compare personalized recommendations with popularity-based baselines.
- Improve top-K recommendation quality through algorithm optimization.
- Optimize computational performance using Spark.
- Evaluate parallel scalability under different execution configurations.

The project includes three recommendation approaches:

- Popularity-based Recommendation
- User-based Collaborative Filtering
- Item-based Collaborative Filtering

## 2. Environment

- Ubuntu 24.04
- Java 8
- Apache Maven 3.3.9
- Apache Spark 3.5.4
- Scala 2.12
- Python 3 (for result visualization)

Python dependencies are listed in `requirements.txt`.

## 3. Dataset

We use the MovieLens 1M dataset provided by GroupLens.

Dataset website:
https://grouplens.org/datasets/movielens/1m/

The dataset contains:

| Statistic | Value |
|---|---:|
| Ratings | 1,000,209 |
| Users | 6,040 |
| Rated Movies | 3,706 |
| Rating Scale | 1-5 |

The rating records have the following format:

    UserID::MovieID::Rating::Timestamp

### Download the Dataset

    mkdir -p data
    wget https://files.grouplens.org/datasets/movielens/ml-1m.zip -O data/ml-1m.zip
    unzip data/ml-1m.zip -d data/

If certificate verification fails on the execution server,
download the dataset through a trusted local browser and
transfer the extracted files to the `data/` directory.

The expected input file is:

    data/ml-1m/ratings.dat

Raw datasets and generated Parquet files are excluded from
version control.

## 4. Project Structure

    cs651-movie-recommendation/
    ├── src/main/scala/recommendation/
    │   ├── Main.scala
    │   ├── DataLoader.scala
    │   ├── DataSplitter.scala
    │   ├── Evaluator.scala
    │   ├── PopularityBaseline.scala
    │   ├── UserBasedCF.scala
    │   └── ItemBasedCF.scala
    ├── data/
    ├── results/
    │   ├── algorithm_tuning/
    │   ├── computation_optimization/
    │   ├── partition_tuning/
    │   ├── runtime_benchmark/
    │   ├── scalability/
    │   ├── final/
    │   ├── algorithm_results.csv
    │   ├── performance_results.csv
    │   └── final_results.csv
    ├── figures/
    ├── plot_results.py
    ├── requirements.txt
    ├── pom.xml
    └── README.md

## 5. Build and Data Preparation

### Build the Project

    mvn clean package

The compiled JAR is located at:

    target/movie-recommendation-1.0.jar

### Prepare the Dataset

    spark-submit \
      --class recommendation.Main \
      --master local[2] \
      target/movie-recommendation-1.0.jar \
      data/ml-1m/ratings.dat

The dataset is split at the user level using fixed random seeds
to support reproducible experiments.

| Dataset | Number of Ratings |
|---|---:|
| Full Dataset | 1,000,209 |
| Training Set | 797,758 |
| Tuning Training Set | 635,723 |
| Validation Set | 162,035 |
| Test Set | 202,451 |

The tuning training and validation sets are used for algorithm
development and hyperparameter selection. The full training set
is used for final test evaluation.

## 6. Recommendation Algorithms

### 6.1 Popularity-based Recommendation

The popularity-based approach recommends globally popular
movies that the target user has not previously rated.

Two popularity measures are considered:

- Count: total number of ratings received by each movie.
- Positive Count: number of ratings greater than or equal to 4.

These approaches serve as non-personalized baselines.

### 6.2 User-based Collaborative Filtering

The user-based approach identifies users with similar movie
preferences and generates personalized recommendations
from their historical interactions.

The final algorithm consists of four major stages:

1. User similarity computation.
2. Top-N neighbor selection.
3. Candidate generation.
4. Candidate scoring and top-K ranking.

The final model uses Inverse User Frequency (IUF) weighted
binary cosine similarity, similarity-weighted positive voting,
and popularity-adjusted ranking.

The final configuration is:

| Parameter | Value |
|---|---:|
| Similarity | IUF Binary Cosine |
| Number of Neighbors | 1500 |
| Minimum Common Positive Movies | 1 |
| Minimum Candidate Support | 5 |
| Similarity Exponent (Alpha) | 2.0 |
| Popularity Penalty (Beta) | 0.45 |
| Positive Rating Threshold | 4.0 |
| Recommendation Size (K) | 10 |
| Popularity Fallback | Disabled |
| Shuffle Partitions | 128 |

The algorithm excludes previously rated movies from the
recommendation candidates.

### 6.3 Item-based Collaborative Filtering

The item-based approach generates personalized recommendations
based on relationships between movies rather than relationships
between users.

## 7. Running User-based Collaborative Filtering

### Validation Evaluation

    spark-submit \
      --class recommendation.UserBasedCF \
      --master local[8] \
      --conf spark.sql.shuffle.partitions=128 \
      target/movie-recommendation-1.0.jar \
      validation v16 false

### Final Test Evaluation

    spark-submit \
      --class recommendation.UserBasedCF \
      --master local[8] \
      --conf spark.sql.shuffle.partitions=128 \
      target/movie-recommendation-1.0.jar \
      test v16 false

The arguments specify the evaluation split, algorithm version,
and whether popularity fallback is enabled.

## 8. Evaluation Metrics

Recommendation quality is evaluated using:

- Precision@10
- Recall@10
- NDCG@10
- User Coverage
- Full-K Coverage
- Average Recommendation Count

A movie is considered relevant if its held-out rating is
greater than or equal to 4.

Accuracy metrics are averaged over users with at least one
relevant movie in the corresponding evaluation split.

## 9. Experimental Results

### 9.1 Recommendation Quality

The following results are obtained on the test set.

| Method | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity Count | 0.1513 | 0.0874 | 0.1770 |
| Positive Popularity | 0.1547 | 0.0916 | 0.1806 |
| Initial User-based CF | 0.0201 | 0.0073 | 0.0217 |
| Final User-based CF | **0.2852** | **0.2031** | **0.3546** |

The final user-based collaborative filtering algorithm achieves
100% user coverage and full-K coverage among 6,017 eligible
test users without popularity fallback.

Compared with the positive popularity baseline, the final
user-based model improves NDCG@10 by approximately 96.3%.

![Recommendation Quality](figures/02_recommendation_quality.png)

### 9.2 Algorithm Development

Multiple algorithm configurations were evaluated on the
validation set, including:

- Raw and mean-centered cosine similarity.
- Binary cosine and Jaccard similarity.
- IUF-weighted similarity.
- Rating prediction and positive voting.
- Neighbor count and candidate support tuning.
- Similarity weighting and popularity penalization.

Through iterative algorithm development, validation NDCG@10
improved from approximately 0.0640 to 0.2295.

![Algorithm Development](figures/01_algorithm_development.png)

### 9.3 Computational Optimization

Computational optimization focuses on reducing intermediate
data processing costs and improving Spark execution efficiency.

The median recommendation runtime over three runs decreased
from 144.489 seconds to 139.093 seconds between the two
final optimization configurations.

| Configuration | Median Runtime (s) |
|---|---:|
| Optimized V14 | 144.489 |
| Final V16 | 139.093 |

Shuffle partition tuning was also conducted to identify
an effective execution configuration.

| Shuffle Partitions | Runtime (s) |
|---:|---:|
| 8 | 208.084 |
| 16 | 206.673 |
| 32 | 205.963 |
| 64 | 182.292 |
| 128 | 172.444 |
| 200 | 189.795 |

Among the tested configurations, 128 shuffle partitions
achieved the lowest observed runtime.

![Partition Tuning](figures/03_partition_tuning.png)

### 9.4 Scalability

Strong scaling experiments were conducted using Spark local
mode with a fixed dataset and different numbers of execution
threads.

| Threads | Runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 259.004 | 1.00x | 100.00% |
| 2 | 141.224 | 1.83x | 91.70% |
| 4 | 88.989 | 2.91x | 72.76% |
| 8 | 79.405 | 3.26x | 40.77% |

Using eight execution threads reduces recommendation runtime
by approximately 69.34% compared with single-thread execution.

![Strong Scaling](figures/04_strong_scaling.png)

![Runtime Breakdown](figures/05_runtime_breakdown.png)

## 10. Reproducing the Figures

The experiment logs and summarized CSV files are stored
in the `results/` directory.

Create a Python virtual environment:

    python3 -m venv .env
    source .env/bin/activate
    python -m pip install -r requirements.txt

Generate the figures:

    python plot_results.py

The generated PNG and PDF files are saved in `figures/`.

Most figures are generated directly from the summarized CSV
files. The algorithm development figure additionally uses
representative historical experiment records.

## 11. Limitations

- The experiments use the MovieLens 1M dataset only.
- User similarity computation can become expensive as the
  number of users increases.
- Scalability experiments are conducted in single-machine
  Spark local mode rather than a multi-node cluster.
- Partition tuning and strong scaling results are based on
  single runs per configuration.
- The test set was used during early exploratory experiments
  before the validation-based tuning procedure was established.
- The evaluation focuses primarily on recommendation accuracy
  rather than fairness, novelty, or long-term user satisfaction.

## 12. References

- GroupLens Research. MovieLens 1M Dataset.
  https://grouplens.org/datasets/movielens/1m/
- Apache Spark Documentation.
  https://spark.apache.org/docs/latest/
