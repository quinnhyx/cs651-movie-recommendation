
# Movie Recommendation with Apache Spark

## 1. Project Overview

This project implements and evaluates movie recommendation algorithms
using Apache Spark and Scala on the MovieLens 1M dataset.

The main objectives are to:

- Implement collaborative filtering algorithms using Spark.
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
    │   ├── DataLoader.scala
    │   ├── DataSplitter.scala
    │   ├── Evaluator.scala
    │   ├── ItemBasedCF.scala
    │   ├── Main.scala
    │   ├── PopularityBaseline.scala
    │   └── UserBasedCF.scala
    ├── results/
    │   ├── algorithm_tuning/
    │   ├── computation_optimization/
    │   ├── final/
    │   ├── item_based/
    │   │   ├── performance/
    │   │   ├── final_test_catalog.log
    │   │   ├── final_test_summary.csv
    │   │   ├── final_test_v5.log
    │   │   └── validation_summary.csv
    │   ├── partition_tuning/
    │   ├── runtime_benchmark/
    │   ├── scalability/
    │   ├── algorithm_results.csv
    │   ├── final_results.csv
    │   └── performance_results.csv
    ├── figures/
    ├── make_item_figures.py
    ├── plot_results.py
    ├── pom.xml
    ├── requirements.txt
    ├── .gitignore
    └── README.md


## 5. Build and Data Preparation

### Build the Project

    mvn clean package

The compiled JAR is located at:

    target/movie-recommendation-1.0.jar

### Prepare the Dataset

    spark-submit \
      --class recommendation.Main \
      --master 'local[2]' \
      target/movie-recommendation-1.0.jar \
      data/ml-1m/ratings.dat

We split the dataset at the user level using fixed random
seeds to support reproducible experiments.

| Dataset | Number of Ratings |
|---|---:|
| Full Dataset | 1,000,209 |
| Training Set | 797,758 |
| Tuning Training Set | 635,723 |
| Validation Set | 162,035 |
| Test Set | 202,451 |

We use the tuning training and validation sets for algorithm
development and hyperparameter selection. We use the full
training set to construct the final models for test evaluation.

## 6. Recommendation Algorithms

### 6.1 Popularity-based Recommendation

The popularity-based approach recommends globally popular
movies that the target user has not previously rated.

We consider two popularity measures:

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
based on similarities between movies that users have liked.

The algorithm consists of four major stages:

1. Item similarity computation.
2. Top-N similar movie selection.
3. Candidate generation and score aggregation.
4. Top-K recommendation ranking.

The final model uses activity-weighted cosine similarity
to reduce the influence of highly active users. It aggregates
similarity scores from previously liked movies and applies
a popularity penalty to candidate scores.

The final configuration is:

| Parameter | Value |
|---|---:|
| Similarity | Activity-Weighted Cosine |
| Number of Neighbors | 20 |
| Minimum Common Positive Users | 10 |
| Similarity Exponent (Alpha) | 0.5 |
| Popularity Penalty (Beta) | 0.25 |
| Positive Rating Threshold | 4.0 |
| Recommendation Size (K) | 10 |
| Popularity Fallback | Disabled |
| Pair Generation Strategy | self_join |
| Shuffle Partitions | 8 |

The algorithm excludes previously rated movies from the
recommendation candidates.

The implementation supports two pair generation strategies:

- `self_join` (V5): generates movie pairs through a self-join
  on positive interactions using user IDs.
- `grouped` (V6): groups positively rated movies by user
  and generates movie pairs within each group.

Both strategies implement the same recommendation algorithm.
We retain `self_join` as the default pair generation strategy
because it achieves a lower runtime in our benchmark experiments.

## 7. Running Recommendation Algorithms

### 7.1 User-based Collaborative Filtering

#### Validation Evaluation

    spark-submit \
      --class recommendation.UserBasedCF \
      --master 'local[8]' \
      --conf spark.sql.shuffle.partitions=128 \
      target/movie-recommendation-1.0.jar \
      validation v16 false

#### Final Test Evaluation

    spark-submit \
      --class recommendation.UserBasedCF \
      --master 'local[8]' \
      --conf spark.sql.shuffle.partitions=128 \
      target/movie-recommendation-1.0.jar \
      test v16 false

The arguments specify the evaluation split, algorithm version,
and whether popularity fallback is enabled.

### 7.2 Item-based Collaborative Filtering

#### Validation Evaluation

    spark-submit \
      --class recommendation.ItemBasedCF \
      --master 'local[2]' \
      --driver-memory 2g \
      --conf spark.sql.shuffle.partitions=8 \
      target/movie-recommendation-1.0.jar \
      validation 20 10 0.25 0.5 true self_join

#### Final Test Evaluation

    spark-submit \
      --class recommendation.ItemBasedCF \
      --master 'local[2]' \
      --driver-memory 2g \
      --conf spark.sql.shuffle.partitions=8 \
      target/movie-recommendation-1.0.jar \
      test 20 10 0.25 0.5 true self_join

The arguments are specified in the following order:

| Argument | Description |
|---|---|
| mode | Evaluation split: validation or test |
| n | Number of similar movies per movie |
| minCommon | Minimum number of common positive users |
| beta | Popularity penalty |
| alpha | Similarity exponent |
| weighted | Enable user activity weighting |
| pairStrategy | self_join or grouped |

#### Reproducing Performance Experiments

To reproduce the grouped pair generation experiment (V6),
replace `self_join` with `grouped` in the validation command.
Keep two execution threads and eight shuffle partitions
for both strategies.

For shuffle partition tuning, use 8, 16, 32, 64, 128,
or 200 shuffle partitions while keeping two execution
threads and the `self_join` strategy.

For strong scaling, use `local[1]`, `local[2]`,
`local[4]`, or `local[8]` while keeping eight shuffle
partitions and the `self_join` strategy.

## 8. Evaluation Metrics

We evaluate recommendation quality using:

- Precision@10
- Recall@10
- NDCG@10
- User Coverage
- Full-K Coverage
- Average Recommendation Count
- Number of Distinct Recommended Movies

A movie is considered relevant if its held-out rating is
greater than or equal to 4.

We average accuracy metrics over users with at least one
relevant movie in the corresponding evaluation split.
Users who receive no recommendations contribute zero
to the accuracy metrics.

We also evaluate computational performance using:

- Total Recommendation Runtime
- Individual Stage Runtimes
- Speedup
- Parallel Efficiency

Recommendation runtime includes similarity computation,
neighborhood selection, candidate generation, and ranking.
It excludes data preprocessing, Spark initialization,
and evaluation metric computation.

## 9. Experimental Results

### 9.1 Recommendation Quality

The following table summarizes the final test results.

| Method | Precision@10 | Recall@10 | NDCG@10 | User Coverage | Unique Movies |
|---|---:|---:|---:|---:|---:|
| Popularity Count | 0.1513 | 0.0874 | 0.1770 | -- | -- |
| Positive Popularity | 0.1547 | 0.0916 | 0.1806 | 100% | -- |
| User-based CF | **0.2852** | **0.2031** | **0.3546** | 100% | 809 |
| Item-based CF | 0.2645 | 0.1788 | 0.3203 | 100% | **885** |

"--" indicates that the corresponding metric is not reported.

Both collaborative filtering methods outperform the
popularity-based baselines across all three accuracy metrics.

Compared with the positive popularity baseline, user-based
CF improves NDCG@10 by approximately 96.3%, while item-based
CF improves it by 77.3%.

Both collaborative filtering methods achieve 100% user
coverage among 6,017 eligible test users without
popularity fallback.

User-based CF achieves higher ranking accuracy, while
item-based CF recommends more distinct movies.

### 9.2 Algorithm Development

#### User-based CF

We evaluate multiple algorithm configurations on the
validation set, including:

- Raw and mean-centered cosine similarity.
- Binary cosine and Jaccard similarity.
- IUF-weighted similarity.
- Rating prediction and positive voting.
- Neighbor count and candidate support tuning.
- Similarity weighting and popularity penalization.

Through iterative algorithm development, validation NDCG@10
improves from approximately 0.0640 to 0.2295.

![User-based Algorithm Development](figures/01_algorithm_development.png)

#### Item-based CF

We improve item-based CF through:

- Neighborhood size tuning.
- Minimum common-user filtering.
- Popularity adjustment.
- Similarity exponent tuning.
- User activity weighting.

| Development Stage | Validation NDCG@10 |
|---|---:|
| Initial Binary Cosine | 0.1863 |
| Neighborhood Selection | 0.1884 |
| Common-User Filtering | 0.1893 |
| Popularity Adjustment | 0.1933 |
| Similarity Exponent | 0.1951 |
| Activity Weighting | **0.2041** |

The final model improves validation NDCG@10 by
approximately 9.6% compared with the initial model.

![Item-based Algorithm Development](figures/item_01_algorithm_development.png)

### 9.3 Computational Optimization

Computational optimization focuses on reducing intermediate
data processing costs and improving Spark execution efficiency.

#### User-based CF

We optimize candidate generation through broadcast joins,
precomputed similarity weights, and changes to the order
of aggregation and filtering.

The median recommendation runtime over three runs decreases
from 144.489 seconds to 139.093 seconds between the two
final optimization configurations.

| Configuration | Median Runtime (s) |
|---|---:|
| Optimized V14 | 144.489 |
| Final V16 | **139.093** |

We also examine different shuffle partition counts
using two execution threads.

| Shuffle Partitions | Runtime (s) |
|---:|---:|
| 8 | 208.084 |
| 16 | 206.673 |
| 32 | 205.963 |
| 64 | 182.292 |
| 128 | **172.444** |
| 200 | 189.795 |

Among the tested configurations, 128 shuffle partitions
achieve the lowest observed runtime.

![User-based Partition Tuning](figures/03_partition_tuning.png)

#### Item-based CF

We compare self-join pair generation (V5) with grouped
pair generation (V6) using two execution threads and
eight shuffle partitions.

The following table reports median runtimes across
three runs for each strategy.

| Strategy | Similarity Time (s) | Total Runtime (s) |
|---|---:|---:|
| Self-Join (V5) | **23.912** | **36.273** |
| Grouped (V6) | 31.742 | 43.794 |

Compared with V5, V6 increases similarity computation
time by 32.7% and total runtime by 20.7%.

Although V6 avoids the self-join, it still generates
the same movie pairs. Additional grouping and array
operations may introduce extra computational overhead.
We therefore retain the self-join implementation.

We also examine different shuffle partition counts
using two execution threads.

| Shuffle Partitions | Runtime (s) |
|---:|---:|
| 8 | **34.641** |
| 16 | 35.524 |
| 32 | 36.428 |
| 64 | 40.417 |
| 128 | 50.052 |
| 200 | 59.127 |

Eight shuffle partitions achieve the lowest observed
runtime among the tested configurations.

![Item-based Partition Tuning](figures/item_03_partition_tuning.png)

### 9.4 Scalability

We conduct strong scaling experiments using Spark local
mode with a fixed dataset and different numbers of
execution threads.

#### User-based CF

The experiments use the final V16 implementation
with 128 shuffle partitions.

| Threads | Runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 259.004 | 1.00x | 100.0% |
| 2 | 141.224 | 1.83x | 91.7% |
| 4 | 88.989 | 2.91x | 72.8% |
| 8 | **79.405** | **3.26x** | 40.8% |

Using eight execution threads reduces recommendation runtime
by approximately 69.3% compared with single-thread execution.

![User-based Strong Scaling](figures/04_strong_scaling.png)

![User-based Runtime Breakdown](figures/05_runtime_breakdown.png)

#### Item-based CF

The experiments use the self-join implementation
with eight shuffle partitions.

| Threads | Runtime (s) | Speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 47.231 | 1.00x | 100.0% |
| 2 | 34.641 | 1.36x | 68.2% |
| 4 | **33.203** | **1.42x** | 35.6% |
| 8 | 34.046 | 1.39x | 17.3% |

Four execution threads achieve the lowest observed runtime.
Increasing the number of threads to eight does not
provide further speedup.

Similarity computation remains the most expensive stage
across all tested thread counts.

![Item-based Strong Scaling](figures/item_04_strong_scaling.png)

The scalability experiments use different shuffle
partition settings for the two algorithms. They
characterize single-machine parallel performance
rather than multi-node scalability.

## 10. Reproducing the Figures

Experiment logs and summarized CSV files are stored
in the `results/` directory.

Create a Python virtual environment:

    python3 -m venv .env
    source .env/bin/activate
    python -m pip install -r requirements.txt

Generate the user-based CF figures:

    python plot_results.py

Generate the item-based CF figures:

    python make_item_figures.py

The repository includes the generated figures in
the `figures/` directory.

The figures use summarized experimental results and
representative historical experiment records.

The `results/item_based/` directory contains:

- Validation results and hyperparameter tuning summaries.
- Final test results.
- Shuffle partition tuning logs.
- Strong scaling experiment logs.
- Repeated V5 and V6 benchmark logs.

## 11. Limitations

- The experiments use only the MovieLens 1M dataset.
- We treat ratings of 4 or higher as positive feedback.
- Similarity computation can become expensive as the
  number of users or movies increases.
- Partition tuning and strong scaling experiments use
  one run per configuration.
- All scalability experiments use Spark local mode
  on a single machine rather than a multi-node cluster.
- The evaluation focuses primarily on recommendation
  accuracy rather than fairness, novelty, or long-term
  user satisfaction.

## 12. References

- GroupLens Research. MovieLens 1M Dataset.
  https://grouplens.org/datasets/movielens/1m/
- Apache Spark Documentation.
  https://spark.apache.org/docs/3.5.4/
