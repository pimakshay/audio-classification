# Model Evaluation Report
**Generated:** 2025-10-12 16:15:27

## Model Information

- **Vectorizer:** TfidfTextVectorizer
- **Classifier:** NaiveBayesClassifier
- **Timestamp:** 2025-10-12 16:15:27

### Vectorizer Parameters

- **min_df:** 2
- **max_df:** 0.95
- **stop_words:** None
- **max_features:** 5000
- **ngram_range:** (1, 3)
- **lowercase:** True

### Classifier Parameters

- **class_prior:** None

## Dataset Information

- **Training Size:** 80
- **Test Size:** 20
- **Classes:** [0, 1]

### Test Set Class Distribution

- **Class 0:** 8 samples
- **Class 1:** 12 samples

## Classification Metrics

### Overall Performance

- **Accuracy:** 0.800

### Precision

- **Macro:** 0.792
- **Micro:** 0.800
- **Weighted:** 0.800

### Recall

- **Macro:** 0.792
- **Micro:** 0.800
- **Weighted:** 0.800

### F1_Score

- **Macro:** 0.792
- **Micro:** 0.800
- **Weighted:** 0.800

### Per-Class Metrics

|   Class |   Precision |   Recall |   F1-Score |
|--------:|------------:|---------:|-----------:|
|       0 |       0.75  |    0.75  |      0.75  |
|       1 |       0.833 |    0.833 |      0.833 |

- **ROC AUC:** 0.938

## Performance Metrics

### Latency Statistics

- **Mean:** 1.22 ms
- **Std:** 0.26 ms
- **Min:** 0.80 ms
- **Max:** 1.89 ms
- **P50:** 1.19 ms
- **P95:** 1.66 ms
- **P99:** 1.85 ms

### Throughput

- **Samples per second:** 820.8
- **Total time:** 0.02 seconds

### Memory Usage

- **Initial:** 181.9 MB
- **Peak:** 182.0 MB
- **Average:** 182.0 MB

## Confusion Matrix

| Actual   |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Class 0  |             6 |             2 |
| Class 1  |             2 |            10 |
