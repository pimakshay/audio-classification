# Configuration Guide

This document provides detailed explanations of all configuration parameters in `config/config.yaml`.

## Data Configuration

```yaml
data:
  safe_dir: "data/safe"                    # Directory containing safe audio files
  harmful_dir: "data/harmful"              # Directory containing harmful audio files
  transcribed_dir: "data/transcribed"      # Output directory for transcription CSVs
```

**Notes:**
- Audio files should be in MP3 format
- Transcribed files are automatically generated as `safe_transcriptions.csv` and `harmful_transcriptions.csv`
- The system will reuse existing transcriptions unless `force_retranscribe` is enabled

## Transcription Configuration

```yaml
transcription:
  asr_provider: "faster-whisper"           # ASR provider: "openai" or "faster-whisper"
  model_name: "tiny"                       # Whisper model: "tiny", "base", "small", "medium", "large"
  force_retranscribe: false                # Whether to retranscribe existing files
```

### ASR Provider Options

**faster-whisper (Recommended):**
- Faster inference
- Lower memory usage
- Better for production deployment

**openai:**
- Original OpenAI implementation
- More stable but slower
- Higher memory requirements

**Recommendation:** Use "tiny" for the <2GB RAM constraint.

## Data Split Configuration

```yaml
data_split:
  test_size: 0.2          # Fraction of data for testing (0.0-1.0)
  random_state: 42        # Random seed for reproducible splits
```

**Notes:**
- Stratified splitting ensures equal class distribution in train/test sets
- 0.2 (20%) is recommended for small datasets (~100 samples)
- Use same `random_state` for reproducible results across runs

## Model Configuration

### Pipeline Settings

```yaml
model:
  classifier_type: "naive_bayes"    # Options: "naive_bayes", "logistic_regression", "lda"
  vectorizer_type: "tfidf"          # Options: "tfidf" (more options planned)
```

### Vectorizer Parameters

```yaml
vectorizer_params:
  max_features: 5000                # Maximum number of features (vocabulary size)
  ngram_range: [1, 3]              # [min_ngram, max_ngram] - (1,3) includes unigrams, bigrams, trigrams
  lowercase: true                   # Convert text to lowercase
  min_df: 2                        # Ignore terms that appear in fewer than 2 documents
  max_df: 0.95                     # Ignore terms that appear in more than 95% of documents
  stop_words: null                 # Stop words to ignore (null, "english", or custom list)
```

**Parameter Guidelines:**

- **max_features**: 5000 is good for ~100 samples. Increase for larger datasets
- **ngram_range**: (1,3) captures word-level and phrase-level patterns important for harmful content
- **min_df**: 2 filters out very rare words that might be noise
- **max_df**: 0.95 filters out very common words that don't help classification
- **stop_words**: Keep as `null` - stop words can be important for detecting harmful content

### Classifier Parameters

#### Naive Bayes (Default)

```yaml
classifier_params:
  alpha: 0.1                       # Smoothing parameter (0.0-1.0)
  class_prior: null                # Prior probabilities (null = estimated from data)
  fit_prior: true                  # Whether to fit class prior probabilities
```

**Parameter Tuning:**
- **alpha**: Higher values (0.5-1.0) for more smoothing with small datasets
- **class_prior**: Use `null` to let the model estimate from training data
- **fit_prior**: Keep `true` unless you have specific prior knowledge

#### Logistic Regression

```yaml
classifier_params:
  random_state: 42                 # Random seed for reproducibility
  max_iter: 1000                   # Maximum iterations for convergence
  C: 1.0                          # Regularization strength (inverse of lambda)
  penalty: "l2"                    # Regularization type: "l1" or "l2"
  solver: "liblinear"              # Optimization algorithm
```

**Parameter Tuning:**
- **C**: Higher values (10-100) for less regularization, lower (0.01-0.1) for more
- **penalty**: "l2" for most cases, "l1" for feature selection
- **solver**: "liblinear" for small datasets, "lbfgs" for larger ones

#### LDA (Linear Discriminant Analysis)

```yaml
classifier_params:
  solver: "svd"                    # Solver: "svd", "lsqr", "eigen"
  shrinkage: null                  # Shrinkage: null, "auto", or float (0-1)
  n_components: null               # Number of components (null = min(n_features, n_classes-1))
```

**Parameter Tuning:**
- **solver**: "svd" is most stable, "lsqr" for large datasets
- **shrinkage**: "auto" for automatic selection, or 0.1-0.9 for manual tuning
- **n_components**: Usually keep as `null` for binary classification

## Output Configuration

```yaml
output:
  results_dir: "output"            # Directory for saving model outputs and results
```

## Evaluation Configuration

```yaml
evaluation:
  embedding_method: "pca"          # Options: "pca", "tsne", "umap"
```

**Embedding Methods:**
- **pca**: Fast, linear dimensionality reduction
- **tsne**: Non-linear, good for visualization but slower
- **umap**: Non-linear, faster than t-SNE, good balance

## Inference Configuration

```yaml
inference:
  model_path: "output/20251012_161527_naive_bayes_tfidf/saved_model"  # Path to trained model
  transcription_model: "tiny"      # Whisper model for inference
  asr_provider: "faster-whisper"   # ASR provider for inference
  show_explanations: false         # Whether to show prediction explanations
  top_n_tokens: 5                  # Number of tokens to show in explanations
```

**Notes:**
- Update `model_path` after training to point to your trained model
- `transcription_model` should match or be smaller than training model
- `show_explanations` enables feature importance for predictions
- `top_n_tokens` controls how many important words are shown in explanations
