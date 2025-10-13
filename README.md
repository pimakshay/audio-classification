# Audio Classification
A lightweight audio classification system that detects harmful content in audio files using speech-to-text transcription and machine learning classification. Designed to run efficiently on resource-constrained devices (<2GB RAM).

## Features

- **Audio Classification**: Classify audio files as safe or harmful
- **Text Classification**: Direct text classification without audio processing
- **Batch Processing**: Process multiple files at once
- **REST API**: FastAPI-based web service for easy integration
- **Lightweight**: Optimized for low-memory environments

# Objective

## constraints
1. <2GB RAM
2. Can use pre-trained models (but must be self-contained)
3. Only ~100 labelled audio clips for training

## considerations
1. Transfer learning from a pretrained model
2. Classification modality:
- Direct audio classification (end-to-end audio model) 
- Transcription+text classification
    * Since “harmful” depends mainly on linguistic content (what is said, not tone), text-based methods are preferred.

3. Model must be small enough to fit laptops or even mobile devices

# Approach
- Direct audio classification
    - Train or fine-tune an audio model (e.g., VGGish, YAMNet, Wav2Vec2) to classify harmful vs safe directly from the waveform.
    - Pros: Better at classification as it captures non-verbal cues, handles audio data directly, 
    - Cons: needs large datasets in hundreds of hours, high latency, not interpretable

- Classical Classifiers:
    - Pipeline: `Audio → ASR (Whisper Tiny) → Transcript → Embed (TF-IDF / MiniLM / BERT) → Classifier (Naive Bayes / LDA / LR)`
    - Pros: faster, probabilistic, interpretable, pipeline steps can be optimized separately
    - Cons: not advanced, needs text embedding model, needs ASR model

# Quick Start
## installation: 
- install uv, uv sync
### start application: (Recommended)
- source ./.venv/bin/activate --> python main.py
- visit localhost:8000/docs
- try `/classify_audio` by inputting audio file path
- try `/classify_audio_batch` to process all the audio files in a folder

### Alternate option is to run `classify_audio.py` (not recommended)
**Usage:**
```bash
python classify_audio.py --audio_file path/to/audio.mp3 [--explain]
python classify_audio.py --audio_dir path/to/directory [--explain]
```

# Inference
### output response
```
{
  "filename": "filename",
  "transcript": "Transcribed audio text",
  "time_taken": {
    "total_time": "inference time",
    "transcription_time": "transcription time",
    "prediction_time": "classifier prediction time"
  },
  "prediction": "safe or harmful",
  "confidence": prediction_confidence,
  "explanation": "prediction explanation",
  "success": true,
  "error": null
}
```

### Advanced setup (choosing models and parameters)
## open config/config.yaml
```
inference:
    model_path: set trained model path
    asr_provider: "faster-whispher" # model to use for speech recognition
    transcription_model: "tiny" # asr model to use provided by asr_provider
```

# Training
## open config/config.yaml
### set data paths
### select ASR model and provider
- ASR Provider options: openai, faster-whisper
### select classifier and vectorizer models
- Model options: Logistic regression, LDA, and Naive Bayes
- Vectorizer options: TFIDF
### set their parameters

## Running scripts
- activate environment: `source ./.venv/bin/activate`
- Run training pipeline: `python train_classifier.py`
- Results are saved to `output/{timestamp}_{classifier_model}_{vectorizer_model}`
- Replace the `inference.model_path` with newly trained model `output/{timestamp}_{classifier_model}_{vectorizer_model}/saved_model`
- Try `localhost:8000/classify_audio`


## Findings
1. Inference on one audio file transcription on lenovo thinkpad E15
2. Training time for classical models
3. Training time for pre-trained models
4. Sentence embeddings (openai) + classical logistic regression
