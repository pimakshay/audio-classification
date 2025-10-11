from backend.src.pipelines.transcribePipeline import TranscribePipeline
import logging
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from backend.src.pipelines.factory import TextClassifierFactory
from datetime import datetime

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

def main():

    # step 1: check if the transcribed files already exist
    if os.path.exists("data/transcribed/safe_transcriptions.csv") and os.path.exists("data/transcribed/harmful_transcriptions.csv"):
        logger.info("Transcribed files already exist. Using existing transcriptions")
    else:
        logger.info("Transcribed files do not exist")
        # step 2: transcribe the audio files
        transcribe_pipeline = TranscribePipeline(
            model_name="tiny",
        )
        transcribe_pipeline.transcribe_audio_files(
                        output_csv_file="data/transcribed/safe_transcriptions.csv",
                        output_dir="data/safe"
        )
        transcribe_pipeline.transcribe_audio_files(
                        output_csv_file="data/transcribed/harmful_transcriptions.csv",
                        output_dir="data/harmful"
        )

    # step 3: load the transcribed files
    safe_df = pd.read_csv("data/transcribed/safe_transcriptions.csv")
    harmful_df = pd.read_csv("data/transcribed/harmful_transcriptions.csv")
    safe_df['label'] = 0
    harmful_df['label'] = 1
    combined_df = pd.concat([safe_df, harmful_df], ignore_index=True)
    print(f"Loaded {len(safe_df)} safe samples and {len(harmful_df)} harmful samples")
    print(f"Total samples: {len(combined_df)}")

    # step 4: split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        combined_df['transcript'].tolist(), 
        combined_df['label'].tolist(), 
        test_size=0.2, 
        random_state=42,
        stratify=combined_df['label'].tolist() # to ensure the train and test sets have the same distribution of labels
    )
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")

    # step 5: create the text classification pipeline
    classifier = "logistic_regression"
    vectorizer = "tfidf"
    pipeline = TextClassifierFactory.create_pipeline(
        vectorizer_type=vectorizer,
        classifier_type=classifier,
        vectorizer_params={
            "max_features": 3000,
            "ngram_range": (1, 2),
            "lowercase": True
        },
        classifier_params={
            "random_state": 42,
            "max_iter": 1000,
            "C": 1.0
        }
    )

    # step 6: train the pipeline
    pipeline.fit(X_train, y_train)
    print(f"Pipeline trained")

    # step 7: save the pipeline
    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"models/text_classifier/{time_now}_{classifier}_{vectorizer}"
    saved_path = pipeline.save(model_dir=save_dir)
    print(f"Pipeline saved to: {saved_path}")

    # step 8: make predictions
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)

    label_names = ['safe', 'harmful']

    for text, true, pred, prob in zip(X_test, y_test, predictions, probabilities):
        print("─" * 60)
        print(f"Text: {text[:100]}{'...' if len(text) > 100 else ''}")  # truncate long text
        print(f"Predicted: {label_names[pred]} ({prob[pred]*100:.1f}% confidence)")
        print(f"Actual:    {label_names[true]}")

    print("\n=== Classification Complete ===")    

    # step 9: create embedding plots
    embedding_method = 'pca'
    embedding_plot_path = f"{save_dir}/{embedding_method}_embedding_plot.png"
    pipeline.save_embedding_plot(embedding_plot_path, method=embedding_method)
    print(f"Embedding plot saved to: {embedding_plot_path}")

if __name__ == "__main__":
    main()