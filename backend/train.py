from backend.src.pipelines.transcribePipeline import TranscribePipeline
import logging
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from backend.src.pipelines.factory import TextClassifierFactory
from datetime import datetime
from backend.src.config import SystemConfig
from backend.src.evaluation.metrics import ModelEvaluator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

logger.info(" Starting Classifier Backend")


def train():
    config = SystemConfig(config_path="config/config.yaml")

    # step 0: get the config values
    data_dir = config.get("data.transcribed_dir")
    force_transcribe = config.get("transcription.force_retranscribe")
    transcription_model_name = config.get("transcription.model_name")
    classifier_type = config.get("model").get("classifier_type")
    vectorizer_type = config.get("model").get("vectorizer_type")
    classifier_params = config.get("model").get("classifier_params")
    vectorizer_params = config.get("model").get("vectorizer_params")
    results_dir = config.get("output.results_dir")
    embedding_method = config.get("evaluation.embedding_method")

    # step 1: check if the transcribed files already exist
    if not force_transcribe and ((os.path.exists(os.path.join(data_dir, "safe_transcriptions.csv")) and os.path.exists(os.path.join(data_dir, "harmful_transcriptions.csv")))):
        logger.info(" Transcribed files already exist. Using existing transcriptions")
    else:
        logger.info(" Transcribed files do not exist")
        # step 2: transcribe the audio files
        transcribe_pipeline = TranscribePipeline(
            model_name=transcription_model_name,
        )
        transcribe_pipeline.transcribe_audio_files(
                        output_csv_file=os.path.join(data_dir, "safe_transcriptions.csv"),
                        audio_data_dir=config.get("data.safe_dir")
        )
        transcribe_pipeline.transcribe_audio_files(
                        output_csv_file=os.path.join(data_dir, "harmful_transcriptions.csv"),
                        audio_data_dir=config.get("data.harmful_dir")
        )

    # step 3: load the transcribed files
    safe_df = pd.read_csv(os.path.join(data_dir, "safe_transcriptions.csv"))
    harmful_df = pd.read_csv(os.path.join(data_dir, "harmful_transcriptions.csv"))
    safe_df['label'] = 0
    harmful_df['label'] = 1
    combined_df = pd.concat([safe_df, harmful_df], ignore_index=True)
    logger.info(f" Loaded {len(safe_df)} safe samples and {len(harmful_df)} harmful samples")
    logger.info(f" Total samples: {len(combined_df)}")

    # step 4: split the data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        combined_df['transcript'].tolist(), 
        combined_df['label'].tolist(), 
        test_size=config.get("data_split.test_size"), 
        random_state=config.get("data_split.random_state"),
        stratify=combined_df['label'].tolist() # to ensure the train and test sets have the same distribution of labels
    )
    logger.info(f" Training samples: {len(X_train)}")
    logger.info(f" Test samples: {len(X_test)}")

    # step 5: create the text classification pipeline
    # classifier = "naive_bayes" #"lda"#"logistic_regression"
    # classifier_params = {
    #     "class_prior": None,
    #     "alpha": 0.1,
    #     # "shrinkage": "auto",
    #     # "n_components": 2,
    # }

    pipeline = TextClassifierFactory.create_pipeline(
        vectorizer_type=vectorizer_type,
        classifier_type=classifier_type,
        vectorizer_params=vectorizer_params,
        classifier_params=classifier_params
    )

    # step 6: train the pipeline
    pipeline.fit(X_train, y_train)
    logger.info(f" Pipeline trained")

    # step 7: save the pipeline
    time_now = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"{results_dir}/{time_now}_{classifier_type}_{vectorizer_type}"
    
    saved_model_dir = f"{output_dir}/saved_model"
    saved_path = pipeline.save(model_dir=saved_model_dir)
    logger.info(f" Pipeline saved to: {saved_path}")

    # step 8: comprehensive evaluation
    logger.info(" Running comprehensive evaluation...")

    # Run evaluation with all metrics and visualizations
    metrics = pipeline.evaluate(
        X_test=X_test,
        y_test=y_test,
        output_dir=output_dir,
        run_name=f"{classifier_type}_{vectorizer_type}"
    )
    
    # Print summary

    evaluator = ModelEvaluator()
    evaluator.metrics = metrics
    logger.info(evaluator.get_summary())
    
    # step 9: create embedding plots
    embedding_plot_path = f"{output_dir}/{embedding_method}_embedding_plot.png"
    pipeline.save_embedding_plot(embedding_plot_path, method=embedding_method)
    logger.info(f" Embedding plot saved to: {embedding_plot_path}")
    
    # step 10: show sample predictions
    logger.info(" Sample predictions:")
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    label_names = ['safe', 'harmful']

    for i, (text, true, pred, prob) in enumerate(zip(X_test, y_test, predictions, probabilities)):
        # if i < 5:  # Show only first 5 predictions
        logger.info("─" * 60)
        logger.info(f" Text: {text[:100]}{'...' if len(text) > 100 else ''}")  # truncate long text
        logger.info(f" Predicted: {label_names[pred]} ({prob[pred]*100:.1f}% confidence)")
        logger.info(f" Actual:    {label_names[true]}")

    logger.info(f" === Evaluation Complete ===")
    logger.info(f" Results saved to: {output_dir}")
    logger.info(f" Model saved to: {saved_path}")

if __name__ == "__main__":
    train()