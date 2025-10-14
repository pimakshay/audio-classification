import os
import glob
import logging
from typing import List, Dict, Optional
import time

from backend.src.pipelines.classifier_pipeline import TextClassificationPipeline
from backend.src.pipelines.transcribePipeline import TranscribePipeline

logger = logging.getLogger(__name__)


class ModelInference:
    """Model inference class for audio classification."""
    
    def __init__(self, 
                 model_path: str, 
                 transcription_model: str = "tiny",
                 provider: str = "faster-whisper",
                 top_n_tokens: int = 5):
        """Initialize the ModelInference class.
        
        Args:
            model_path: Path to the saved model directory
            transcription_model: Whisper model name for transcription
            provider: Provider for transcription
            show_explanations: Whether to show explanations in predictions
            top_n_tokens: Number of tokens to show in explanations
        """
        self.model_path = model_path
        self.top_n_tokens = top_n_tokens
        
        # Load the trained pipeline
        logger.info(f"Loading model from: {model_path}")
        self.pipeline = TextClassificationPipeline.load(model_path)
        
        # Initialize transcription pipeline
        logger.info(f"Initializing transcription with model: {transcription_model}")
        self.transcriber = TranscribePipeline(model_name=transcription_model, provider=provider)
        
        # Label mapping
        self.label_names = {0: 'safe', 1: 'harmful'}
        
        logger.info("Model inference initialized successfully")
    
    def infer_single(self, audio_file: str, show_explanations:bool = False) -> Dict:
        """Infer classification for a single audio file.
        
        Args:
            audio_file: Path to the audio file
            
        Returns:
            Dictionary with prediction results
        """
        logger.info(f"Processing audio file: {audio_file}")
        
        # Check if file exists
        if not os.path.exists(audio_file):
            return {
                "filename": os.path.basename(audio_file),
                "transcript": "",
                "prediction": None,
                "confidence": 0.0,
                "explanation": None,
                "success": False,
                "error": f"File not found: {audio_file}"
            }
        
        # Transcribe the audio
        start_time = time.time()
        transcription_result = self.transcriber.transcribe_single(audio_file)
        end_time = time.time()
        transcription_time = (end_time - start_time) * 1000
        if not transcription_result["success"]:
            return {
                "filename": transcription_result["filename"],
                "transcript": transcription_result["transcript"],
                "prediction": None,
                "confidence": 0.0,
                "explanation": None,
                "success": False,
                "error": f"Transcription failed: {transcription_result['error']}"
            }
        
        # Get prediction
        transcript = transcription_result["transcript"]
        start_time = time.time()

        if show_explanations:
            # Get prediction with explanation
            predictions, probabilities, explanations = self.pipeline.predict_with_explanation(
                [transcript], top_n=self.top_n_tokens
            )
            prediction = predictions[0]
            confidence = probabilities[0][prediction]
            explanation = explanations[0]
        else:
            # Get simple prediction
            predictions = self.pipeline.predict([transcript])
            probabilities = self.pipeline.predict_proba([transcript])
            prediction = predictions[0]
            confidence = probabilities[0][prediction]
            explanation = None
        end_time = time.time()
        prediction_time = (end_time - start_time) * 1000
        time_taken = {
            "total_time": f"{round(transcription_time + prediction_time, 4)}ms",
            "transcription_time": f"{round(transcription_time, 4)}ms",
            "prediction_time": f"{round(prediction_time, 4)}ms"
        }

        return {
            "filename": transcription_result["filename"],
            "transcript": transcript,
            "time_taken": time_taken,
            "prediction": self.label_names[prediction],
            "confidence": round(confidence * 100, 1),
            "explanation": explanation,
            "success": True,
            "error": None
        }
    
    def infer_batch(self, audio_dir: str, show_explanations:bool=False) -> List[Dict]:
        """Infer classification for all audio files in a directory.
        
        Args:
            audio_dir: Path to directory containing audio files
            
        Returns:
            List of dictionaries with prediction results
        """
        logger.info(f"Processing audio directory: {audio_dir}")
        
        # Check if directory exists
        if not os.path.exists(audio_dir):
            logger.error(f"Directory not found: {audio_dir}")
            return []
        
        # Find all MP3 files
        audio_files = glob.glob(os.path.join(audio_dir, "*.mp3"))
        
        if not audio_files:
            logger.warning(f"No MP3 files found in directory: {audio_dir}")
            return []
        
        logger.info(f"Found {len(audio_files)} audio files to process")
        
        # Process each file
        results = []
        for i, audio_file in enumerate(audio_files, 1):
            logger.info(f"Processing {i}/{len(audio_files)}: {os.path.basename(audio_file)}")
            result = self.infer_single(audio_file, show_explanations)
            results.append(result)
        
        return results