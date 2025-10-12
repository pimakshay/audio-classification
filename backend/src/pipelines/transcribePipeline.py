import os
import csv
import glob
from datetime import datetime
import numpy as np
import logging
import whisper

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

class TranscribePipeline:
    def __init__(self, model_name="tiny"):
        self.model = whisper.load_model(model_name)

    def transcribe_audio_files(self, output_csv_file="transcriptions.csv", audio_data_dir="data/test"):
        """
        Transcribe audio files in the output directory and save the transcriptions to a csv file.
        """
        audio_files = glob.glob(os.path.join(audio_data_dir, "*.mp3"))
        logger.info(f"Found {len(audio_files)} audio files to process")
        with open(output_csv_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=[
                "audio_path", "filename", "transcript", "timestamp", "confidence",
            ])
            writer.writeheader()
            num_files = len(audio_files)
            for i, path in enumerate(audio_files, 1):
                logger.info(f"Processing {i}/{num_files}: {path}")
                
                try:
                    # Transcribe the audio
                    result = self.model.transcribe(path)
                    
                    # Calculate confidence from whisper segments
                    if result.get("segments"):
                        avg_logprobs = [s["avg_logprob"] for s in result["segments"]]
                        confidence = float(np.exp(np.mean(avg_logprobs)))
                    else:
                        confidence = 0.0
                    
                    timestamp = datetime.now().isoformat()

                    writer.writerow({
                        "audio_path": path,
                        "transcript": result["text"].strip(),
                        "timestamp": timestamp,
                        "confidence": round(confidence, 3),
                    })
                    
                except Exception as e:
                    logger.error(f"Error processing {path}: {e}")
                    # Write error row
                    writer.writerow({
                        "audio_path": path,
                        "filename": os.path.basename(path),
                        "transcript": f"ERROR: {str(e)}",
                        "timestamp": datetime.now().isoformat(),
                        "confidence": 0.0,
                    })

        logger.info("Transcription complete!")
    
    def transcribe_single(self, audio_file: str) -> dict:
        """
        Transcribe a single audio file and return the result.
        
        Args:
            audio_file: Path to the audio file
            
        Returns:
            Dictionary with transcript, confidence, and metadata
        """
        logger.info(f"Transcribing: {audio_file}")
        
        try:
            # Transcribe the audio
            result = self.model.transcribe(audio_file)
            
            # Calculate confidence from whisper segments
            if result.get("segments"):
                avg_logprobs = [s["avg_logprob"] for s in result["segments"]]
                confidence = float(np.exp(np.mean(avg_logprobs)))
            else:
                confidence = 0.0
            
            return {
                "filename": os.path.basename(audio_file),
                "transcript": result["text"].strip(),
                "confidence": round(confidence, 3),
                "success": True,
                "error": None
            }
            
        except Exception as e:
            logger.error(f"Error transcribing {audio_file}: {e}")
            return {
                "filename": os.path.basename(audio_file),
                "transcript": "",
                "confidence": 0.0,
                "success": False,
                "error": str(e)
            }