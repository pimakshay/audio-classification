import os
import csv
import glob
from datetime import datetime
import numpy as np
import logging
import whisper
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

class TranscribePipeline:
    def __init__(self, model_name="tiny", provider="faster-whisper"):
        self.asr_provider = provider
        if provider=="openai":
            self.model = whisper.load_model(model_name)
        elif provider=="faster-whisper":
            self.model = WhisperModel("tiny.en")

    def infer_asr(self, audio_path:str):
        if self.asr_provider=="openai":
            # Transcribe the audio
            result = self.model.transcribe(audio_path)
            transcribed_text = result["text"].strip()
            # Calculate confidence from whisper segments
            if result.get("segments"):
                avg_logprobs = [s["avg_logprob"] for s in result["segments"]]
                confidence = float(np.exp(np.mean(avg_logprobs)))
            else:
                confidence = 0.0
        elif self.asr_provider=="faster-whisper":
            segments, info = self.model.transcribe(audio_path)
            segment_list = list(segments)
            transcribed_text = " ".join([seg.text.strip() for seg in segment_list]).strip()
           
            if segment_list:
                avg_logprobs = [seg.avg_logprob for seg in segment_list if seg.avg_logprob is not None]
                confidence = float(np.exp(np.mean(avg_logprobs))) if avg_logprobs else 0.0
            else:
                confidence = 0.0

        return transcribed_text, confidence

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
                   
                    transcribed_text, confidence = self.infer_asr(path)
                    
                    timestamp = datetime.now().isoformat()

                    writer.writerow({
                        "audio_path": path,
                        "transcript": transcribed_text, #result["text"].strip(),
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
            transcribed_text, confidence = self.infer_asr(audio_file)

            return {
                "filename": os.path.basename(audio_file),
                "transcript": transcribed_text,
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