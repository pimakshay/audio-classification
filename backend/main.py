

# audio dataset: 
# /data/safe/*.mp3 --> audio clips with safe content
# /data/harmful/*.mp3 --> audio clips with harmful content

# download transcription model to models/asr/whisper/
# model requirements: should be small enough to fit in 2GB RAM
# model requirements: should be able to transcribe audio clips in real-time
# model requirements: should be able to transcribe audio clips in multiple languages

# output:
# store transcribed audio clips in a csv file with the following columns:
# - audio_path: path to the audio clip
# - transcript: transcribed text
# - duration: duration of the audio clip
# - timestamp: timestamp of the audio clip


from backend.src.pipelines.transcribe import TranscribePipeline

def main():
    transcribe_pipeline = TranscribePipeline(
        model_name="tiny",
    )
    transcribe_pipeline.transcribe_audio_files(
                    output_csv_file="safe_transcriptions.csv",
                    output_dir="data/safe"
    )
    transcribe_pipeline.transcribe_audio_files(
                    output_csv_file="harmful_transcriptions.csv",
                    output_dir="data/harmful"
    )

if __name__ == "__main__":
    main()