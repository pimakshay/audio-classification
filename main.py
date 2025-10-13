from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
from backend.src.config import SystemConfig
from backend.infer import ModelInference
import os

import logging
GREEN = "\033[32m"
RESET = "\033[0m"
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format=f'{GREEN}%(levelname)s{RESET}: %(name)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # Console output
    ]
)

logger = logging.getLogger(__name__)

logger.info("Starting Classifier Backend")

def create_app():
    """Create and configure the FastAPI application"""
    app = FastAPI(title="Classifier Backend API", version="1.0.0")

    # Enable CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Allow all origins for development
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # load config
    config = SystemConfig(config_path='config/config.yaml')
    # Get inference settings from config
    inference_config = config.get("inference", {})

    # load ASR, classifier and vectorizer
    logger.info("Initializing model inference...")
    try:
        inference = ModelInference(
            model_path=inference_config.get("model_path"),
            transcription_model=inference_config.get("transcription_model", "tiny"),
            top_n_tokens=inference_config.get("top_n_tokens", 5)
        )
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        raise

    @app.post("/classify_audio")
    async def classify_audio(audio_file_path: str, show_explanations:bool=False):
        if not os.path.exists(audio_file_path):
            raise HTTPException(status_code=404, detail="Audio file not found")
            
        try:
            result = inference.infer_single(audio_file_path, show_explanations=show_explanations)
            return result
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            raise HTTPException(status_code=500, detail="Classification failed")

    @app.post("/classify_audio_batch")
    async def classify_audio_batch(audio_dir_path: str, show_explanations:bool=False):
        if not os.path.exists(audio_dir_path):
            raise HTTPException(status_code=404, detail="Directory not found")
            
        try:
            result = inference.infer_batch(audio_dir_path, show_explanations)
            return result
        except Exception as e:
            logger.error(f"Batch classification failed: {e}")
            raise HTTPException(status_code=500, detail="Batch classification failed")

    @app.post("/classify_text")
    async def classify_text(transcribed_text: str):
        pipeline = inference.pipeline
        # Get simple prediction
        predictions = pipeline.predict([transcribed_text])
        probabilities = pipeline.predict_proba([transcribed_text])
        prediction = predictions[0]
        confidence = probabilities[0][prediction] * 100
        explanation = None        

        # Map prediction to label
        label_names = {0: 'safe', 1: 'harmful'}
        prediction_label = label_names[prediction]
        
        # Create result
        result = {
            "text": transcribed_text,
            "prediction": prediction_label,
            "confidence": round(confidence, 1),
            "explanation": explanation
        }    
        return result

    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Health check endpoint"""
        return {"status": "healthy", "timestamp": datetime.now().isoformat()}

    return app

# Create the app instance
app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)