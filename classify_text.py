"""
Text Classification Inference Script

This script loads a trained model and classifies text as safe or harmful.
Usage:
    python classify_text.py --text "hello world"
    python classify_text.py --text "bomb threat attack" --explain
    python classify_text.py --text_file sample.txt
"""

import argparse
import logging
import os
import sys
from typing import List, Dict

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.src.config import SystemConfig
from backend.src.pipelines.classifier_pipeline import TextClassificationPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_result(result: Dict, show_explanation: bool = False):
    """Print a single prediction result in a readable format.
    
    Args:
        result: Dictionary containing prediction results
        show_explanation: Whether to show explanation
    """
    print("─" * 60)
    print(f"Text: {result['text'][:100]}{'...' if len(result['text']) > 100 else ''}")
    print(f"Prediction: {result['prediction']} ({result['confidence']}% confidence)")
    
    if show_explanation and result['explanation']:
        print(f"Reason: {result['explanation']}")


def main():
    """Main function for the text classification script."""
    parser = argparse.ArgumentParser(
        description="Classify text as safe or harmful using a trained model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --text "hello world"
  %(prog)s --text "bomb threat attack" --explain
  %(prog)s --text_file sample.txt
        """
    )
    
    # Input arguments (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--text', 
        type=str, 
        help='Text to classify'
    )
    input_group.add_argument(
        '--text_file', 
        type=str, 
        help='Path to text file to classify'
    )
    
    # Optional arguments
    parser.add_argument(
        '--config', 
        type=str, 
        default='config/config.yaml',
        help='Path to config file (default: config/config.yaml)'
    )
    parser.add_argument(
        '--explain', 
        action='store_true',
        help='Show explanations for predictions (overrides config setting)'
    )
    parser.add_argument(
        '--model_path', 
        type=str,
        help='Path to saved model directory (overrides config setting)'
    )
    parser.add_argument(
        '--top_n_tokens',
        type=int,
        help='Number of tokens to show in explanations (overrides config setting)'
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        logger.info(f"Loading configuration from: {args.config}")
        config = SystemConfig(config_path=args.config)
        
        # Get inference settings from config
        inference_config = config.get("inference", {})
        
        # Override config with command line arguments
        model_path = args.model_path or inference_config.get("model_path")
        show_explanations = args.explain or inference_config.get("show_explanations", False)
        top_n_tokens = args.top_n_tokens or inference_config.get("top_n_tokens", 5)
        
        # Validate model path
        if not model_path:
            logger.error("No model path specified in config or command line")
            sys.exit(1)
        
        if not os.path.exists(model_path):
            logger.error(f"Model path does not exist: {model_path}")
            sys.exit(1)
        
        # Load the trained pipeline
        logger.info(f"Loading model from: {model_path}")
        pipeline = TextClassificationPipeline.load(model_path)
        
        # Get text to classify
        if args.text:
            text = args.text
        elif args.text_file:
            if not os.path.exists(args.text_file):
                logger.error(f"Text file not found: {args.text_file}")
                sys.exit(1)
            with open(args.text_file, 'r', encoding='utf-8') as f:
                text = f.read().strip()
        
        # Classify text
        logger.info("Classifying text...")
        
        if show_explanations:
            # Get prediction with explanation
            predictions, probabilities, explanations = pipeline.predict_with_explanation(
                [text], top_n=top_n_tokens
            )
            prediction = predictions[0]
            confidence = probabilities[0][prediction] * 100
            explanation = explanations[0]
        else:
            # Get simple prediction
            predictions = pipeline.predict([text])
            probabilities = pipeline.predict_proba([text])
            prediction = predictions[0]
            confidence = probabilities[0][prediction] * 100
            explanation = None
        
        # Map prediction to label
        label_names = {0: 'safe', 1: 'harmful'}
        prediction_label = label_names[prediction]
        
        # Create result
        result = {
            "text": text,
            "prediction": prediction_label,
            "confidence": round(confidence, 1),
            "explanation": explanation
        }
        
        # Print result
        print_result(result, show_explanations)
        
        logger.info("Classification complete!")
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
