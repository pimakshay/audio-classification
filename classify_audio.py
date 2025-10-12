"""
Audio Classification Inference Script

This script loads a trained model and classifies audio files as safe or harmful.

Usage:
    python classify_audio.py --audio_file sample.mp3
    python classify_audio.py --audio_dir data/test
    python classify_audio.py --audio_file sample.mp3 --explain
    python classify_audio.py --audio_file sample.mp3 --model_path output/my_model/saved_model
"""

import argparse
import logging
import os
import sys
from typing import List, Dict

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from backend.src.config import SystemConfig
from backend.infer import ModelInference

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
    print(f"File: {result['filename']}")
    
    if not result['success']:
        print(f"Error: {result['error']}")
        return
    
    print(f"Transcript: {result['transcript'][:100]}{'...' if len(result['transcript']) > 100 else ''}")
    print(f"Prediction: {result['prediction']} ({result['confidence']}% confidence)")
    
    if show_explanation and result['explanation']:
        print(f"Reason: {result['explanation']}")


def print_batch_summary(results: List[Dict]):
    """Print a summary of batch processing results.
    
    Args:
        results: List of prediction results
    """
    if not results:
        print("No results to summarize.")
        return
    
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print("\n" + "=" * 60)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total files processed: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    
    if successful:
        # Count predictions
        safe_count = len([r for r in successful if r['prediction'] == 'safe'])
        harmful_count = len([r for r in successful if r['prediction'] == 'harmful'])
        
        print(f"Safe predictions: {safe_count}")
        print(f"Harmful predictions: {harmful_count}")
        
        # Show average confidence
        avg_confidence = sum(r['confidence'] for r in successful) / len(successful)
        print(f"Average confidence: {avg_confidence:.1f}%")
    
    if failed:
        print(f"\nFailed files:")
        for result in failed:
            print(f"  - {result['filename']}: {result['error']}")


def main():
    """Main function for the audio classification script."""
    parser = argparse.ArgumentParser(
        description="Classify audio files as safe or harmful using a trained model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --audio_file sample.mp3
  %(prog)s --audio_dir data/test
  %(prog)s --audio_file sample.mp3 --explain
  %(prog)s --audio_file sample.mp3 --model_path output/my_model/saved_model
        """
    )
    
    # Input arguments (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--audio_file', 
        type=str, 
        help='Path to a single audio file to classify'
    )
    input_group.add_argument(
        '--audio_dir', 
        type=str, 
        help='Path to directory containing audio files to classify'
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
        '--transcription_model',
        type=str,
        help='Whisper model for transcription (overrides config setting)'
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
        transcription_model = args.transcription_model or inference_config.get("transcription_model", "tiny")
        show_explanations = args.explain or inference_config.get("show_explanations", False)
        top_n_tokens = args.top_n_tokens or inference_config.get("top_n_tokens", 5)
        
        # Validate model path
        if not model_path:
            logger.error("No model path specified in config or command line")
            sys.exit(1)
        
        if not os.path.exists(model_path):
            logger.error(f"Model path does not exist: {model_path}")
            sys.exit(1)
        
        # Initialize model inference
        logger.info("Initializing model inference...")
        inference = ModelInference(
            model_path=model_path,
            transcription_model=transcription_model,
            show_explanations=show_explanations,
            top_n_tokens=top_n_tokens
        )
        
        # Process audio files
        if args.audio_file:
            # Single file processing
            logger.info(f"Processing single file: {args.audio_file}")
            result = inference.infer_single(args.audio_file)
            print_result(result, show_explanations)
            
        elif args.audio_dir:
            # Batch processing
            logger.info(f"Processing directory: {args.audio_dir}")
            results = inference.infer_batch(args.audio_dir)
            
            # Print individual results
            for result in results:
                print_result(result, show_explanations)
            
            # Print summary
            print_batch_summary(results)
        
        logger.info("Processing complete!")
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()