"""
Inference script for the 3D medical imaging model.
"""

import torch
import numpy as np
from models import Efficient3DModel
from inference_utils import load_model, predict_single_sample, get_model_info
from data_utils import preprocess_sample
from config import *


def main():
    """Main inference function."""
    print("="*60)
    print("3D Medical Imaging Model Inference")
    print("="*60)
    
    # Load the best model
    try:
        model, checkpoint = load_model(MODEL_SAVE_PATH)
        print(f"Model loaded successfully!")
        print(f"Trained for {checkpoint['epoch']} epochs")
        print(f"Best loss: {checkpoint['loss']:.6f}")
        
        # Print model info
        model_info = get_model_info(model)
        print(f"Model parameters: {model_info['total_parameters']:,}")
        print(f"Model size: {model_info['model_size_mb']:.2f} MB")
        
    except FileNotFoundError:
        print(f"Model file '{MODEL_SAVE_PATH}' not found!")
        print("Please train the model first using train.py")
        return
    
    # Example usage
    print("\n" + "-"*60)
    print("Example usage:")
    print("-"*60)
    
    print("""
# Load model
model, checkpoint = load_model('best_model.pth')

# Make prediction on a single sample
prediction = predict_single_sample(model, sample)

# Get model information
model_info = get_model_info(model)
print(f"Model has {model_info['total_parameters']:,} parameters")
    """)


if __name__ == "__main__":
    main()
