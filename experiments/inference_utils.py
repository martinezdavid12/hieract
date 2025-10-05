"""
Inference utilities for the 3D medical imaging model.
"""

import torch
import numpy as np
from typing import Union, Tuple
from models import Efficient3DModel
from config import *


def load_model(model_path: str, device: str = DEVICE) -> Tuple[Efficient3DModel, dict]:
    """Load a saved model."""
    checkpoint = torch.load(model_path, map_location=device)
    model = Efficient3DModel(in_channels=IN_CHANNELS, out_dim=OUT_DIM).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint


def predict_single_sample(model: Efficient3DModel, sample: Union[torch.Tensor, Tuple], 
                         device: str = DEVICE) -> np.ndarray:
    """Make prediction on a single sample."""
    model.eval()
    with torch.no_grad():
        if isinstance(sample, tuple):
            x, _ = sample
        else:
            x = sample
        
        x = x.unsqueeze(0).to(device)  # Add batch dimension
        pred = model(x)
        return pred.cpu().numpy()


def predict_batch(model: Efficient3DModel, batch: torch.Tensor, 
                 device: str = DEVICE) -> np.ndarray:
    """Make predictions on a batch of samples."""
    model.eval()
    with torch.no_grad():
        batch = batch.to(device)
        predictions = model(batch)
        return predictions.cpu().numpy()


def get_model_info(model: Efficient3DModel) -> dict:
    """Get model information and statistics."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
        'architecture': model.__class__.__name__
    }
