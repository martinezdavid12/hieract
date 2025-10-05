"""
Data loading and preprocessing utilities for 3D medical imaging.
"""

import io
import glob
import numpy as np
import torch
import torch.nn.functional as F
import webdataset as wds
from torch.utils.data import default_collate
from typing import Tuple, List
from config import *


def npy_loader(b: bytes) -> torch.Tensor:
    """Load numpy array from bytes with error handling."""
    try:
        return torch.from_numpy(np.load(io.BytesIO(b), allow_pickle=False))
    except Exception as e:
        print(f"Error loading numpy data: {e}")
        return torch.zeros(1)  # Return dummy data


def preprocess_sample(sample: Tuple[bytes, bytes, bytes]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Preprocess a single sample efficiently."""
    a_bytes, b_bytes, y_bytes = sample
    
    # Load data
    a = npy_loader(a_bytes).float()
    b = npy_loader(b_bytes).float()
    y = npy_loader(y_bytes)
    
    # Ensure proper dimensions
    if a.ndim == 3:
        a = a.unsqueeze(0)  # Add channel dimension
    if b.ndim == 3:
        b = b.unsqueeze(0)
    
    # Stack channels: [2, D, H, W]
    x = torch.cat([a, b], dim=0)
    
    # Efficient resizing using interpolation instead of padding
    if x.shape[1:] != TARGET_SIZE:
        x = F.interpolate(x.unsqueeze(0), size=TARGET_SIZE, mode='trilinear', align_corners=False).squeeze(0)
    
    # Process label
    if y.numel() == 1:
        y = y.float().squeeze()
    else:
        y = y.float()
    
    return x, y


def get_data_paths() -> List[str]:
    """Get sorted list of tar file paths."""
    tar_paths = sorted(glob.glob(DATA_PATH))
    print(f"Found {len(tar_paths)} tar files")
    print(f"Each tar file contains multiple samples (not just one)")
    print(f"Using shard shuffle size: {SHARD_SHUFFLE_SIZE}")
    print(f"Using sample shuffle buffer: {SHUFFLE_BUFFER_SIZE}")
    return tar_paths


def create_dataloader(tar_paths: List[str]) -> wds.WebLoader:
    """Create WebDataset dataloader with proper configuration."""
    # Create dataset with proper preprocessing
    dataset = (
        wds.WebDataset(tar_paths, shardshuffle=SHARD_SHUFFLE_SIZE)
        .to_tuple("cube_a.npy", "cube_b.npy", "label.npy")
        .map(preprocess_sample)
        .shuffle(SHUFFLE_BUFFER_SIZE)  # Shuffle samples within each shard
    )
    
    # Create data loader with proper configuration
    loader = wds.WebLoader(
        dataset.batched(BATCH_SIZE, collation_fn=default_collate),
        num_workers=NUM_WORKERS,
        batch_size=None,
        pin_memory=True,
        persistent_workers=True,  # Keep workers alive between epochs
        prefetch_factor=2  # Prefetch batches
    )
    
    return loader
