"""
Configuration settings for the 3D medical imaging training pipeline.
"""

# Data Configuration
TARGET_SIZE = (128, 128, 128)  # Input volume size - adjust based on GPU memory
BATCH_SIZE = 32  # Batch size - adjust based on GPU memory
NUM_WORKERS = 4  # Data loading workers
SHUFFLE_BUFFER_SIZE = 1000  # Buffer size for shuffling samples
SHARD_SHUFFLE_SIZE = 1000   # Number of shards to shuffle at once

# Training Configuration
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-4
GRADIENT_CLIP_NORM = 1.0

# Model Configuration
IN_CHANNELS = 2
OUT_DIM = 1
DROPOUT_RATE = 0.1

# Paths
DATA_PATH = "/home/ubuntu/datasets/masked_mri_local/*.tar"
MODEL_SAVE_PATH = "best_model.pth"
FINAL_MODEL_PATH = "final_model.pth"

# Device
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
