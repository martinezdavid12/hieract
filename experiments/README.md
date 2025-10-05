# 3D Medical Imaging Model Training

This repository contains a modular, optimized 3D CNN model for medical imaging tasks using PyTorch and WebDataset.

## 🏗️ Project Structure

```
experiments/
├── config.py           # Configuration settings
├── models.py           # Model architectures
├── data_utils.py       # Data loading and preprocessing
├── training_utils.py   # Training functions and utilities
├── inference_utils.py  # Inference and model loading utilities
├── train.py           # Main training script
├── inference.py       # Inference script
├── draft_model_1.py   # Legacy script (backward compatibility)
├── requirements.txt   # Package dependencies
└── README.md         # This file
```

## ✨ Features

- **Modular Architecture**: Clean separation of concerns with reusable components
- **Efficient 3D CNN**: Optimized for medical imaging with proper weight initialization
- **Fast Data Loading**: Uses WebDataset with multiple workers and prefetching
- **Memory Optimization**: Efficient tensor operations and memory management
- **Robust Training Loop**: Includes gradient clipping, learning rate scheduling, and error handling
- **Model Checkpointing**: Saves best and final models automatically
- **Comprehensive Monitoring**: Real-time loss tracking and progress bars
- **Easy Inference**: Simple model loading and prediction utilities

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. For CUDA support (recommended):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Configuration

Key parameters in `draft_model_1.py`:

```python
TARGET_SIZE = (128, 128, 128)  # Input volume size - adjust based on GPU memory
BATCH_SIZE = 8                 # Batch size - adjust based on GPU memory
NUM_WORKERS = 4                # Data loading workers
LEARNING_RATE = 1e-3           # Learning rate
NUM_EPOCHS = 10                # Number of training epochs
SHUFFLE_BUFFER_SIZE = 1000     # Buffer size for shuffling samples
SHARD_SHUFFLE_SIZE = 1000      # Number of shards to shuffle at once
```

## Usage

### Training

**Recommended (new modular approach):**
```bash
python train.py
```

**Legacy (backward compatibility):**
```bash
python draft_model_1.py
```

The training script will:
- Load data from the configured path
- Train the model for the specified number of epochs
- Save the best model as `best_model.pth`
- Save the final model as `final_model.pth`

### Inference

```bash
python inference.py
```

### Loading a Trained Model (Programmatic)

```python
from inference_utils import load_model, predict_single_sample, get_model_info

# Load the best model
model, checkpoint = load_model('best_model.pth')
print(f"Model trained for {checkpoint['epoch']} epochs")
print(f"Best loss: {checkpoint['loss']:.6f}")

# Get model information
model_info = get_model_info(model)
print(f"Model has {model_info['total_parameters']:,} parameters")

# Make predictions
prediction = predict_single_sample(model, sample)
```

### Custom Training

```python
from models import Efficient3DModel
from data_utils import get_data_paths, create_dataloader
from training_utils import train_epoch, create_optimizer_and_scheduler
from config import *

# Get data and create model
tar_paths = get_data_paths()
loader = create_dataloader(tar_paths)
model = Efficient3DModel(in_channels=2, out_dim=10)  # 10 classes
optimizer, scheduler = create_optimizer_and_scheduler(model)

# Custom training loop
for epoch in range(5):
    loss = train_epoch(model, loader, criterion, optimizer, DEVICE, epoch)
    print(f"Epoch {epoch}: Loss = {loss:.4f}")
```

## Data Format

The model expects WebDataset tar files where **each tar file contains multiple samples**. Each sample in the tar file should have:
- `cube_a.npy`: First 3D volume (numpy array)
- `cube_b.npy`: Second 3D volume (numpy array)  
- `label.npy`: Target label (numpy array)

**Important**: Each `.tar` file is a shard containing many samples, not just one sample. The WebDataset loader will automatically iterate through all samples in each tar file.

## 📁 Module Descriptions

### `config.py`
Centralized configuration for all hyperparameters, paths, and settings. Easy to modify for different experiments.

### `models.py`
Contains the `Efficient3DModel` architecture:
- 4 convolutional blocks with BatchNorm and ReLU
- 3D dropout for regularization
- Global average pooling
- Two-layer classifier head
- Xavier weight initialization

### `data_utils.py`
Data loading and preprocessing utilities:
- WebDataset integration with proper shuffling
- Efficient tensor preprocessing
- Error handling for corrupted data
- Configurable batch sizes and workers

### `training_utils.py`
Training functions and utilities:
- Robust training loop with monitoring
- Gradient clipping and learning rate scheduling
- Model checkpointing
- Validation functions

### `inference_utils.py`
Inference and model management:
- Model loading and saving
- Single sample and batch prediction
- Model information and statistics

### `train.py`
Main training script with clean, modular design.

### `inference.py`
Simple inference script for model evaluation.

## Performance Optimizations

1. **Data Loading**:
   - Multiple workers with persistent workers
   - Prefetching batches
   - Efficient tensor operations

2. **Memory Management**:
   - Non-blocking GPU transfers
   - Regular memory cleanup
   - Gradient clipping

3. **Training**:
   - AdamW optimizer with weight decay
   - Learning rate scheduling
   - Proper error handling

## Monitoring

The training script provides:
- Real-time loss tracking
- Progress bars for epochs and batches
- Learning rate monitoring
- Automatic model checkpointing

## Troubleshooting

### Out of Memory Errors
- Reduce `BATCH_SIZE`
- Reduce `TARGET_SIZE`
- Reduce `NUM_WORKERS`

### Slow Training
- Increase `NUM_WORKERS` (up to number of CPU cores)
- Ensure data is on fast storage (SSD)
- Use CUDA if available

### Data Loading Issues
- Check tar file paths
- Verify numpy array shapes
- Check for corrupted files

## Customization

### For Classification Tasks
Change the loss function in the model initialization:
```python
criterion = nn.CrossEntropyLoss()  # For classification
```

### For Different Input Sizes
Adjust the model architecture and preprocessing:
```python
TARGET_SIZE = (64, 64, 64)  # Smaller for faster training
# or
TARGET_SIZE = (256, 256, 256)  # Larger for better accuracy
```

### For Different Number of Classes
```python
model = Efficient3DModel(in_channels=2, out_dim=num_classes)
```

## License

This code is provided as-is for educational and research purposes.
