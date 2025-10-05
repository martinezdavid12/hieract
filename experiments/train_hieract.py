"""
Main training script for 3D medical imaging model.
"""

import torch
import torch.nn as nn
from models_2 import HieraCT
from data_utils import get_data_paths, create_dataloader
from training_utils import train_epoch, train_epoch_hieract, save_checkpoint, create_optimizer_and_scheduler
from config import *
import time


def main():
    """Main training function."""
    print("="*60)
    print("3D Medical Imaging Model Training")
    print("="*60)
    
    # Get data paths and create dataloader
    tar_paths = get_data_paths()
    if not tar_paths:
        raise ValueError(f"No tar files found at {DATA_PATH}")
    
    loader = create_dataloader(tar_paths)
    
    # Initialize model
    model = HieraCT(in_channels=IN_CHANNELS, num_rois=95, d_model=256, n_heads=8, encoder_out_ch=128).to(DEVICE)
    
    # Loss function - adjust based on your task
    criterion = nn.CrossEntropyLoss()  # For classification
    # criterion = nn.MSELoss()  # For regression
    
    # Create optimizer and scheduler
    optimizer, scheduler = create_optimizer_and_scheduler(model)
    
    # Print model info
    print(f"Model initialized on {DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Number of epochs: {NUM_EPOCHS}")
    print("-"*60)
    
    # Training loop
    print("Starting training...")
    best_loss = float('inf')
    train_losses = []
    
    for epoch in range(NUM_EPOCHS):
        epoch_start_time = time.time()
        
        # Train
        train_loss = train_epoch_hieract(model, loader, criterion, optimizer, DEVICE, epoch)
        train_losses.append(train_loss)
        
        # Update learning rate
        scheduler.step(train_loss)
        
        epoch_time = time.time() - epoch_start_time
        
        # Logging
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} - "
              f"Train Loss: {train_loss:.6f} - "
              f"Time: {epoch_time:.2f}s - "
              f"LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save best model
        if train_loss < best_loss:
            best_loss = train_loss
            save_checkpoint(
                model, optimizer, epoch, train_loss, MODEL_SAVE_PATH,
                train_losses=train_losses
            )
            print(f"New best model saved with loss: {best_loss:.6f}")
        
        # Memory cleanup
        torch.cuda.empty_cache()
    
    # Save final model
    save_checkpoint(
        model, optimizer, NUM_EPOCHS, train_loss, FINAL_MODEL_PATH,
        train_losses=train_losses
    )
    
    print("="*60)
    print("Training completed!")
    print(f"Best training loss: {best_loss:.6f}")
    print(f"Final model saved as '{FINAL_MODEL_PATH}'")
    print(f"Best model saved as '{MODEL_SAVE_PATH}'")
    print("="*60)


if __name__ == "__main__":
    main()
