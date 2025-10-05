"""
Training utilities and functions for the 3D medical imaging model.
"""

import torch
import torch.nn as nn
from tqdm import tqdm
import time
from typing import Tuple, Dict, Any
from config import *


def train_epoch(model: nn.Module, loader, criterion: nn.Module, optimizer: torch.optim.Optimizer, 
                device: str, epoch: int) -> float:
    """Train for one epoch with proper monitoring."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # Progress bar for batches
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
    
    for batch_idx, (xb, yb) in enumerate(pbar):
        try:
            # Move to device
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            # Forward pass
            optimizer.zero_grad()
            preds = model(xb)
            
            # Handle different label shapes
            if preds.dim() > 1 and preds.size(1) == 1:
                preds = preds.squeeze(1)
            if yb.dim() > 1 and yb.size(1) == 1:
                yb = yb.squeeze(1)
            # CrossEntropyLoss expects Long (class indices)
            if isinstance(criterion, nn.CrossEntropyLoss):
                yb = yb.long()
            
            loss = criterion(preds, yb)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)
            
            optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'Avg Loss': f'{total_loss/num_batches:.6f}',
                'LR': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Memory cleanup
            if batch_idx % 100 == 0:
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    return total_loss / max(num_batches, 1)

def train_epoch_hieract(model: nn.Module, loader, criterion: nn.Module, optimizer: torch.optim.Optimizer, 
                device: str, epoch: int) -> float:
    """Train for one epoch with proper monitoring."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    # Progress bar for batches
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=False)
    
    for batch_idx, (xb, yb) in enumerate(pbar):
        try:
            # Move to device
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            
            # Forward pass
            optimizer.zero_grad()
            preds = model(xb)["logits"]
            
            # Handle different label shapes
            if preds.dim() > 1 and preds.size(1) == 1:
                preds = preds.squeeze(1)
            if yb.dim() > 1 and yb.size(1) == 1:
                yb = yb.squeeze(1)
            if isinstance(criterion, nn.CrossEntropyLoss):
                yb = yb.long()
            
            loss = criterion(preds, yb)
            
            # Log first few batches for debugging
            if batch_idx < 3:
                print(f"Batch {batch_idx} - Preds: {preds[:2]}, Targets: {yb[:2]}, Loss: {loss:.6f}")
            
            # Check for NaN loss
            if torch.isnan(loss):
                print(f"NaN loss detected in batch {batch_idx}")
                print(f"Preds stats: min={preds.min():.6f}, max={preds.max():.6f}, mean={preds.mean():.6f}")
                print(f"Preds has NaN: {torch.isnan(preds).any()}")
                print(f"Preds shape: {preds.shape}")
                print(f"Preds values: {preds}")
                print(f"Targets shape: {yb.shape}")
                print(f"Targets values: {yb}")
                print(f"Targets unique: {torch.unique(yb)}")
                print(f"Loss value: {loss}")
                continue
            
            # Backward pass
            loss.backward()
            
            # Check gradient norms
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** (1. / 2)
            if total_norm > 100:
                print(f"Large gradient norm: {total_norm:.2f} in batch {batch_idx}")
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRADIENT_CLIP_NORM)
            
            optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'Avg Loss': f'{total_loss/num_batches:.6f}',
                'LR': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            # Memory cleanup
            if batch_idx % 100 == 0:
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Error in batch {batch_idx}: {e}")
            continue
    
    return total_loss / max(num_batches, 1)


def validate_model(model: nn.Module, loader, criterion: nn.Module, device: str) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Validation", leave=False):
            try:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                
                preds = model(xb)
                
                # Handle different label shapes
                if preds.dim() > 1 and preds.size(1) == 1:
                    preds = preds.squeeze(1)
                if yb.dim() > 1 and yb.size(1) == 1:
                    yb = yb.squeeze(1)
                
                loss = criterion(preds, yb)
                total_loss += loss.item()
                num_batches += 1
                
            except Exception as e:
                print(f"Error in validation batch: {e}")
                continue
    
    return total_loss / max(num_batches, 1)


def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, 
                   epoch: int, loss: float, filepath: str, **kwargs) -> None:
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        **kwargs
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(filepath: str, model: nn.Module, optimizer: torch.optim.Optimizer = None, 
                   device: str = DEVICE) -> Dict[str, Any]:
    """Load model checkpoint."""
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def create_optimizer_and_scheduler(model: nn.Module) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    """Create optimizer and learning rate scheduler."""
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=LEARNING_RATE, 
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999)
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    return optimizer, scheduler
