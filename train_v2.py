import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchmetrics.functional import structural_similarity_index_measure
from model_v2 import LYT
from losses_v2 import CombinedLoss
from dataloader import create_dataloaders
import os
import numpy as np
from tqdm import tqdm # Import tqdm for the progress bar

# --- Metric Calculation ---

def calculate_psnr(img1, img2, max_pixel_value=1.0, gt_mean=True):
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio) between two images.
    Includes optional mean normalization (gt_mean=True).
    """
    if gt_mean:
        img1_gray = img1.mean(axis=1)
        img2_gray = img2.mean(axis=1)
        
        mean_restored = img1_gray.mean()
        mean_target = img2_gray.mean()
        img1 = torch.clamp(img1 * (mean_target / mean_restored), 0, 1)
    
    mse = F.mse_loss(img1, img2, reduction='mean')
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(max_pixel_value / torch.sqrt(mse))
    return psnr.item()

def calculate_ssim(img1, img2, max_pixel_value=1.0, gt_mean=True):
    """
    Calculate SSIM (Structural Similarity Index) between two images.
    Includes optional mean normalization (gt_mean=True).
    """
    if gt_mean:
        img1_gray = img1.mean(axis=1, keepdim=True)
        img2_gray = img2.mean(axis=1, keepdim=True)
        
        mean_restored = img1_gray.mean()
        mean_target = img2_gray.mean()
        img1 = torch.clamp(img1 * (mean_target / mean_restored), 0, 1)

    # NOTE: Added reduction='elementwise_mean' for explicit SSIM calculation
    ssim_val = structural_similarity_index_measure(
        img1, img2, 
        data_range=max_pixel_value, 
        reduction='elementwise_mean'
    )
    return ssim_val.item()

def validate(model, dataloader, device):
    model.eval()
    total_psnr = 0
    total_ssim = 0
    with torch.no_grad():
        for low, high in dataloader:
            # Ensure inputs are float for the model
            low, high = low.to(device).float(), high.to(device).float()
            output = model(low)

            # Calculate PSNR
            psnr = calculate_psnr(output, high, gt_mean=True)
            total_psnr += psnr

            # Calculate SSIM
            ssim = calculate_ssim(output, high, gt_mean=True)
            total_ssim += ssim


    avg_psnr = total_psnr / len(dataloader)
    avg_ssim = total_ssim / len(dataloader)
    return avg_psnr, avg_ssim

# --- Main Training Function ---

def main():
    # Directories (Kept the same as requested)
    train_low = 'data/LOLv1/Train/input'
    train_high = 'data/LOLv1/Train/target'
    test_low = 'data/LOLv1/Test/input'
    test_high = 'data/LOLv1/Test/target'
    
    # Hyperparameters (Updated epochs and batch size)
    learning_rate = 2e-4 
    num_epochs = 400 # Reduced epochs
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}, LR: {learning_rate}, Epochs: {num_epochs}')

    # Data loaders (Increased batch size to 4 for stability/speed)
    train_loader, test_loader = create_dataloaders(train_low, train_high, test_low, test_high, crop_size=256, batch_size=4)
    print(f'Train loader: {len(train_loader)} batches; Test loader: {len(test_loader)} batches')

    # Model, loss, optimizer, and scheduler
    model = LYT().to(device)
    criterion = CombinedLoss(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Scheduler: T_max = total number of iterations
    total_steps = num_epochs * len(train_loader)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-7)
    scaler = torch.cuda.amp.GradScaler()

    best_psnr = 0
    print('Training started.')
    
    # Epoch Loop
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        
        # Integrate tqdm progress bar for the inner loop
        loop = tqdm(
            train_loader, 
            desc=f'Epoch {epoch + 1}/{num_epochs}', 
            unit='batch'
        )

        for batch_idx, batch in enumerate(loop):
            inputs, targets = batch
            # Ensure inputs are float
            inputs, targets = inputs.to(device).float(), targets.to(device).float()

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            # Step the scheduler *per iteration*
            scheduler.step()

            train_loss += loss.item()
            
            # Update the progress bar description with real-time metrics
            current_lr = optimizer.param_groups[0]["lr"]
            loop.set_postfix(
                Loss=loss.item(), 
                Avg_Loss=train_loss / (batch_idx + 1), 
                LR=f'{current_lr:.2e}'
            )

        # Validation after each epoch
        avg_psnr, avg_ssim = validate(model, test_loader, device)
        
        # Print validation results after the progress bar finishes
        print(f'Validation PSNR: {avg_psnr:.6f}, SSIM: {avg_ssim:.6f}')

        # Checkpoint logic
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            # Use a unique name for the updated model
            torch.save(model.state_dict(), 'best_model_400_epochs.pth') 
            print(f'>>> Saving best model with PSNR: {best_psnr:.6f} <<<')

if __name__ == '__main__':
    main()