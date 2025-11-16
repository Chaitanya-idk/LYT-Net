import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# --- Perceptual Loss (VGG Feature Extraction) ---

class VGGPerceptualLoss(nn.Module):
    """
    Perceptual Loss using features from a pre-trained VGG-16 network.
    Targets high-level feature similarity by comparing feature maps 
    at specified layers (e.g., relu1_2, relu2_2, relu3_3, relu4_3).
    """
    # The default feature_layers correspond to the VGG convolution blocks (1_2, 2_2, 3_3, 4_3)
    def __init__(self, feature_layers=[3, 8, 15, 22], requires_grad=False):
        super(VGGPerceptualLoss, self).__init__()
        
        # Load pre-trained VGG16, set to evaluation mode
        # NOTE: Make sure you have models imported (e.g., from torchvision import models)
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        
        # This will hold the VGG layers, broken down into sequential blocks
        self.vgg_blocks = nn.ModuleList()
        
        # We target the index of the ReLU layer *after* the convolution
        target_indices = set(feature_layers) 
        current_conv_index = 1 # Tracks the index of the current Conv2d layer
        
        vgg_block_layers = []
        for i, layer in enumerate(vgg):
            vgg_block_layers.append(layer)
            
            if isinstance(layer, nn.Conv2d):
                # The index check is done after the convolution layer
                current_conv_index += 1
            
            # Feature extraction typically happens after a specific activation layer (ReLU)
            if isinstance(layer, nn.ReLU):
                # We check the *preceding* convolution index
                if (current_conv_index - 1) in target_indices:
                    # Append the block built so far to the ModuleList
                    self.vgg_blocks.append(nn.Sequential(*vgg_block_layers))
                    vgg_block_layers = [] # Reset the block for the next feature
                    
            if current_conv_index > max(target_indices):
                break
                
        # Freeze VGG parameters
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

        # VGG expects normalized images (mean and std based on ImageNet)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, input, target):
        input = self.normalize(input)
        target = self.normalize(target)
        
        loss = 0.0
        x = input
        y = target
        
        # Iterate over the sequential feature blocks (self.vgg_blocks)
        for block in self.vgg_blocks:
            # Pass input/target through the entire VGG block
            x = block(x) 
            y = block(y)
            
            # Calculate loss on the feature map output by the block (e.g., reluX_X)
            loss += F.mse_loss(x, y) 
                
        return loss
# --- Combined Loss Function ---

class CombinedLoss(nn.Module):
    def __init__(self, device):
        super(CombinedLoss, self).__init__()
        self.l1_loss = nn.L1Loss().to(device)
        self.perceptual_loss = VGGPerceptualLoss().to(device)
        
        # Hyperparameters for loss weighting (can be tuned)
        self.lambda_l1 = 1.0
        self.lambda_perceptual = 0.005 # Small weight for VGG loss

    def forward(self, output, target):
        # 1. Content Loss (L1) - Better for detail/sharpness than L2
        l1_loss = self.l1_loss(output, target) * self.lambda_l1
        
        # 2. Perceptual Loss (VGG) - Better for visual quality/texture
        perceptual_loss = self.perceptual_loss(output, target) * self.lambda_perceptual
        
        # Total Loss
        total_loss = l1_loss + perceptual_loss
        
        return total_loss