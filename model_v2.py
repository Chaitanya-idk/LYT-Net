import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

# --- Helper Blocks ---

class LayerNormalization(nn.Module):
    def __init__(self, dim):
        super(LayerNormalization, self).__init__()
        # Use LayerNorm for the channel dimension after permuting
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # Rearrange the tensor for LayerNorm (B, C, H, W) to (B, H, W, C)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        # Rearrange back to (B, C, H, W)
        return x.permute(0, 3, 1, 2)

class SEBlock(nn.Module):
    def __init__(self, input_channels, reduction_ratio=16):
        super(SEBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        reduced_channels = input_channels // reduction_ratio
        
        self.fc1 = nn.Linear(input_channels, reduced_channels)
        self.fc2 = nn.Linear(reduced_channels, input_channels)
        self._init_weights()

    def forward(self, x):
        batch_size, num_channels, _, _ = x.size()
        # Squeeze operation
        y = self.pool(x).reshape(batch_size, num_channels)
        # Excitation operation
        y = F.relu(self.fc1(y))
        # Changed tanh to sigmoid for proper channel gating
        y = torch.sigmoid(self.fc2(y)) 
        
        y = y.reshape(batch_size, num_channels, 1, 1)
        return x * y
    
    def _init_weights(self):
        # Adjusted initialization for sigmoid output in fc2
        init.kaiming_uniform_(self.fc1.weight, a=0, mode='fan_in', nonlinearity='relu')
        init.xavier_uniform_(self.fc2.weight) 
        init.constant_(self.fc1.bias, 0)
        init.constant_(self.fc2.bias, 0)

class MSEFBlock(nn.Module):
    def __init__(self, filters):
        super(MSEFBlock, self).__init__()
        self.layer_norm = LayerNormalization(filters)
        # Depthwise Conv (for efficiency)
        self.depthwise_conv = nn.Conv2d(filters, filters, kernel_size=3, padding=1, groups=filters)
        self.se_attn = SEBlock(filters)
        self._init_weights()

    def forward(self, x):
        # Feature processing path
        x_norm = self.layer_norm(x)
        x1 = self.depthwise_conv(x_norm)
        
        # Channel attention path
        x2 = self.se_attn(x_norm)
        
        # Fused output (Multiplicative Fusion) + Residual connection
        x_fused = x1 * x2
        x_out = x_fused + x
        return x_out
    
    def _init_weights(self):
        init.kaiming_uniform_(self.depthwise_conv.weight, a=0, mode='fan_in', nonlinearity='relu')
        init.constant_(self.depthwise_conv.bias, 0)

class MultiHeadSelfAttention(nn.Module):
    # This block performs self-attention on image feature maps
    def __init__(self, embed_size, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        assert embed_size % num_heads == 0
        self.head_dim = embed_size // num_heads
        
        # Linear layers for Q, K, V and final combination
        self.query_dense = nn.Linear(embed_size, embed_size)
        self.key_dense = nn.Linear(embed_size, embed_size)
        self.value_dense = nn.Linear(embed_size, embed_size)
        self.combine_heads = nn.Linear(embed_size, embed_size)
        self._init_weights()

    def split_heads(self, x, batch_size):
        # x shape: (B, H*W, E) -> (B, H*W, N_H, D_H) -> (B, N_H, H*W, D_H)
        x = x.reshape(batch_size, -1, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        # Flatten H, W into the sequence dimension for attention (B, H*W, E)
        x_flat = x.reshape(batch_size, height * width, -1)

        query = self.split_heads(self.query_dense(x_flat), batch_size)
        key = self.split_heads(self.key_dense(x_flat), batch_size)
        value = self.split_heads(self.value_dense(x_flat), batch_size)
        
        # Scaled Dot-Product Attention
        attention_weights = F.softmax(torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim ** 0.5), dim=-1)
        attention = torch.matmul(attention_weights, value)
        
        # Combine heads and project (B, N_H, H*W, D_H) -> (B, H*W, N_H, D_H) -> (B, H*W, E)
        attention = attention.permute(0, 2, 1, 3).contiguous().reshape(batch_size, -1, self.embed_size)
        
        output = self.combine_heads(attention)
        
        # Reshape back to image format (B, E, H, W)
        return output.reshape(batch_size, height, width, self.embed_size).permute(0, 3, 1, 2)

    def _init_weights(self):
        init.xavier_uniform_(self.query_dense.weight)
        init.xavier_uniform_(self.key_dense.weight)
        init.xavier_uniform_(self.value_dense.weight)
        init.xavier_uniform_(self.combine_heads.weight)
        init.constant_(self.query_dense.bias, 0)
        init.constant_(self.key_dense.bias, 0)
        init.constant_(self.value_dense.bias, 0)
        init.constant_(self.combine_heads.bias, 0)

# --- Main Denoiser & LYT ---

class ResidualBlock(nn.Module):
    def __init__(self, num_filters, kernel_size=3):
        super(ResidualBlock, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=kernel_size, padding=padding)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=kernel_size, padding=padding)
        self._init_weights()
        
    def forward(self, x):
        shortcut = x
        x = self.relu(self.conv1(x))
        x = self.conv2(x)
        return x + shortcut

    def _init_weights(self):
        for layer in [self.conv1, self.conv2]:
            init.kaiming_uniform_(layer.weight, a=0, mode='fan_in', nonlinearity='relu')
            if layer.bias is not None:
                init.constant_(layer.bias, 0)

class Denoiser(nn.Module):
    def __init__(self, num_filters, kernel_size=3, activation='relu'):
        super(Denoiser, self).__init__()
        self.conv_in = nn.Conv2d(1, num_filters, kernel_size=kernel_size, padding=1)
        self.relu = getattr(F, activation)
        
        # Encoder Blocks (Downsampling)
        self.down1 = self._make_down_block(num_filters, num_filters)
        self.down2 = self._make_down_block(num_filters, num_filters)
        self.down3 = self._make_down_block(num_filters, num_filters)
        
        # Bottleneck (Attention)
        self.bottleneck = MultiHeadSelfAttention(embed_size=num_filters, num_heads=4)
        
        # Decoder Blocks (Upsampling) - Now includes post-upsample conv for fusion
        self.up_conv3 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=1) # Conv for fusing upsampled and skip features
        self.res_block3 = ResidualBlock(num_filters)
        
        self.up_conv2 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=1)
        self.res_block2 = ResidualBlock(num_filters)
        
        self.up_conv1 = nn.Conv2d(num_filters * 2, num_filters, kernel_size=1)
        self.res_block1 = ResidualBlock(num_filters)
        
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.output_layer = nn.Conv2d(num_filters, 1, kernel_size=kernel_size, padding=1)
        self._init_weights()

    def _make_down_block(self, in_channels, out_channels, kernel_size=3):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=2, padding=1),
            nn.ReLU(inplace=True),
            ResidualBlock(out_channels)
        )

    def forward(self, x):
    # Store the original single-channel input for the final residual connection
      x_orig = x 

    # Initial Conv (1 channel -> num_filters channels)
      x_in = self.relu(self.conv_in(x)) # x_in is our first skip connection
    
    # --- Encoder ---
      x2 = self.down1(x_in)
      x3 = self.down2(x2)
      x4 = self.down3(x3) # Deepest layer
    
    # --- Bottleneck ---
      x = self.bottleneck(x4)
    
    # --- Decoder ---
    # Layer 4 -> 3
      x = self.up(x)
      x = torch.cat([x, x3], dim=1) # Concatenate with skip connection
      x = self.relu(self.up_conv3(x)) # Fuse features
      x = self.res_block3(x)
    
    # Layer 3 -> 2
      x = self.up(x)
      x = torch.cat([x, x2], dim=1)
      x = self.relu(self.up_conv2(x))
      x = self.res_block2(x)

    # Layer 2 -> 1
      x = self.up(x)
      x = torch.cat([x, x_in], dim=1)
      x = self.relu(self.up_conv1(x))
      x_features = self.res_block1(x) # x_features has num_filters channels

    # --- Output ---
    # 1. Map the multi-channel features back to 1 channel (the predicted residual)
      predicted_residual = self.output_layer(x_features)
    
    # 2. Add the predicted residual to the original input (x_orig)
    # This ensures the output is 1 channel, resolving the channel mismatch error.
      return torch.tanh(predicted_residual) + x_orig
    
    def _init_weights(self):
        for layer in [self.conv_in, self.output_layer]:
            init.kaiming_uniform_(layer.weight, a=0, mode='fan_in', nonlinearity='relu')
            if layer.bias is not None:
                init.constant_(layer.bias, 0)

class LYT(nn.Module):
    def __init__(self, filters=32):
        super(LYT, self).__init__()
        # Initial feature extraction for Y, Cb, Cr
        self.process_y = self._create_processing_layers(filters)
        self.process_cb = self._create_processing_layers(filters)
        self.process_cr = self._create_processing_layers(filters)

        # Chrominance Denoisers (using a smaller filter size if necessary, but kept consistent for now)
        self.denoiser_cb = Denoiser(filters)
        self.denoiser_cr = Denoiser(filters)
        
        # Luminance Attention Path
        self.lum_pool = nn.MaxPool2d(8)
        self.lum_mhsa = MultiHeadSelfAttention(embed_size=filters, num_heads=4)
        self.lum_up = nn.Upsample(scale_factor=8, mode='nearest')
        
        # Feature Fusion and Refinement
        # Maps 2*filters (Cb+Cr) to filters for refinement
        self.ref_conv = nn.Conv2d(filters * 2, filters, kernel_size=1, padding=0) 
        self.msef = MSEFBlock(filters)
        
        # Maps filters*2 (Refined CbCr + Refined Y) to filters
        self.recombine = nn.Conv2d(filters * 2, filters, kernel_size=3, padding=1) 
        self.final_adjustments = nn.Conv2d(filters, 3, kernel_size=3, padding=1)
        self._init_weights()

    def _create_processing_layers(self, filters):
        return nn.Sequential(
            nn.Conv2d(1, filters, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    # Standard YCbCr conversion (no change)
    def _rgb_to_ycbcr(self, image):
        r, g, b = image[:, 0, :, :], image[:, 1, :, :], image[:, 2, :, :]
    
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.14713 * r - 0.28886 * g + 0.436 * b + 0.5
        cr = 0.615 * r - 0.51499 * g - 0.10001 * b + 0.5
        
        ycbcr = torch.stack((y, cb, cr), dim=1)
        return ycbcr

    def _ycbcr_to_rgb(self, ycbcr):
        y, cb, cr = torch.split(ycbcr, 1, dim=1)
        
        r = y + 1.13983 * (cr - 0.5)
        g = y - 0.39465 * (cb - 0.5) - 0.58060 * (cr - 0.5)
        b = y + 2.03211 * (cb - 0.5)
        
        # Ensure values are clamped to [0, 1] after conversion
        rgb = torch.stack((r, g, b), dim=1)
        return torch.clamp(rgb, 0, 1)

    def forward(self, inputs):
        # 1. Color Space Conversion
        ycbcr = self._rgb_to_ycbcr(inputs)
        y, cb, cr = torch.split(ycbcr, 1, dim=1)
        
        # 2. Chrominance Denoising (Residual connection added in Denoiser)
        cb = self.denoiser_cb(cb) 
        cr = self.denoiser_cr(cr) 

        # 3. Initial Feature Extraction
        y_processed = self.process_y(y)
        cb_processed = self.process_cb(cb)
        cr_processed = self.process_cr(cr)

        # 4. Luminance (Y) Refinement (Global Attention)
        lum = y_processed
        lum_attn = self.lum_pool(lum)
        lum_attn = self.lum_mhsa(lum_attn)
        lum_attn = self.lum_up(lum_attn)
        lum = lum + lum_attn # Add MHSA features as residual

        # 5. Chrominance (CbCr) Refinement and Fusion
        ref = torch.cat([cb_processed, cr_processed], dim=1)
        ref = self.ref_conv(ref) # 2C -> C
        
        # Refine chrominance features guided by luminance
        ref = ref + lum # Changed from 0.2 * lum_conv(lum) to simple addition

        # Apply MSEF for final local refinement
        shortcut = ref
        ref = self.msef(ref)
        ref = ref + shortcut

        # 6. Final Recombination and Output
        recombined = self.recombine(torch.cat([ref, lum], dim=1))
        
        # Final adjustment layer
        output = self.final_adjustments(recombined)
        
        # The output layer predicts the final adjustment or residual, 
        # so using tanh to limit the range might be preferred if it's a residual.
        # If it's the final RGB image, sigmoid is typical.
        # Since the LYT output is currently used as the final image, 
        # and the color space is not explicitly transformed back, let's keep sigmoid.
        return torch.sigmoid(output)
    
    def _init_weights(self):
        for module in self.children():
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                init.kaiming_uniform_(module.weight, a=0, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    init.constant_(module.bias, 0)

if __name__ == '__main__':
    # Test the model with a dummy input
    model = LYT(filters=32)
    dummy_input = torch.randn(1, 3, 128, 128) # Batch size 1, 3 channels (RGB), 128x128
    output = model(dummy_input)
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}")
    
    # Check if the output values are in the expected range [0, 1]
    print(f"Output Min: {output.min().item():.4f}, Max: {output.max().item():.4f}")