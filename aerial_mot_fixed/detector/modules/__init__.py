"""
Attention Modules for YOLOv8-OBB
Provides CBAM, ECA, and SE attention implementations compatible with Ultralytics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ChannelAttention(nn.Module):
    """
    Channel Attention Module for CBAM.
    
    Channel attention focuses on what features are meaningful by computing
    attention weights across the channel dimension. It uses both max pooling
    and average pooling to aggregate spatial information, then passes these
    through a shared MLP to produce channel attention weights.
    
    The channel attention can be understood as learning which feature maps
    (channels) are most important for the current input, allowing the network
    to emphasize informative features and suppress less useful ones.
    
    Args:
        channels: Number of input channels
        reduction: Reduction ratio for the bottleneck in the MLP
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Shared MLP
        reduced_channels = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, reduced_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1, bias=False),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute attention from both pooling strategies
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        
        # Combine and apply sigmoid
        attention = torch.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module for CBAM.
    
    Spatial attention focuses on where the informative features are located
    by computing attention weights across the spatial dimensions. It concatenates
    channel-wise max and average pooled features, then applies a convolution
    to produce a 2D spatial attention map.
    
    This helps the network focus on spatially important regions, which is
    particularly useful for object detection where the location of objects
    within the feature map matters.
    
    Args:
        kernel_size: Size of the convolution kernel for spatial attention
    """
    
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute channel statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and compute spatial attention
        combined = torch.cat([avg_out, max_out], dim=1)
        attention = torch.sigmoid(self.conv(combined))
        
        return x * attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    
    CBAM sequentially applies channel attention and spatial attention to refine
    feature maps. This combination allows the network to focus on both what
    (channels) and where (spatial locations) are important, leading to improved
    feature representations for detection tasks.
    
    The module is particularly effective for aerial vehicle detection because
    it helps the network focus on vehicle-like features while suppressing
    background clutter from roads, buildings, and vegetation.
    
    Reference: "CBAM: Convolutional Block Attention Module" (Woo et al., ECCV 2018)
    
    Args:
        channels: Number of input/output channels
        reduction: Channel attention reduction ratio
        kernel_size: Spatial attention kernel size
    """
    
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Apply channel attention first, then spatial attention
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class ECA(nn.Module):
    """
    Efficient Channel Attention (ECA) Module.
    
    ECA is a lightweight channel attention mechanism that avoids dimensionality
    reduction (unlike SE) and captures cross-channel interactions using a 1D
    convolution. The kernel size is adaptively determined based on the number
    of channels, following the relationship k = |log2(C)/gamma + b/gamma|_odd.
    
    ECA provides a good balance between attention effectiveness and computational
    efficiency, making it suitable for real-time applications where every
    millisecond of inference time matters.
    
    Reference: "ECA-Net: Efficient Channel Attention" (Wang et al., CVPR 2020)
    
    Args:
        channels: Number of input channels
        kernel_size: Optional fixed kernel size (if None, computed adaptively)
        gamma: Parameter for adaptive kernel size computation
        beta: Parameter for adaptive kernel size computation
    """
    
    def __init__(
        self, 
        channels: int, 
        kernel_size: int = None, 
        gamma: int = 2, 
        beta: int = 1
    ):
        super().__init__()
        
        # Adaptively compute kernel size if not provided
        if kernel_size is None:
            t = int(abs(math.log2(channels) / gamma + beta / gamma))
            kernel_size = t if t % 2 else t + 1  # Ensure odd
            kernel_size = max(kernel_size, 3)  # Minimum kernel size of 3
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 1D convolution for local cross-channel interaction
        self.conv = nn.Conv1d(
            1, 1, 
            kernel_size=kernel_size, 
            padding=kernel_size // 2, 
            bias=False
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global average pooling: (B, C, H, W) -> (B, C, 1, 1)
        y = self.avg_pool(x)
        
        # Reshape for 1D conv: (B, C, 1, 1) -> (B, 1, C)
        y = y.squeeze(-1).transpose(-1, -2)
        
        # Apply 1D convolution for cross-channel interaction
        y = self.conv(y)
        
        # Reshape back and apply sigmoid: (B, 1, C) -> (B, C, 1, 1)
        y = y.transpose(-1, -2).unsqueeze(-1)
        attention = torch.sigmoid(y)
        
        return x * attention.expand_as(x)


class SE(nn.Module):
    """
    Squeeze-and-Excitation (SE) Module.
    
    SE attention performs channel-wise feature recalibration by first squeezing
    global spatial information into channel descriptors through global pooling,
    then using a bottleneck structure to model channel interdependencies. The
    resulting attention weights are used to rescale the input features.
    
    While SE is computationally slightly heavier than ECA due to the fully
    connected layers, it can model more complex channel relationships through
    its MLP structure.
    
    Reference: "Squeeze-and-Excitation Networks" (Hu et al., CVPR 2018)
    
    Args:
        channels: Number of input channels
        reduction: Reduction ratio for the bottleneck
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        
        reduced_channels = max(channels // reduction, 8)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_channels, channels, bias=False),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        
        # Squeeze: global average pooling
        y = self.avg_pool(x).view(b, c)
        
        # Excitation: FC -> ReLU -> FC -> Sigmoid
        y = self.fc(y).view(b, c, 1, 1)
        
        # Scale the input
        return x * y.expand_as(x)


# Register modules for Ultralytics compatibility
# These can be used directly in YAML model definitions
ATTENTION_MODULES = {
    "CBAM": CBAM,
    "ECA": ECA,
    "SE": SE,
}


def get_attention_module(name: str) -> type:
    """
    Get an attention module class by name.
    
    This factory function provides a consistent interface for accessing
    attention modules by their string names, which is useful when the
    module type is specified in configuration files.
    
    Args:
        name: Name of the attention module ("CBAM", "ECA", or "SE")
    
    Returns:
        The attention module class
    
    Raises:
        ValueError: If the attention module name is not recognized
    """
    name = name.upper()
    if name not in ATTENTION_MODULES:
        raise ValueError(f"Unknown attention module: {name}. "
                        f"Available: {list(ATTENTION_MODULES.keys())}")
    return ATTENTION_MODULES[name]
