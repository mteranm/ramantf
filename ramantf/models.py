import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

import numpy as np

from einops import rearrange
from einops.layers.torch import Rearrange

DROPOUT_PROB = 0.2

# --------------------------------------------- #
#             Transformer Block                 #
# ----------------------------------------------#

def posemb_sincos_1d(patches, temperature = 10000, dtype = torch.float32):
    """
    Generate 1D sine-cosine positional embeddings.

    Args:
        patches: Input tensor of shape (batch_size, num_patches, dim).
        temperature: Temperature scaling factor for frequency scaling. Default is 10000.
        dtype: Output data type. Default is torch.float32.

    Returns:
        torch.Tensor: Positional embeddings of shape (num_patches, dim).
    """
    _, n, dim, device, dtype = *patches.shape, patches.device, patches.dtype

    n = torch.arange(n, device = device)
    assert (dim % 2) == 0, 'feature dimension must be multiple of 2 for sincos emb'
    omega = torch.arange(dim // 2, device = device) / (dim // 2 - 1)
    omega = 1. / (temperature ** omega)

    n = n.flatten()[:, None] * omega[None, :]
    pe = torch.cat((n.sin(), n.cos()), dim = 1)
    return pe.type(dtype)

class FeedForward(nn.Module):
    """
    Feedforward network with LayerNorm, GELU activation, and dropout.

    Args:
        dim (int): Input and output feature dimension.
        hidden_dim (int): Hidden layer dimension.
    """
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(p=DROPOUT_PROB)
        )
    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    """
    Multi-head self-attention module with LayerNorm and dropout.

    Args:
        dim: Input and output feature dimension.
        heads: Number of attention heads.
        dim_head: Dimension of each attention head.
    """
    def __init__(self, dim, heads = 8, dim_head = 64):
        super().__init__()
        inner_dim = dim_head *  heads
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Linear(inner_dim, dim, bias = False)
        self.dropout = nn.Dropout(p=DROPOUT_PROB)

    def forward(self, x):
        x = self.norm(x)

        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)
        attn = self.dropout(attn)
    
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    """
    Transformer encoder consisting of multiple attention + feedforward layers.

    Args:
        dim: Input and output feature dimension.
        depth: Number of transformer layers.
        heads: Number of attention heads.
        dim_head: Dimension of each attention head.
        mlp_dim: Hidden dimension of the feedforward network.
    """
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head),
                FeedForward(dim, mlp_dim)
            ]))
    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)
    
# ---------------------------------------------- #
#          1D CNN + TF Encoder Abundance         #
# -----------------------------------------------#

class RamanTF(nn.Module):
    """
    Transformer model with a 1D convolutional denoising front-end for Raman spectral data.

    Args:
        seq_len: Length of the input sequence.
        patch_size: Size of each patch.
        num_classes: Number of output targets.
        dim: Embedding dimension.
        depth: Number of Transformer layers.
        heads: Number of attention heads.
        mlp_dim: Feedforward layer dimension.
        channels: Input channels (typically 1).
        dim_head: Size per attention head.
        conv_filters: Number of filters in the denoising convolutional layer.
    """
    def __init__(self, *, seq_len, patch_size, num_classes, dim, depth, heads, mlp_dim, channels = 1, dim_head = 64, conv_filters=32):
        super().__init__()

        self.denoising_conv = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=5, padding=5 // 2)

        assert seq_len % patch_size == 0

        num_patches = seq_len // patch_size
        patch_dim = channels * patch_size

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (n p) -> b n (p c)', p = patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(p=DROPOUT_PROB)
        )

        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)

        self.to_latent = nn.Identity()
        self.linear_head = nn.Linear(dim, num_classes)

    def forward(self, series):
        *_, n, dtype = *series.shape, series.dtype

        denoised = self.denoising_conv(series)

        x = self.to_patch_embedding(denoised)
        pe = posemb_sincos_1d(x)
        x = rearrange(x, 'b ... d -> b (...) d') + pe
        x = self.transformer(x)
        x = x.mean(dim = 1)

        x = self.to_latent(x)
        return self.linear_head(x), denoised

# ------------------------------------------------- #
#                      1D CNN                       #
# ------------------------------------------------- #

class Raman1DCNN(nn.Module):
    """
    1D CNN model for Raman spectral regression/classification.

    This is the PyTorch adaptation of the RamanNet architecture from Boateng et al. (https://github.com/derrick756/RamanNet)

    Args:
        output_size: Number of output targets (e.g., components to quantify).
    """
    def __init__(self, output_size=4):
        super(Raman1DCNN, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=1, 
                      out_channels=8, kernel_size=5, padding='same'),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=2, stride=2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv1d(8, 16, kernel_size=5, padding='same'),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=2, stride=2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding='same'),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AvgPool1d(kernel_size=2, stride=2)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding='same'),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        
        self.conv5 = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, padding='same'),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(DROPOUT_PROB)
        self.fc = nn.Linear(64 * 36, output_size) 

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.fc(x)
        return x