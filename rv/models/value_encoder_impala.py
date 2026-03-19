import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.layer_init import *
 
class ResidualBlock(nn.Module):

    ''' IMPALA Residual Block: https://arxiv.org/pdf/1802.01561'''

    def __init__(self, channels, args):
        super().__init__()
        self.conv1 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1, device=args.device))
        self.conv2 = layer_init(nn.Conv2d(channels, channels, kernel_size=3, padding=1, device=args.device))

    def forward(self, x):
        out = self.conv1(F.relu(x))
        out = self.conv2(F.relu(out))
        return out + x

class IMPALABlock(nn.Module):

    ''' IMPALA Block: https://arxiv.org/pdf/1802.01561 '''

    def __init__(self, in_channels, out_channels, args, block_size=1, pooling=True):
        super().__init__()
        self.pooling = pooling
        self.block_size = block_size

        if pooling:
            self.conv = layer_init(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, device=args.device))
            self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:
            self.conv = layer_init(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, device=args.device))

        self.res_blocks = nn.ModuleList([
            ResidualBlock(out_channels, args) for _ in range(block_size)])

    def forward(self, x):
        x = self.conv(x)
        if self.pooling:
            x = self.pool(x)
        for block in self.res_blocks:
            x = block(x)
        return x

class IMPALAValueEncoder(nn.Module):

    """ IMPALA Value Encoder SMALL """

    def __init__(self, input_shape, args):
        super().__init__()
        c, h, w = input_shape

        self.conv_seq = nn.Sequential(
            IMPALABlock(c,  16, args, block_size=1, pooling=True),
            IMPALABlock(16, 24, args, block_size=1, pooling=True),
            IMPALABlock(24, 32, args, block_size=1, pooling=True)
        )

        self.flatten = nn.Flatten()
        # Compute final feature size after convolutions
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape, device=args.device)
            dummy_out = self.conv_seq(dummy)
            linear_input_size = dummy_out.view(1, -1).shape[1]
            print(f"IMPALA linear layer size: {linear_input_size}")

        self.fc = nn.Sequential(
            layer_init(nn.Linear(linear_input_size, args.value_encoding_dimension, device=args.device)),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.conv_seq(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x
    
class IMPALAValueEncoderLarge(nn.Module):

    """ IMPALA Value Encoder LARGE """

    def __init__(self, input_shape, args):
        super().__init__()
        c, h, w = input_shape

        self.conv_seq = nn.Sequential(
            IMPALABlock(c, 16, args, block_size=2, pooling=True),
            IMPALABlock(32, 32, args, block_size=2, pooling=True),
            IMPALABlock(32, 32, args, block_size=2, pooling=True)
        )

        self.flatten = nn.Flatten()
        # Compute final feature size after convolutions
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape, device=args.device)
            dummy_out = self.conv_seq(dummy)
            linear_input_size = dummy_out.view(1, -1).shape[1]
            print(f"IMPALA linear layer size: {linear_input_size}")

        self.fc = nn.Sequential(
            layer_init(nn.Linear(linear_input_size, 256, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Linear(256, args.value_encoding_dimension, device=args.device)),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_seq(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x