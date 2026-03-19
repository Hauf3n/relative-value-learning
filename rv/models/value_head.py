import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.layer_init import *

class ValueHeadLinear(nn.Module):
    
    """ Relative Linear Value Head """

    def __init__(self, args):
        super().__init__()

        input_dim = args.value_encoding_dimension

        self.rv_head = nn.Sequential(
            layer_init_no_bias(nn.Linear(input_dim, 1, device=args.device, bias=False), std=1.0) ,
        )

    def forward(self, x):
        return self.rv_head(x)
    
class ValueHeadMLPSymmetric(nn.Module):
    
    """ Relative MLP Value Head, Anti-Symmetric by design """

    def __init__(self, args):
        super().__init__()

 
        input_dim = args.value_encoding_dimension

        self.rv_head = nn.Sequential(
            layer_init_no_bias(nn.Linear(input_dim, 96, device=args.device, bias=False), std=1.0, activation='tanh'),
            nn.Tanh(),
            layer_init_no_bias(nn.Linear(96, 64, device=args.device, bias=False), std=1.0, activation='tanh'),
            nn.Tanh(),
            layer_init_no_bias(nn.Linear(64, 64, device=args.device, bias=False), std=1.0, activation='tanh'),
            nn.Tanh(),
            layer_init_no_bias(nn.Linear(64, 1, device=args.device, bias=False), std=1.0, activation='tanh')
        )

    def forward(self, x):
        return self.rv_head(x)