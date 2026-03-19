import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer

def layer_init_no_bias(layer, std=np.sqrt(2), activation=None):

    if activation is None:
        torch.nn.init.orthogonal_(layer.weight, std)
        return layer
    
    elif activation == 'tanh':
        nn.init.xavier_uniform_(layer.weight, gain=std)
        return layer
    
    else:
        raise ValueError(f"Unsupported activation function: {activation} for layer initialization.")