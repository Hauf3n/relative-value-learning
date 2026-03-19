import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.layer_init import *

class PPOEncoder(nn.Module):

    """ Encoder with PPO architecture """

    def __init__(self, input_dim, args):
        super().__init__()

        self.encoder = nn.Sequential(

            layer_init(nn.Conv2d(input_dim, 32, 8, stride=4, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1, device=args.device)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512, device=args.device)),
            nn.ReLU(),

        )

    def forward(self, x):
        return self.encoder(x)

class PPOValueEncoder(nn.Module):

    """ Encoder with PPO architecture using custom output dimension """

    def __init__(self, input_dim, args):
        super().__init__()

        self.rv_encoder = nn.Sequential(

            layer_init(nn.Conv2d(input_dim, 32, 8, stride=4, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1, device=args.device)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Linear(512, args.value_encoding_dimension, device=args.device)),
            nn.ReLU(),

        )

    def forward(self, x):
        return self.rv_encoder(x)
    

