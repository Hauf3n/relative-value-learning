import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from models.layer_init import *

class PolicyNetwork(nn.Module):

    """ PPO Policy Network """

    def __init__(self, input_dim, number_of_actions, args):
        super().__init__()

        self.policy = nn.Sequential(

            layer_init(nn.Conv2d(input_dim, 32, 8, stride=4, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1, device=args.device)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512, device=args.device)),
            nn.ReLU(),
            layer_init(nn.Linear(512, number_of_actions, device=args.device), std=0.01)

        )

    def forward(self, x):
        logits = self.policy(x)
        return logits