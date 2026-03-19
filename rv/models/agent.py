import torch 
import torch.nn as nn
from models.policy import *
from models.value_head import ValueHeadLinear, ValueHeadMLPSymmetric
from models.value_encoder_impala import IMPALAValueEncoder, IMPALAValueEncoderLarge
from models.value_encoder_ppo import PPOValueEncoder, PPOEncoder

class Agent(nn.Module):

    def __init__(self, envs, args):
        super().__init__()
        self.args = args

        # SHARED NETWORK
        if args.shared_encoder:

            self.shared_encoder = PPOEncoder(
                input_dim=envs.single_observation_space.shape[0],
                args=args
            )

            self.policy = layer_init(nn.Linear(512, envs.single_action_space.n, device=args.device), std=0.01)
            self.rv_encoder = self.shared_encoder

        # SEPARATE NETWORKS
        else:
            # policy
            self.policy = PolicyNetwork(
                input_dim=envs.single_observation_space.shape[0],
                number_of_actions=envs.single_action_space.n,
                args=args
            )

            # RV Encoder

            if args.value_encoder == 'ppo_cnn':
                
                self.rv_encoder = PPOValueEncoder(
                    input_dim=envs.single_observation_space.shape[0],
                    args=args
                )
            elif args.value_encoder == 'impala_cnn':
                
                self.rv_encoder = IMPALAValueEncoder(
                    input_shape=envs.single_observation_space.shape,
                    args=args
                )
            elif args.value_encoder == 'impala_cnn_large':
                
                self.rv_encoder = IMPALAValueEncoderLarge(
                    input_shape=envs.single_observation_space.shape,
                    args=args
                )

        # RV Head
        if args.value_head == 'linear':
            self.rv_head = ValueHeadLinear(args=args)
        elif args.value_head == 'mlp_symmetric':
            self.rv_head = ValueHeadMLPSymmetric(args=args)
        else:
            raise ValueError(f"Unknown value head type: {args.value_head}")
        

    def get_action(self, obs, action=None):

        if self.args.shared_encoder:
            x = self.shared_encoder(obs / 255.0)
            logits = self.policy(x)
        else:
            logits = self.policy(obs / 255.0)

        probs = torch.distributions.categorical.Categorical(logits=logits)
        if action is None:
                action = probs.sample()

        return action, probs.log_prob(action), probs.entropy()

    def get_rv(self, x_i, x_j):

        x = torch.cat((x_i, x_j), dim=0) 
        x = x / 255.0

        # encode
        z = self.rv_encoder(x)
        z_i, z_j = z.chunk(2, dim=0)
        head_input = z_i - z_j

        delta = self.rv_head(head_input).squeeze(-1)

        return delta
    
    def encode(self, obs):

        """
        Encodes the observation using the RV encoder.
        """

        obs = obs / 255.0
        return self.rv_encoder(obs)
    
    def encoding_to_rv(self, encoded_obs_i, encoded_obs_j):

        """
        Computes the relative value from two encoded observations.
        """

        head_input = encoded_obs_i - encoded_obs_j

        delta = self.rv_head(head_input).squeeze(-1)
        return delta