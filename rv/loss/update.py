import torch
import tensordict
from loss.policy_loss import policy_loss
from loss.relative_value_loss import *

class Updater:

    def __init__(self, agent, optimizer, optimizer_vf, args):

        self.agent = agent
        self.args = args
        self.optimizer = optimizer
        self.optimizer_vf = optimizer_vf
        self.optimize_policy = True
        self.norm_adv = True if args.normalize_advantages == "minibatch" else False
        self.clip_coef = args.clip_coef

    def update(self, obs, actions, logprobs, advantages, rewards, next_done, next_obs, current_done, rv_target, obs_target, old_deltas):

        self.optimizer.zero_grad()
        self.optimizer_vf.zero_grad()

        pg_loss, entropy_loss, newlogprob, approx_kl, clipfrac = policy_loss(self.agent, obs, actions, logprobs, 
                                                                            self.norm_adv, advantages, self.clip_coef)

        rv_loss, cycle_loss, clipfrac_value = relative_value_loss(self.agent, obs, obs_target, self.args, rv_target, old_deltas)

        if self.optimize_policy:
            pi_loss = pg_loss + self.args.entropy_coef * entropy_loss
        else:
            pi_loss = 0

        value_loss = self.args.value_loss_coef * rv_loss
        loss = pi_loss + value_loss
        loss.backward()

        gn = 0.0
        if self.args.clip_grad_norm:
            gn = torch.nn.utils.clip_grad_norm_(self.agent.parameters(), self.args.max_grad_norm)
        
        self.optimizer.step()
        self.optimizer_vf.step()

        return pg_loss.detach(), rv_loss.detach(), entropy_loss.detach(), newlogprob.detach(), gn, approx_kl, clipfrac, clipfrac_value