import torch
from loss.loss_function import *

def relative_value_loss(agent, obs_i, obs_j, args, delta_target, old_deltas):
    N = obs_i.shape[0]
    cycle_loss = 0.0 # Placeholder for cycle consistency loss, if needed in the future
    
    delta_predict = agent.get_rv(obs_i, obs_j)
    
    # RV loss calculation    
    relative_value_loss = 0.0
    clip_fraction_value = 0.0
    
    if args.clip_value_loss:

        rv_loss_unclipped = rv_loss_func(delta_predict, delta_target, args)

        rv_clipped = old_deltas + torch.clamp(delta_predict - old_deltas, -args.clip_value, args.clip_value)
        rv_loss_clipped = rv_loss_func(rv_clipped, delta_target, args)

        rv_loss_max = torch.max(rv_loss_unclipped, rv_loss_clipped)
        relative_value_loss = rv_loss_max.mean()

        with torch.no_grad():
            clip_fraction_value = (delta_predict - old_deltas).abs() > args.clip_value
            clip_fraction_value = clip_fraction_value.float().mean()

    else:

        relative_value_loss = rv_loss_func(delta_predict, delta_target, args)
    
    return relative_value_loss, cycle_loss, clip_fraction_value