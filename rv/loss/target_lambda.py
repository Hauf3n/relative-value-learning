import torch
import numpy as np

def shifted_reward_rows(rewards: torch.Tensor, n: int) -> torch.Tensor:

    """
    Create an (n x T) tensor where row i is the input rewards shifted left by i, and trailing positions are zero-filled.
    """

    T = rewards.size(0)
    device, dtype = rewards.device, rewards.dtype

    # row indices [0,1,...,n-1]^T, shape (n,1)
    i = torch.arange(n, device=device).unsqueeze(1)
    # col indices [0,1,...,T-1], shape (1,T)
    j = torch.arange(T, device=device).unsqueeze(0)

    # broadcast to get all shifted positions
    idx = i + j                              # (n, T)
    # clamp so we never index out of bounds
    idx_clamped = idx.clamp(max=T-1)         # (n, T)

    # gather values and zero-out invalid (i+j >= T) spots
    gathered = rewards[idx_clamped]          # (n, T)
    mask = (idx < T).to(dtype)               # (n, T)
    return gathered * mask

def steps_to_next_done(dones: torch.Tensor) -> torch.Tensor:

    """
    Computation of distance-to-next-done.
    """

    # ensure boolean mask
    mask = dones.bool()
    n = mask.size(0)

    # reverse time
    rev = mask.flip(0)

    # index tensor in reversed time
    idx_rev = torch.arange(n, device=dones.device)

    # mark where a done occurs (its own index), else -1
    last_done = torch.where(rev, idx_rev, torch.full_like(idx_rev, -1))

    # for each rev‐pos, get the most recent done‐idx seen so far
    last_seen, _ = last_done.cummax(dim=0)

    # distance in reversed coords: 
    # if seen, idx_rev − last_seen; else idx_rev (distance to end)
    # dist_rev = torch.where(last_seen >= 0, idx_rev - last_seen, idx_rev)
    dist_rev = torch.where(last_seen >= 0,
                           idx_rev - last_seen,   # inclusive distance to next done
                           idx_rev + 1)           # inclusive distance to sequence end
    
    # flip back to original order
    return dist_rev.flip(0).to(torch.long)

def prepare_data(data, args):

    """
    Prepare data for  relative value loss targets. Add discounted sums of rewards as targets and the number of potential (1,...,n)-step targets.
    """
    
    T, actors = data["rewards"].shape[:2]

    discounted_reward_sum_matrix = torch.zeros((T, actors, T), device=data["rewards"].device, dtype=data["rewards"].dtype)
    max_n_step = torch.zeros((T, actors), device=data["rewards"].device, dtype=torch.long)

    for i in range(actors):
        rewards = data["rewards"][:, i]
        dones = data["done"][:, i]
        discounted_reward_sum_matrix[:, i, :], max_n_step[:, i] = compute_discounted_reward_sums(rewards, dones, args.gamma)

    # add discounted reward sums to data
    data["discounted_reward_sums"] = discounted_reward_sum_matrix
    data["max_n_step"] = max_n_step


def rv_lambda_target(flat_data, idx_i, idx_j, agent, gamma, n_cutoff, lam):
    
    max_n_step_i, max_n_step_j = flat_data["max_n_step"][idx_i], flat_data["max_n_step"][idx_j]
    max_n_step = torch.minimum(torch.minimum(max_n_step_i, max_n_step_j), torch.tensor(n_cutoff)) - 1 # important minus 1!


    # create every possible pair for the lambda targets
    lengths = max_n_step + 1                # +1 to include the highest n-step target
    L = lengths.max().item()                # max n-step over all timesteps

    # [0,1,2,...,L-1]
    grid = torch.arange(L).unsqueeze(0).to(device=flat_data["obs"].device)     # shape (1,L)
    # compare to each length: True where grid < length_i
    mask = grid < lengths.unsqueeze(1).to(device=flat_data["obs"].device)     # shape (B,L)
    # expand grid to shape (B,L) then mask and flatten
    expanded = grid.expand_as(mask)
    all_n_steps = expanded[mask]

    # repeat the indices to match the number of all_n_steps "encoded_obs"
    all_idx_i_tmp = idx_i.unsqueeze(1).repeat(1, L)[mask] # repeat idx i
    all_idx_j_tmp = idx_j.unsqueeze(1).repeat(1, L)[mask] # repeat idx j

    # add to get correct offsets for each n-step target
    all_idx_i = all_idx_i_tmp + all_n_steps
    all_idx_j = all_idx_j_tmp + all_n_steps

    obs_i       = flat_data["encoded_obs"][all_idx_i] # observation to take when next_obs_i is done
    obs_j       = flat_data["encoded_obs"][all_idx_j] # observation to take when next_obs_j is done
    next_obs_i  = flat_data["encoded_next_obs"][all_idx_i] # in general we want to use this as bootstrapping
    next_obs_j  = flat_data["encoded_next_obs"][all_idx_j] # in general we want to use this as bootstrapping
    rewards_i   = flat_data["rewards"][all_idx_i] # case distinction for rewards when next_obs_i is done
    rewards_j   = flat_data["rewards"][all_idx_j] # case distinction for rewards when next_obs_j is done
    next_done_i = flat_data["next_done"][all_idx_i] # check if next_obs_i is terminal
    next_done_j = flat_data["next_done"][all_idx_j] # check if next_obs_j is terminal

    # get the correct discounted sum of rewards
    max_n_step_sum_i = flat_data["discounted_reward_sums"][all_idx_i_tmp, all_n_steps] 
    max_n_step_sum_j = flat_data["discounted_reward_sums"][all_idx_j_tmp, all_n_steps]

    with torch.no_grad():

        # build one big (4 x B) batch of state pairs
        pair_first  = torch.cat([next_obs_i, next_obs_i,  obs_i,      obs_i], dim=0)
        pair_second = torch.cat([next_obs_j, obs_j,       next_obs_j, obs_j], dim=0)
        
        delta_raw   = agent.encoding_to_rv(pair_first, pair_second) # (4B, ...)
        delta_raw   = delta_raw.view(4, obs_i.size(0), *delta_raw.shape[1:])

        # unpack in the order we stacked
        delta_next, delta_raw_j, delta_raw_i, delta_raw_ij = delta_raw  

        # adjust with rewards
        delta_next_j  = delta_raw_j  + rewards_j
        delta_next_i  = delta_raw_i  - rewards_i
        delta_next_ij = delta_raw_ij + rewards_j - rewards_i

        # discounted reward sum over traj
        delta_r = max_n_step_sum_i - max_n_step_sum_j 
        delta_target     = delta_r + (gamma ** (all_n_steps + 1)) * delta_next
        delta_target_i   = delta_r + (gamma ** (all_n_steps + 1)) * delta_next_i
        delta_target_j   = delta_r + (gamma ** (all_n_steps + 1)) * delta_next_j
        #delta_target_ij  = delta_r + (gamma ** max_n_step_ij) * delta_next_ij # noisy
        delta_target_ij  = torch.zeros_like(delta_target) # no bootstrapping

        # masks
        mask_i  = next_done_i.to(torch.bool)     # s_i+1 terminal?
        mask_j  = next_done_j.to(torch.bool)     # s_j+1 terminal?
        mask_ij = mask_i & mask_j                # both terminal

        # priority: ij > i > j > none
        delta_target = torch.where(
            mask_ij, delta_target_ij,
            torch.where(
                mask_i,  delta_target_i,
                torch.where(mask_j, delta_target_j, delta_target)
            )
        )  

        # split the delta target to fit the lambda target format 
        all_lengths = lengths.unsqueeze(1).expand_as(mask)[mask]

        lam_pows = lam ** all_n_steps
        weights = (1.0 - lam) * lam_pows

        # last-step correction to ensure per-sequence weights sum to 1
        last_step_mask = (all_n_steps == (all_lengths - 1))
        weights[last_step_mask] = lam_pows[last_step_mask]

        # aggregate per-n targets into lam-targets                             
        lambda_targets = torch.zeros(
            idx_i.size(0), dtype=delta_target.dtype, device=flat_data["obs"].device
        )

        lambda_targets.index_add_(0, all_idx_i_tmp, weights * delta_target)

        # for relative value clipping
        old_delta = agent.encoding_to_rv(flat_data["encoded_obs"][idx_i],flat_data["encoded_obs"][idx_j])

    # target, target_observation, old_delta
    return lambda_targets, flat_data["obs"][idx_j], old_delta


def compute_discounted_reward_sums(rewards, dones, gamma):

    """
    Compute the discounted sum of rewards for one sequence of rewards and done flags.
    Every timestep gets the (n, n-1, ..., 2, 1)-step sum target w/o bootstrapping yet.
    """

    # number of timesteps
    T = rewards.shape[0]

    # compute upper triangular matrix of shape (T, T) that contains the discount factors with powers of gamma 
    # (e.g. gamma = 0.5, T=3)
    # [1.00 1.00 1.00 ]
    # [0.00 0.50 0.50 ]
    # [0.00 0.00 0.25 ]
    # upper triangular mask
    mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=rewards.device)) 

    # column vector [0, 1, 2, ..., T-1]
    row_values = torch.arange(T, device=rewards.device).unsqueeze(1)

    # matrix [0, 0, ..., 0] 
    #        [1, 1, ..., 1] 
    #        [..., ..., ...]
    #        [T-1, T-1, ..., T-1] 
    matrix = row_values.repeat(1, T)  
    matrix = matrix * mask

    # compute the discount factors
    discount_factors_matrix = (gamma ** matrix) * mask

    # organize all possible rewards for each timestep to be considered for (1,...,n)-step targets
    #
    # matrix [r_0, r_1, r_2, ..., r_{T-2}, r_{T-1}] <- timestep 0
    #        [r_1, r_2, r_3, ..., r_{T-1},       0] <- timestep 1
    #        [r_2, r_3, r_4, ...,       0,       0] <- timestep 2
    # create all rows of the rewards matrix
    rewards_for_each_timestep = shifted_reward_rows(rewards, T)

    # compute all (1,...,n)-step targets for each timestep
    #
    # matrix [1-step, 2-step, 3-step, ..., {T-1}-step, {T}-step] <- timestep 0
    #        [1-step, 2-step, 3-step, ..., {T-1}-step,       NA] <- timestep 1
    #        [1-step, 2-step, 3-step, ...,         NA,       NA] <- timestep 2
    all_step_targets = rewards_for_each_timestep @ discount_factors_matrix

    # for each timestep, compute number of steps to done (or end of sequence) 
    number_of_steps_to_done = steps_to_next_done(dones)

    # zero out all targets that go beyond the next done
    col_idx = torch.arange(T, device=all_step_targets.device).unsqueeze(0)
    mask = col_idx < number_of_steps_to_done.unsqueeze(1)
    valid_step_targets = all_step_targets * mask.to(all_step_targets.dtype)

    return valid_step_targets, number_of_steps_to_done
