import torch
import tensordict

def rollout(envs, policy, current_obs, current_done, T, device, avg_returns=[]):

    """
    Performs a vectorized rollout.
    """

    transitions = []

    for _ in range(T):
        
        # select actions
        action, logprob, _ = policy(current_obs)

        # step 
        next_obs_np, reward, done, info = envs.step(action.cpu().numpy())
        
        next_obs = torch.as_tensor(next_obs_np, dtype=torch.uint8)
        reward = torch.as_tensor(reward, dtype=torch.float32)
        dones = torch.as_tensor(done, dtype=torch.uint8)

        # check for finished episodes
        idx = dones
        if idx.any():
            idx = idx & torch.as_tensor(info["lives"] == 0, device=dones.device, dtype=torch.bool)
            idx = idx.to(torch.bool)
            if idx.any():
                r = torch.as_tensor(info["r"])
                avg_returns.extend(r[idx])
                #print(r[idx])
        

        # store transition
        transitions.append(
            tensordict.TensorDict._new_unsafe(
                {
                    "obs": current_obs,
                    "actions": action,
                    "logprobs": logprob,
                    "rewards": reward,
                    "done": current_done, # if current_obs is terminal
                    "next_obs": next_obs,
                    "next_done": dones, # if next_obs is terminal
                },
                batch_size=[current_obs.shape[0]],
            )
        )

        current_obs = next_obs.to(device, non_blocking=True)
        current_done = dones.to(device, non_blocking=True)

    data_block = torch.stack(transitions, dim=0).to(device)
    return data_block, current_obs, current_done

def split_into_episodes(data, args, remove_last_step_from_terminal=False):

    """
    Splits a stacked TensorDict of trajectories into a list of episodes.
    """

    episodes = []

    # transposing to makes it easier to work with
    dones_transposed = data.get("done").T # (num_envs, num_steps)

    # Loop
    for env_idx in range(args.num_envs):

        # get the done flags
        done_indices = torch.where(dones_transposed[env_idx])[0]
        # e.g., if done_indices is [15, 48, 99], it means episodes ended at
        # steps 15, 48, and 99.

        start_step = 0
        # iterate to slice out completed episodes
        for end_step in done_indices:

            episode_slice = data[start_step : end_step + 1, env_idx]

            if remove_last_step_from_terminal:
                episode_slice = episode_slice[:-1]

            episodes.append(episode_slice)
            start_step = end_step + 1

        # if start_step is less than the total number of steps, then there is an unfinished episode fragment at the end.
        if start_step < args.num_steps:
            unfinished_episode_slice = data[start_step : args.num_steps, env_idx]
            episodes.append(unfinished_episode_slice)

    return episodes