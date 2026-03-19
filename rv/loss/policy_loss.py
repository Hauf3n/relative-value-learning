import torch

def policy_loss(agent, obs, actions, logprobs, normalize_advantages, advantages, clip_coef):
    
    # get log probabilities and entropy
    _, newlogprob, entropy = agent.get_action(obs, actions)
    logratio = newlogprob - logprobs
    ratio = logratio.exp()

    with torch.no_grad():
        # calculate approx_kl http://joschu.net/blog/kl-approx.html
        old_approx_kl = (-logratio).mean()
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1.0).abs() > clip_coef).float().mean()

    # normalize advantages (for ablation on mini-batches instead of full batch)
    if normalize_advantages:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # policy loss
    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

    # entropy loss
    entropy_loss = - entropy.mean()

    return pg_loss, entropy_loss, newlogprob.mean(), approx_kl, clipfrac