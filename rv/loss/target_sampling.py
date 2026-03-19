import torch
from typing import Optional


@torch.no_grad()
def get_target_indices(
    i: torch.Tensor,                    # [B] anchors in [0, N)
    episode_offsets: torch.Tensor,      # [E+1], cumulative lengths; offsets[0]=0, offsets[-1]=N
    p_same: float = 0.20,
    exclude_self: bool = True,
    exact_p: bool = False,              # if True, the "otherwise" branch samples OUTSIDE the episode
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    
    """
    For each anchor index i[b], sample j[b].

    If exact_p == False:
      - with prob p_same: j from same episode as i (uniform; excludes i if exclude_self)
      - else: j uniform over the whole dataset (excludes i if exclude_self)
        => Achieved P(same-episode) = p_same + (1 - p_same) * base_rate,
           where base_rate = (L-1)/(N-1) if exclude_self else L/N for that i's episode length L.

    If exact_p == True:
      - with prob p_same: j from same episode as i (uniform; excludes i if exclude_self)
      - else: j uniform from OUTSIDE i's episode (always excludes the whole episode)
        => Achieved P(same-episode) approx p_same (exact unless L==1 and exclude_self).

    Args:
        i: LongTensor of anchors, shape [B], values in [0, N).
        episode_offsets: LongTensor [E+1], cumulative episode starts; last entry equals N.
        p_same: target probability to draw from the same episode branch.
        exclude_self: whether to forbid j == i.
        exact_p: enforce exact mixture by sampling outside the episode in the "otherwise" branch.
        generator: optional torch.Generator for determinism.

    Returns:
        j: LongTensor [B]
    """
    assert episode_offsets.dim() == 1 and episode_offsets.numel() >= 2, "bad offsets"
    i = i.long()
    device = i.device
    N = int(episode_offsets[-1].item())
    assert N > 0, "empty dataset"
    B = i.numel()

    # Map each i to its episode [start, end)
    eidx = torch.bucketize(i, episode_offsets[1:])
    start = episode_offsets[eidx].to(device=device)
    end   = episode_offsets[eidx + 1].to(device=device)
    length = end - start  # [B]

    # Bernoulli to decide same-episode vs otherwise; disallow same-episode if impossible
    can_same = length > (1 if exclude_self else 0)
    u = torch.rand(B, device=device, generator=generator)
    do_same = (u < p_same) & can_same

    # --- SAME-EPISODE branch ---
    if exclude_self:
        # uniform over {start,...,end-1} \ {i} via cyclic offset trick
        r = torch.floor(torch.rand(B, device=device, generator=generator) *
                        torch.clamp_min(length - 1, 1)).long()
        j_same = start + ((i - start + 1 + r) % torch.clamp_min(length, 1))
    else:
        # uniform over the episode (i may reappear)
        r = torch.floor(torch.rand(B, device=device, generator=generator) *
                        torch.clamp_min(length, 1)).long()
        j_same = start + r

    # --- OTHERWISE branch ---
    if exact_p:
        # uniform over complement of [start, end)
        # map k in [0, N - length) to global by "skip-interval" transform:
        outside_sizes = N - length
        # degenerate (single-episode covering all data)
        deg = (outside_sizes == 0)

        k = torch.floor(torch.rand(B, device=device, generator=generator) *
                        torch.clamp_min(outside_sizes, 1)).long()
        j_else = k + (k >= start).long() * length  # skip [start, end)

        if deg.any():
            # fallback: global except i (to avoid self-pair)
            t = torch.randint(0, max(N - 1, 1), (deg.sum().item(),),
                              device=device, generator=generator)
            j_deg = t + (t >= i[deg]).long()
            j_else[deg] = j_deg
    else:
        # global draw; optionally exclude i only
        if exclude_self:
            t = torch.randint(0, max(N - 1, 1), (B,),
                              device=device, generator=generator)
            j_else = t + (t >= i).long()  # maps to [0..N-1] \ {i}
        else:
            j_else = torch.randint(0, N, (B,), device=device, generator=generator)

    # Select branch
    j = torch.where(do_same, j_same, j_else)
    return j