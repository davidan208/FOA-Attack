"""K-Means on many views at once, matching kmeans_pytorch run view by view (as SOTAttack uses it).

Same initial centres (drawn with np.random in the order the caller gives), squared euclidean assignment,
stop when (sum of centre shifts)^2 < tol or after 100 iterations. A view that has converged is frozen, so
each view stops at the same iteration as it would alone. Centres stay differentiable w.r.t. the tokens.
"""
import numpy as np
import torch


def draw_init(num_tokens: int, k: int) -> np.ndarray:
    """The one random draw kmeans_pytorch makes per call."""
    return np.random.choice(num_tokens, k, replace=False)


def batched_kmeans(x: torch.Tensor, init: np.ndarray, tol: float = 1e-4, iter_limit: int = 100) -> torch.Tensor:
    """x: [V, N, D] tokens, init: [V, K] token indices -> centres [V, K, D]."""
    x = x.float()
    views, num_tokens, dim = x.shape
    k = init.shape[1]
    idx = torch.as_tensor(np.asarray(init), device=x.device, dtype=torch.long)
    centres = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, dim))
    done = torch.zeros(views, dtype=torch.bool, device=x.device)
    for _ in range(iter_limit):
        with torch.no_grad():
            dist = torch.cdist(x, centres, compute_mode="donot_use_mm_for_euclid_dist")
            member = torch.nn.functional.one_hot(dist.argmin(dim=2), k).to(x.dtype)     # [V, N, K]
            counts = member.sum(dim=1)                                                  # [V, K]
        new = torch.bmm(member.transpose(1, 2), x) / counts.clamp(min=1).unsqueeze(-1)
        empty = (counts == 0) & ~done.unsqueeze(1)
        if bool(empty.any()):                 # as kmeans_pytorch: an empty cluster takes a random token
            new = new.clone()
            for v, c in empty.nonzero().tolist():
                new[v, c] = x[v, torch.randint(num_tokens, (1,)).item()]
        with torch.no_grad():
            shift = (new - centres).pow(2).sum(dim=2).sqrt().sum(dim=1)
        centres = torch.where(done[:, None, None], centres, new)
        done = done | (shift ** 2 < tol)
        if bool(done.all()):
            break
    return centres
