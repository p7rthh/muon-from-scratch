"""Muon optimizer, implemented from scratch.

Muon = MomentUm Orthogonalized by Newton-Schulz (Jordan et al., 2024).
For each 2D weight matrix: take the (Nesterov) momentum of the gradient,
orthogonalize it with a few Newton-Schulz iterations, then apply it.

Scaling options:
  "moonshot": update *= 0.2 * sqrt(max(rows, cols))   (Liu et al., 2025)
              -> update RMS ~ 0.2, matching AdamW, so the AdamW LR can be reused.
  "keller":   update *= sqrt(max(1, rows / cols))      (original Muon)
              -> needs a much larger LR (~0.02).
"""
import torch


def newton_schulz(G, steps=5, eps=1e-7):
    """Approximately orthogonalize G: push all its singular values towards 1.

    Uses the quintic iteration X <- aX + b(XX^T)X + c(XX^T)^2 X with
    coefficients tuned (Jordan et al.) to converge fast from small values.
    Output singular values land roughly in [0.7, 1.2], which is good enough.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:  # work with the wide orientation: X @ X.T is the smaller matrix
        X = X.T
    X = X / (X.norm() + eps)  # Frobenius norm >= spectral norm, so all singular values <= 1
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for hidden 2D weight matrices only.

    Embeddings, the output head and 1D params (LayerNorm, biases) must use AdamW.
    """

    def __init__(self, params, lr=1e-3, momentum=0.95, nesterov=True,
                 ns_steps=5, weight_decay=0.1, scale="moonshot"):
        assert scale in ("moonshot", "keller")
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, weight_decay=weight_decay, scale=scale)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, beta, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                assert g.ndim == 2, "Muon is only for 2D weight matrices"

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                # 1. Momentum: buf = beta * buf + g
                buf.mul_(beta).add_(g)
                # 2. Nesterov: look ahead along the momentum direction
                update = g.add(buf, alpha=beta) if group["nesterov"] else buf
                # 3. Orthogonalize
                update = newton_schulz(update, steps=group["ns_steps"])
                # 4. Scale the update
                rows, cols = p.shape
                if group["scale"] == "moonshot":
                    update = update * (0.2 * max(rows, cols) ** 0.5)
                else:
                    update = update * max(1.0, rows / cols) ** 0.5
                # 5. Decoupled weight decay, then the update
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)