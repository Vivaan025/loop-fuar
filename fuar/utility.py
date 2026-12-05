"""Utility estimators: small networks that predict the value of one more loop on a token.

``self_head``   g_theta: predicted reduction of the token's own loss.
``future_head`` v_phi:   predicted (weighted) reduction of the losses of later tokens.

Inputs are available at decision time and depend only on the prefix (causal):
the token's current state ``h``, its most recent update ``last_delta`` (how much the last loop
it received changed it), the loop index and the compute budget. The attention keys/values of
the plan's ``v_phi(H, K, V, C)`` are linear maps of the normalised state, so they are not fed
separately. Heads are deliberately tiny: their cost is charged to the policy.
"""

from __future__ import annotations

from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class UtilityHead(nn.Module):
    def __init__(self, d_model: int, hidden: int, max_loops: int):
        super().__init__()
        self.d_model, self.hidden = d_model, hidden
        self.norm_h = nn.LayerNorm(d_model)
        self.norm_d = nn.LayerNorm(d_model)
        self.inp = nn.Linear(2 * d_model, hidden)
        self.loop_emb = nn.Embedding(max_loops, hidden)
        self.rate_proj = nn.Linear(1, hidden)
        self.mid = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        # Targets are regressed in units of their training std; predictions are returned in nats.
        self.register_buffer("target_scale", torch.ones(()))

    def forward_scaled(self, h, last_delta, loop: Union[int, torch.Tensor], rate: torch.Tensor) -> torch.Tensor:
        """Prediction in units of ``target_scale``. h, last_delta: [..., d]; rate: [...]."""
        dt = self.inp.weight.dtype
        x = torch.cat([self.norm_h(h.to(dt)), self.norm_d(last_delta.to(dt))], dim=-1)
        loop = torch.as_tensor(loop, device=x.device)
        z = self.inp(x) + self.loop_emb(loop.long()) + self.rate_proj(rate.to(dt).unsqueeze(-1))
        return self.out(F.gelu(self.mid(F.gelu(z)))).squeeze(-1)

    def forward(self, h, last_delta, loop, rate) -> torch.Tensor:
        return self.forward_scaled(h, last_delta, loop, rate) * self.target_scale

    def macs(self) -> float:
        """Multiply-accumulates to score one token."""
        return float(2 * self.d_model * self.hidden + self.hidden * self.hidden + self.hidden)


class UtilityEstimator(nn.Module):
    def __init__(self, d_model: int, hidden: int, max_loops: int):
        super().__init__()
        self.args = dict(d_model=d_model, hidden=hidden, max_loops=max_loops)
        self.self_head = UtilityHead(d_model, hidden, max_loops)
        self.future_head = UtilityHead(d_model, hidden, max_loops)

    @torch.no_grad()
    def self_value(self, h, last_delta, loop, rate) -> torch.Tensor:
        return self.self_head(h, last_delta, loop, rate)

    @torch.no_grad()
    def future_value(self, h, last_delta, loop, rate) -> torch.Tensor:
        return self.future_head(h, last_delta, loop, rate)


def save_estimator(est: UtilityEstimator, path: str, extra: dict | None = None) -> None:
    torch.save({"args": est.args, "state": est.state_dict(), **(extra or {})}, path)


def load_estimator(path: str, device: Union[str, torch.device] = "cpu") -> UtilityEstimator:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    est = UtilityEstimator(**ck["args"])
    est.load_state_dict(ck["state"])
    return est.to(device).eval()
