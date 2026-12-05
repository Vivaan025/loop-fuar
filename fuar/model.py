"""Shared-weight looped Transformer with token-selective refinement.

Semantics
---------
The model applies one Transformer block ``F_W`` for ``R = max_loops`` iterations. A compute
schedule ``M in {0,1}^{R x T}`` says which tokens are updated in which loop:

    H_i^{(r+1)} = F_W(H^{(r)})_i   if M[r, i] = 1
    H_i^{(r+1)} = H_i^{(r)}        otherwise

All tokens read the *previous* iteration's representations (causally), so refining token ``i``
in loop ``r`` can only help a later token ``j > i`` if ``j`` is itself updated in some loop
``> r``. In particular, an update in the final loop has exactly zero effect on other tokens.

Two numerically equivalent execution paths are provided:

* ``forward``         dense: the block is evaluated on every token and blended with the mask.
                      Differentiable; used for training, evaluation and counterfactuals.
* ``forward_sparse``  the block is evaluated only for selected tokens, with attention keys and
                      values cached across loops for tokens whose state did not change. This is
                      the path whose wall-clock latency reflects the compute actually saved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class Controller(Protocol):
    """Decides which tokens are updated in each extra loop (see ``fuar.policies``)."""

    def begin(self, model: "LoopedTransformer", idx: torch.Tensor, targets: Optional[torch.Tensor]) -> None: ...

    def select(self, r: int, h: torch.Tensor, last_delta: torch.Tensor) -> torch.Tensor: ...


@dataclass
class LoopOutput:
    h: torch.Tensor  # [B, T, d] final hidden state (before the final norm)
    masks: torch.Tensor  # [B, R, T] bool, realised compute schedule
    logits: Optional[torch.Tensor] = None  # [B, T, V]
    token_loss: Optional[torch.Tensor] = None  # [B, T] next-token NLL in nats
    loss: Optional[torch.Tensor] = None  # scalar mean NLL
    # Populated when trace=True (index r = quantities at the *start* of loop r):
    states: list = field(default_factory=list)  # R+1 tensors; states[R] is the final state
    cands: list = field(default_factory=list)  # R tensors; cands[r] = F_W(states[r]) for all tokens
    last_deltas: list = field(default_factory=list)  # R tensors; most recent update of each token


def _rope_tables(dim_head: int, max_len: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim_head, 2, dtype=torch.float32) / dim_head))
    ang = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding. x: [..., Dh]; cos/sin broadcastable to [..., Dh/2]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    """Pre-norm Transformer block: causal self-attention then feed-forward, each residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.d_head = d // cfg.n_heads
        self.dropout = cfg.dropout
        self.ln1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, d)
        self.drop = nn.Dropout(cfg.dropout)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.n_heads, self.d_head))  # [..., H, Dh]

    def keys_values(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Attention memory of tokens with state ``h`` [..., d] -> (K, V) each [..., H, Dh].

        ``cos``/``sin`` are the rotary tables of the tokens' positions, shape [..., Dh/2].
        """
        x = self.ln1(h)
        k = _rotate(self._heads(self.k_proj(x)), cos.unsqueeze(-2), sin.unsqueeze(-2))
        v = self._heads(self.v_proj(x))
        return k, v

    def _finish(self, h: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """attn: [B, H, N, Dh] attention output for the N query tokens with state h [B, N, d]."""
        h = h + self.drop(self.o_proj(attn.transpose(1, 2).flatten(-2)))
        return h + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(h)))))

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Dense causal update of every token. h: [B, T, d]; cos/sin: [T, Dh/2]."""
        x = self.ln1(h)
        c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)  # [T, 1, Dh/2]
        q = _rotate(self._heads(self.q_proj(x)), c, s).transpose(1, 2)
        k = _rotate(self._heads(self.k_proj(x)), c, s).transpose(1, 2)
        v = self._heads(self.v_proj(x)).transpose(1, 2)
        p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=p)
        return self._finish(h, attn)

    def update_subset(
        self,
        h_sel: torch.Tensor,  # [B, K, d] states of the selected tokens
        pos_sel: torch.Tensor,  # [B, K] their positions
        k_mem: torch.Tensor,  # [B, T, H, Dh] cached (rotated) keys of all tokens
        v_mem: torch.Tensor,  # [B, T, H, Dh] cached values of all tokens
        cos: torch.Tensor,
        sin: torch.Tensor,  # [T, Dh/2]
    ) -> torch.Tensor:
        """Update only the selected tokens, attending causally over the cached memory."""
        T = k_mem.shape[1]
        x = self.ln1(h_sel)
        c, s = cos[pos_sel].unsqueeze(-2), sin[pos_sel].unsqueeze(-2)  # [B, K, 1, Dh/2]
        q = _rotate(self._heads(self.q_proj(x)), c, s).transpose(1, 2)  # [B, H, K, Dh]
        allowed = torch.arange(T, device=h_sel.device)[None, None, None, :] <= pos_sel[:, None, :, None]
        attn = F.scaled_dot_product_attention(
            q, k_mem.transpose(1, 2).to(q.dtype), v_mem.transpose(1, 2).to(q.dtype), attn_mask=allowed
        )
        return self._finish(h_sel, attn)


class LoopedTransformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        n_blocks = 1 if cfg.share_weights else cfg.max_loops
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(n_blocks))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        cos, sin = _rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for blk in self.blocks:  # scale residual-writing projections by effective depth
            for w in (blk.o_proj.weight, blk.fc2.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * cfg.max_loops))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    # ------------------------------------------------------------------ building blocks
    @property
    def R(self) -> int:
        return self.cfg.max_loops

    def block_at(self, r: int) -> Block:
        return self.blocks[0 if self.cfg.share_weights else r]

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        return self.drop(self.tok_emb(idx))

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.ln_f(h))

    def token_nll(self, h: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-token next-token NLL (nats), computed in float32. h: [..., d]; targets: [...]."""
        logits = self.readout(h).float()
        return F.cross_entropy(logits.flatten(0, -2), targets.flatten(), reduction="none").view(targets.shape)

    def num_params(self, exclude_embeddings: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_emb.weight.numel() if exclude_embeddings else n

    def run_loops(self, h: torch.Tensor, start: int, masks: torch.Tensor) -> torch.Tensor:
        """Continue the recurrence from state ``h`` (at the start of loop ``start``) with a fixed
        schedule ``masks`` [B, R, T]. Used to replay the loops that follow a counterfactual."""
        T = h.shape[1]
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        for r in range(start, self.R):
            cand = self.block_at(r)(h, cos, sin)
            h = torch.where(masks[:, r].unsqueeze(-1), cand.to(h.dtype), h)
        return h

    # ------------------------------------------------------------------ dense path
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
        controller: Optional[Controller] = None,
        trace: bool = False,
        return_logits: bool = False,
    ) -> LoopOutput:
        """Run the recurrence.

        The schedule for loops ``>= min_loops`` comes from ``masks`` ([B, R, T] bool) if given,
        else from ``controller``, else every token is updated in every loop.
        """
        B, T = idx.shape
        cfg = self.cfg
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        h = self.embed(idx)
        last_delta = torch.zeros_like(h)
        ones = torch.ones(B, T, dtype=torch.bool, device=idx.device)
        used: list[torch.Tensor] = []
        out = LoopOutput(h=h, masks=ones)
        if controller is not None and masks is None:
            controller.begin(self, idx, targets)
        for r in range(cfg.max_loops):
            if r < cfg.min_loops:
                m = ones
            elif masks is not None:
                m = masks[:, r]
            elif controller is not None:
                with torch.no_grad():
                    m = controller.select(r, h.detach(), last_delta.detach())
            else:
                m = ones
            if trace:
                out.states.append(h)
                out.last_deltas.append(last_delta)
            cand = self.block_at(r)(h, cos, sin).to(h.dtype)
            if trace:
                out.cands.append(cand)
            mm = m.unsqueeze(-1)
            last_delta = torch.where(mm, cand - h, last_delta)
            h = torch.where(mm, cand, h)
            used.append(m)
        if trace:
            out.states.append(h)
        out.h = h
        out.masks = torch.stack(used, dim=1)
        if targets is not None or return_logits:
            logits = self.readout(h)
            if return_logits:
                out.logits = logits
            if targets is not None:
                out.token_loss = F.cross_entropy(
                    logits.float().view(B * T, -1), targets.reshape(-1), reduction="none"
                ).view(B, T)
                out.loss = out.token_loss.mean()
        return out

    # ------------------------------------------------------------------ sparse path
    @torch.no_grad()
    def forward_sparse(
        self,
        idx: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        controller: Optional[Controller] = None,
    ) -> LoopOutput:
        """Inference path that only computes the selected token updates.

        Keys/values are cached per token and recomputed only for tokens whose state changed in
        the previous loop (possible because the block weights are shared across loops; with
        untied weights the memory is recomputed every loop).
        """
        B, T = idx.shape
        cfg = self.cfg
        dev = idx.device
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        h = self.embed(idx)
        last_delta = torch.zeros_like(h)
        ones = torch.ones(B, T, dtype=torch.bool, device=dev)
        used: list[torch.Tensor] = []
        k_mem = v_mem = None
        dirty = ones  # tokens whose cached K/V are stale
        if controller is not None and masks is None:
            controller.begin(self, idx, None)
        for r in range(cfg.max_loops):
            blk = self.block_at(r)
            if r < cfg.min_loops or (masks is None and controller is None):
                cand = blk(h, cos, sin).to(h.dtype)
                last_delta, h = cand - h, cand
                k_mem, dirty = None, ones
                used.append(ones)
                continue
            m = masks[:, r] if masks is not None else controller.select(r, h, last_delta)
            used.append(m)
            count = m.sum(dim=1)
            k_max = int(count.max())
            if k_max == 0:
                continue  # nothing changes; cached memory stays valid
            if k_mem is None or not cfg.share_weights:
                k_mem, v_mem = blk.keys_values(h, cos, sin)
            else:
                b, t = dirty.nonzero(as_tuple=True)
                if b.numel():
                    k_new, v_new = blk.keys_values(h[b, t], cos[t], sin[t])
                    k_mem[b, t] = k_new.to(k_mem.dtype)
                    v_mem[b, t] = v_new.to(v_mem.dtype)
            # Selected positions first, padded to the per-batch maximum count.
            order = torch.argsort(m.to(torch.uint8), dim=1, descending=True, stable=True)[:, :k_max]
            valid = torch.arange(k_max, device=dev)[None, :] < count[:, None]
            h_sel = torch.gather(h, 1, order.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
            new_sel = blk.update_subset(h_sel, order, k_mem, v_mem, cos, sin).to(h.dtype)
            bv, kv = valid.nonzero(as_tuple=True)
            tv = order[bv, kv]
            last_delta[bv, tv] = new_sel[bv, kv] - h[bv, tv]
            h[bv, tv] = new_sel[bv, kv]
            dirty = m
        return LoopOutput(h=h, masks=torch.stack(used, dim=1))
