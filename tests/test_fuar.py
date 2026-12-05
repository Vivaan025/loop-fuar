"""Correctness tests for the parts the scientific claims rest on."""

import numpy as np
import pytest
import torch

from fuar.config import DataConfig, ModelConfig, load_config
from fuar.counterfactual import flip_window_deltas, joint_vs_single, measure_batch, utility_targets
from fuar.data import ROLE_ID, SyntheticVocab, generate_synthetic
from fuar.model import LoopedTransformer
from fuar.policies import (
    EntropyPolicy, FixedDepthPolicy, OraclePolicy, RandomPolicy, Selector, UtilityPolicy, sample_random_masks, topk_mask,
)
from fuar.stats import cluster_bootstrap_mean, rankdata, spearman
from fuar.utility import UtilityEstimator
from fuar.utils import block_macs

B, T, V = 3, 24, 50


def make_model(share=True, min_loops=1, seed=0):
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=V, d_model=32, n_heads=4, d_ff=64, max_loops=4, min_loops=min_loops,
                      share_weights=share, max_seq_len=64)
    model = LoopedTransformer(cfg).double().eval()
    # The default init makes updates tiny; perturb so that tests exercise non-trivial dynamics.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.2 * torch.randn_like(p))
    return model


def batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (B, T), generator=g)
    y = torch.randint(0, V, (B, T), generator=g)
    return x, y, g


def test_full_schedule_equals_no_schedule():
    model = make_model()
    x, y, _ = batch()
    full = torch.ones(B, 4, T, dtype=torch.bool)
    assert torch.allclose(model(x, y).token_loss, model(x, y, masks=full).token_loss)


def test_causality():
    """Changing a later input token must not change any earlier position's output."""
    model = make_model()
    x, y, g = batch()
    masks = sample_random_masks(B, T, 4, 1, 0.5, x.device, g)
    h1 = model(x, masks=masks).h
    x2 = x.clone()
    x2[:, 15] = (x2[:, 15] + 1) % V
    h2 = model(x2, masks=masks).h
    assert torch.allclose(h1[:, :15], h2[:, :15], atol=1e-12)
    assert not torch.allclose(h1[:, 15:], h2[:, 15:])


def test_unselected_tokens_keep_their_state():
    model = make_model()
    x, _, g = batch()
    masks = sample_random_masks(B, T, 4, 1, 0.3, x.device, g)
    out = model(x, masks=masks, trace=True)
    for r in range(1, 4):
        same = (out.states[r + 1] == out.states[r]).all(-1)
        assert torch.equal(same, ~masks[:, r])


def test_final_loop_update_does_not_affect_other_tokens():
    model = make_model()
    x, _, _ = batch()
    masks = torch.ones(B, 4, T, dtype=torch.bool)
    masks[:, 3] = False
    h0 = model(x, masks=masks).h
    masks[:, 3, 5] = True
    h1 = model(x, masks=masks).h
    changed = (h0 != h1).any(-1)
    assert changed[:, 5].all() and changed.sum() == B


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("rate", [0.0, 0.3, 1.0])
def test_sparse_path_matches_dense(share, rate):
    model = make_model(share=share)
    x, _, g = batch()
    masks = sample_random_masks(B, T, 4, 1, rate, x.device, g)
    assert torch.allclose(model(x, masks=masks).h, model.forward_sparse(x, masks=masks).h, atol=1e-10)


def test_sparse_path_matches_dense_ragged_and_empty_loops():
    model = make_model()
    x, _, g = batch()
    masks = torch.rand(B, 4, T, generator=g) < torch.tensor([0.1, 0.5, 0.9]).view(B, 1, 1)
    masks[:, 2] = False  # a loop in which nothing is selected
    masks[0, 1] = False
    dense, sparse = model(x, masks=masks), model.forward_sparse(x, masks=masks)
    assert torch.allclose(dense.h, sparse.h, atol=1e-10)


def test_sparse_path_matches_dense_with_controller():
    model = make_model()
    x, _, _ = batch()
    dense = model(x, controller=RandomPolicy(Selector(0.4), seed=3))
    sparse = model.forward_sparse(x, controller=RandomPolicy(Selector(0.4), seed=3))
    assert torch.equal(dense.masks, sparse.masks)
    assert torch.allclose(dense.h, sparse.h, atol=1e-10)


def test_topk_budget_is_exact():
    scores = torch.randn(5, 40)
    k = torch.tensor([0, 1, 7, 39, 40])
    mask = topk_mask(scores, k)
    assert torch.equal(mask.sum(1), k)
    assert scores[2][mask[2]].min() >= scores[2][~mask[2]].max()
    masks = sample_random_masks(4, 40, 4, 1, 0.25, torch.device("cpu"))
    assert masks[:, 0].all() and (masks[:, 1:].sum(-1) == 10).all()


def test_counterfactual_matches_brute_force():
    """The cached single-flip shortcut must equal re-running the model with the flipped mask."""
    model = make_model()
    x, y, g = batch()
    masks = sample_random_masks(B, T, 4, 1, 0.5, x.device, g)
    out = model(x, y, masks=masks, trace=True)
    W = 6
    for r in (1, 2, 3):
        for b, t in ((0, 2), (1, 9), (2, 17)):
            h_alt = torch.where(masks[:, r].unsqueeze(-1), out.states[r], out.cands[r])
            delta, valid = flip_window_deltas(model, out.states[r + 1], h_alt, r, masks, y, out.token_loss,
                                              torch.tensor([b]), torch.tensor([t]), W)
            flipped = masks.clone()
            flipped[b, r, t] = ~flipped[b, r, t]
            brute = (out.token_loss - model(x, y, masks=flipped).token_loss)[b, t : t + W + 1]
            assert valid.all()
            assert torch.allclose(delta[0], brute, atol=1e-10)
            if r == 3:
                assert (delta[0, 1:] == 0).all()


def test_measure_batch_sign_and_null():
    model = make_model()
    x, y, g = batch()
    masks = sample_random_masks(B, T, 4, 1, 0.5, x.device, g)
    rec = measure_batch(model, x, y, masks, samples_per_loop=4, window=5, generator=g, null_per_batch=4)
    assert rec["delta"].shape == (B * 3 * 4, 6)
    assert rec["null_abs"].max() < 1e-9
    base = model(x, y, masks=masks).token_loss
    for n in range(rec["loop"].numel()):
        b, r, t = int(rec["seq"][n]), int(rec["loop"][n]), int(rec["pos"][n])
        with_m, without_m = masks.clone(), masks.clone()
        with_m[b, r, t], without_m[b, r, t] = True, False
        expect = (model(x, y, masks=without_m).token_loss - model(x, y, masks=with_m).token_loss)[b, t : t + 6]
        assert bool(rec["selected"][n]) == bool(masks[b, r, t])
        assert torch.allclose(rec["delta"][n], expect.float(), atol=1e-5)
        assert abs(float(rec["base_loss"][n]) - float(base[b, t])) < 1e-5


def test_joint_equals_single_for_one_token_sets():
    model = make_model()
    x, y, g = batch()
    masks = sample_random_masks(B, T, 4, 1, 0.5, x.device, g)
    joint, add = joint_vs_single(model, x, y, masks, r=1, set_size=1, n_sets=3, generator=g)
    assert torch.allclose(joint, add, atol=1e-6)


def test_utility_targets():
    delta = torch.tensor([[1.0, 2.0, 4.0, 8.0]])
    s, f = utility_targets(delta)
    assert s.item() == 1.0 and f.item() == 14.0
    assert utility_targets(delta, window=2)[1].item() == 6.0
    assert utility_targets(delta, gamma=0.5)[1].item() == 2.0 + 2.0 + 2.0


def test_policies_respect_budget_and_oracle_scores_are_true_deltas():
    model = make_model()
    x, y, _ = batch()
    est = UtilityEstimator(32, 16, 4).double()
    k = round(0.25 * T)
    for pol in (RandomPolicy(Selector(0.25)), EntropyPolicy(Selector(0.25)), UtilityPolicy(Selector(0.25), est),
                OraclePolicy(Selector(0.25), "total", window=4)):
        masks = model(x, y, controller=pol).masks
        assert masks[:, 0].all() and (masks[:, 1:].sum(-1) == k).all()
    assert model(x, controller=FixedDepthPolicy(2)).masks.sum(1).eq(2).all()

    # Oracle self-score in the last loop = loss drop from updating that token in that loop.
    pol = OraclePolicy(Selector(0.25), "self", window=4)
    pol.begin(model, x, y)
    out = model(x, y, trace=True)
    score = pol.scores(3, out.states[3], out.last_deltas[3])
    none = torch.ones(B, 4, T, dtype=torch.bool)
    none[:, 3] = False
    expect = model(x, y, masks=none).token_loss - out.token_loss
    assert torch.allclose(score, expect, atol=1e-9)


def test_threshold_selector_calibration():
    sel = Selector(0.3, "threshold")
    g = torch.Generator().manual_seed(0)
    sel.start_calibration()
    for _ in range(20):
        sel(1, torch.randn(8, 100, generator=g))
    sel.finish_calibration()
    rate = sel(1, torch.randn(64, 100, generator=g)).float().mean().item()
    assert abs(rate - 0.3) < 0.03
    with pytest.raises(RuntimeError):
        sel(2, torch.randn(2, 10))


def test_block_macs():
    cfg = ModelConfig(vocab_size=V, d_model=8, n_heads=2, d_ff=16, max_loops=2)
    masks = torch.zeros(1, 2, 3, dtype=torch.bool)
    masks[0, 0] = True
    per_update = 4 * 64 + 2 * 8 * 16
    assert block_macs(cfg, masks) == pytest.approx((3 * per_update + (1 + 2 + 3) * 16) / 3)


def test_synthetic_task_is_consistent():
    cfg = DataConfig(seq_len=120, n_vars=40, n_values=6, max_depth=3)
    d = generate_synthetic(cfg, 20, seed=0)
    voc = SyntheticVocab(40, 6)
    assert d["tokens"].max() < voc.size
    for toks, roles, depth in zip(d["tokens"], d["role"], d["depth"]):
        value, dep = {}, {}
        i = 1
        while i + 4 < len(toks):
            if toks[i] == voc.QUERY:
                var = toks[i + 1]
                assert roles[i + 3] == ROLE_ID["answer"]
                assert toks[i + 3] == value[var] and depth[i + 3] == dep[var]
                i += 5
            else:
                var, rhs = toks[i], toks[i + 2]
                assert var not in value
                if rhs >= voc.val0:
                    value[var], dep[var] = rhs, 0
                else:
                    value[var], dep[var] = value[rhs], dep[rhs] + 1
                assert dep[var] <= 3
                i += 4
        assert (depth[roles != ROLE_ID["answer"]] == -1).all()


def test_stats():
    assert np.allclose(rankdata(np.array([10.0, 20.0, 10.0, 30.0])), [1.5, 3.0, 1.5, 4.0])
    x = np.arange(50.0)
    assert spearman(x, x**3) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    res = cluster_bootstrap_mean(rng.normal(1.0, 1.0, 2000), np.repeat(np.arange(200), 10), n_boot=500)
    assert res["ci_lo"] < 1.0 < res["ci_hi"] and res["p_value"] < 0.01


def test_config_overrides_and_validation(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  d_model: 64\n  n_heads: 4\n")
    cfg = load_config(str(p), ["train.lr=3e-4", "eval.rates=[0.1,0.2]", "train.resume=false"])
    assert cfg.model.d_model == 64 and cfg.train.lr == 3e-4 and cfg.eval.rates == [0.1, 0.2] and cfg.train.resume is False
    with pytest.raises(KeyError):
        load_config(str(p), ["train.nope=1"])
    with pytest.raises(ValueError):
        load_config(str(p), ["model.min_loops=0"])
