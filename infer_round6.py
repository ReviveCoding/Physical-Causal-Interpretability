"""Round 6 current forecasts and intervention replay. Input values are in amperes."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("target", "generic", "pt", "tp", "wrong", "random", "direct")
SEEDS = (17, 43, 97)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(3, 24)
        self.pos = nn.Parameter(torch.zeros(1, 9, 24))
        self.att = nn.TransformerEncoderLayer(24, 3, 48, dropout=0, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 1))

    def read(self, residual):
        a = self.att
        h = a.norm1(residual)
        return self.head(a.norm2(h + a.linear2(a.activation(a.linear1(h))))).squeeze(-1) * 32


def inputs(cmd, obs, request):
    cmd, obs = (torch.as_tensor(v, dtype=torch.float32).reshape(-1, 8) for v in (cmd, obs))
    if cmd.shape != obs.shape or not torch.isfinite(cmd + obs).all():
        raise ValueError("expected eight finite commands and observations per history")
    u = torch.full_like(cmd[:, 0], float(request))
    x = torch.zeros(len(cmd), 9, 3)
    x[:, :8, 0], x[:, :8, 1] = cmd / 32, obs / 32
    x[:, 8, 0], x[:, 8, 2] = u / 32, 1
    match = cmd == u[:, None]
    idx = torch.where(match, torch.arange(8), -1).amax(1)
    last = obs[torch.arange(len(obs)), torch.where(idx < 0, 7, idx)]
    features = torch.stack([u, obs[:, -1], obs.amax(1), obs.mean(1),
                            (obs * (torch.arange(8) - 3.5)).sum(1) / 42, last,
                            cmd[:, -1], cmd.mean(1), match.sum(1), torch.full_like(u, 8)], 1)
    return x, features


@torch.inference_mode()
def predict(root, seed, rank, cmd, obs, request=32):
    x, features = inputs(cmd, obs, request)
    net = Transformer().eval()
    state = torch.load(root / f"trajectory_{seed}_true_200.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(state)
    att = net.att.self_attn
    inp = net.inp(x) + net.pos
    q, k, v = F.linear(inp, att.in_proj_weight, att.in_proj_bias).reshape(-1, 9, 3, 3, 8).unbind(2)
    terms = v * ((q[:, -1, None] * k).sum(-1) / (8 ** 0.5)).softmax(1)[..., None]
    residual = inp[:, -1] + att.out_proj(terms.sum(1).flatten(1))
    sites = torch.stack([terms[:, :8].sum(1), terms[:, :4].sum(1),
                         terms[:, 4:8].sum(1)], 2).reshape(-1, 9, 8)
    result = {"native": net.read(residual)}
    with np.load(root / f"interventions_{seed}.npz", allow_pickle=False) as table:
        site = int(table[f"site_{rank}"].item())
        start = (site // 3) * 8
        block = att.out_proj.weight[:, start:start + 8]
        for arm in ARMS:
            U, V, mean, sd, scale, W, bias = [
                torch.tensor(table[f"{arm}_{rank}_{i}"], dtype=torch.float32) for i in range(7)]
            values = (torch.cat([features, sites[:, site] @ U], 1) - mean) / sd
            shift = torch.tanh(values @ W + bias) * 2 * scale
            if arm == "direct":
                pred = result["native"] + shift.sum(-1) / (W.shape[-1] ** 0.5)
            else:
                pred = net.read(residual + F.linear(shift @ V.T, block))
            result["ad_" + arm] = pred
    return {key: val.numpy() for key, val in result.items()}


def replay(root, path):
    for rank in (1, 2):
        errors, worst = [], 0.0
        for group in ("A", "B"):
            with np.load(path / "data" / f"final_{group}.npz", allow_pickle=False) as panel:
                y = panel["y"][:, :, 1]
                obs = panel["obs"]
                cmd = np.repeat(panel["h"], y.shape[1], axis=0)
            for seed in SEEDS:
                pred = predict(root, seed, rank, cmd, obs)
                saved = path / "results" / "rows" / f"{group}_base_32_{seed}_{rank}.npz"
                with np.load(saved, allow_pickle=False) as ref:
                    for key, val in pred.items():
                        diff = np.abs(val.reshape(y.shape) - ref[key])
                        worst = max(worst, float(diff.max()))
                        np.testing.assert_allclose(val.reshape(y.shape), ref[key], atol=1e-4,
                                                   rtol=0, equal_nan=False)
                errors.append([np.abs(pred[k].reshape(y.shape) - y).mean()
                               for k in ("native", "ad_target", "ad_generic")])
        print("rank", rank, "MAE (native, target, generic) in A", np.mean(errors, 0),
              "maximum prediction difference", worst)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, default=17)
    p.add_argument("--rank", type=int, choices=(1, 2), default=2)
    p.add_argument("--commands", nargs=8, type=float, default=[8, 16, 24, 32] * 2)
    p.add_argument("--currents", nargs=8, type=float, default=[8, 16, 22, 24, 8, 15, 21, 23])
    p.add_argument("--request", type=int, choices=(8, 16, 24, 32), default=32)
    p.add_argument("--replay", type=Path, help="Original R6 directory with data and results/rows")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.replay:
        replay(a.weights, a.replay)
    else:
        for key, value in predict(a.weights, a.seed, a.rank, a.commands,
                                  a.currents, a.request).items():
            print(f"{key}: {value.item():.6f} A")


if __name__ == "__main__":
    main()
