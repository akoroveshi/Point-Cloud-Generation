"""Checks for the ShapeNet data code on a tiny fake dataset"""
import subprocess
import sys
import tempfile

import torch

from pcfm.data import ShapeNetSampler, build_sampler
from tests.fake_shapenet import make


def main():
    with tempfile.TemporaryDirectory() as tmp:
        make(f"{tmp}/pc15k")
        subprocess.run([sys.executable, "prepare_shapenet.py", "--from", "pc15k", "--src", f"{tmp}/pc15k", "--dst", f"{tmp}/sn",
                        "--points", "3000"], check=True, capture_output=True)
        s = ShapeNetSampler(f"{tmp}/sn", ["airplane", "chair", "car"], n_points=2048)
        assert s.in_ch == 3 and s.num_classes == 3
        assert s.train_x.abs().max() <= 1.0 + 1e-5, "unit_ball: every train point must lie inside the unit ball"
        assert s.train_x.reshape(-1, 3).mean(0).abs().max() < 1e-3, "train data must be centred"
        g = torch.Generator(); g.manual_seed(0)
        x, y = s.sample_batch(16, g)
        assert x.shape == (16, 2048, 3) and y.shape == (16,) and set(y.tolist()) <= {0, 1, 2}
        assert len({tuple(r.tolist()) for r in x[0]}) == 2048, "points of one cloud must be distinct (no replacement)"
        x2, _ = s.sample_batch(16, g)
        assert not torch.equal(x, x2), "batches must differ"
        a, ya = s.fixed_set(5, seed=1, split="val")
        b, yb = s.fixed_set(5, seed=1, split="val")
        c, _ = s.fixed_set(5, seed=2, split="val")
        assert torch.equal(a, b) and not torch.equal(a, c), "fixed_set must be deterministic per seed"
        assert a.shape == (15, 2048, 3) and ya.tolist() == [0] * 5 + [1] * 5 + [2] * 5
        assert s.fixed_set(0, split="test")[0].shape[0] == 24, "per_class <= 0 returns every shape of the split (8 x 3)"
        assert s.fixed_set(100, split="test")[0].shape[0] == 24, "per_class larger than the split returns the whole split"
        s2 = ShapeNetSampler(f"{tmp}/sn", ["airplane", "chair", "car"], 2048, stats=s.stats)
        assert torch.allclose(s2.train_x, s.train_x), "stored stats must reproduce the same normalisation"
        arg = dict(dataset="shapenet", data_root=f"{tmp}/sn", categories=["airplane", "chair", "car"], n_points=2048,
                   norm="unit_ball", norm_stats=s.stats)
        assert torch.allclose(build_sampler(arg, "cpu", ["airplane", "chair", "car"]).train_x, s.train_x)
        std = ShapeNetSampler(f"{tmp}/sn", ["airplane"], 2048, norm="std")
        assert abs(std.train_x.reshape(-1).std().item() - 1.0) < 1e-2, "norm=std: global std must be 1"
    print("shapenet data: loader, normalisation, splits, determinism and stats round-trip OK")


if __name__ == "__main__":
    main()