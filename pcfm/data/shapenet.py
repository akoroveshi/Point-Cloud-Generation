"""ShapeNet point clouds (3D)with standard setup used by PointFlow:
  - ShapeNetCore.v2 point clouds with 15 000 points per shape ("PC15k", released by PointFlow)
  - Every training step draws 2048 random points out of the 15 000 of each shape
  - The reference set for the metrics is the `val` split (what PointFlow and LION call the reference set).

Data layout (made by prepare_shapenet.py):   <root>/<category>_<split>.npy
  
One mean/scale is shared by all categories, so the relative size of an airplane and a car is kept.
"""
import json
import os

import numpy as np
import torch

SYNSETS = {  # ShapeNetCore synset ids
    "airplane": "02691156", 
    "bench": "02828884", 
    "cabinet": "02933112", 
    "car": "02958343", 
    "chair": "03001627",
    "lamp": "03636649", 
    "sofa": "04256520", 
    "table": "04379243", 
    "watercraft": "04530566",
}
DEFAULT_CATEGORIES = ["airplane", "chair", "car"]
SPLITS = ("train", "val", "test")


def split_path(root, category, split):
    return os.path.join(root, f"{category}_{split}.npy")


class ShapeNetSampler:
    in_ch = 3

    def __init__(self, root, categories=None, n_points=2048, device="cpu", norm="unit_ball", stats=None,
                 eval_split="val"):
        self.root, self.names = root, list(categories or DEFAULT_CATEGORIES)
        self.n, self.device, self.norm, self.eval_split = n_points, device, norm, eval_split
        for c in self.names:
            if not os.path.exists(split_path(root, c, "train")):
                raise FileNotFoundError(f"{split_path(root, c, 'train')} not found - run prepare_shapenet.py first")
        self._cache = {}
        tr = [np.load(split_path(root, c, "train"), mmap_mode="r") for c in self.names]
        self.P = min(a.shape[1] for a in tr)
        if self.n > self.P:
            raise ValueError(f"n_points={self.n} but the files only hold {self.P} points per shape")
        self.stats = stats or self._compute_stats(tr)
        self.center = torch.tensor(self.stats["center"], dtype=torch.float32, device=device)
        self.scale = float(self.stats["scale"])
        self.train_x, self.train_y = self._load("train")
        print(f"[shapenet] {self.names}: {len(self.train_x)} train shapes, {self.P} points each | norm={norm} "
              f"center={np.round(self.stats['center'], 4).tolist()} scale={self.scale:.4f}")

    # statistics
    def _chunks(self, tr, size=128):
        for a in tr:
            for i in range(0, len(a), size):
                yield np.asarray(a[i:i + size], dtype=np.float64).reshape(-1, 3)

    def _compute_stats(self, tr):
        n = sum(a.shape[0] * a.shape[1] for a in tr)
        center = sum(c.sum(0) for c in self._chunks(tr)) / n
        if self.norm == "unit_ball":
            scale = max(float(np.linalg.norm(c - center, axis=1).max()) for c in self._chunks(tr))
        elif self.norm == "std":
            scale = float(np.sqrt(sum(((c - center) ** 2).sum() for c in self._chunks(tr)) / (3 * n)))
        else:
            raise ValueError(f"unknown norm '{self.norm}'")
        return {"center": center.tolist(), "scale": scale}

    def _load(self, split):
        if split in self._cache:
            return self._cache[split]
        xs, ys = [], []
        for ci, c in enumerate(self.names):
            a = np.load(split_path(self.root, c, split), mmap_mode="r")
            x = torch.from_numpy(np.array(a[:, :self.P], dtype=np.float32)).to(self.device)
            xs.append((x - self.center) / self.scale)
            ys.append(torch.full((len(x),), ci, dtype=torch.long, device=self.device))
        out = (torch.cat(xs), torch.cat(ys))
        self._cache[split] = out
        return out

    @property
    def num_classes(self):
        return len(self.names)

    # public API (same as ShapeSampler)
    def sample_batch(self, B, g=None, augment=False, **aug):
        """B random train shapes (uniform over shapes), 2048 random points of each. Augmentation kwargs are ignored."""
        i = torch.randint(0, len(self.train_x), (B,), generator=g, device=self.device)
        pick = torch.rand(B, self.P, generator=g, device=self.device).argsort(1)[:, :self.n]
        x = self.train_x[i].gather(1, pick.unsqueeze(-1).expand(-1, -1, 3))
        return x, self.train_y[i]

    def fixed_set(self, per_class=1, seed=0, augment=False, split=None, **aug):
        """Deterministic set: `per_class` shapes of every category from `split`, always their FIRST n points. 
        """
        x, y = self._load(split or self.eval_split)
        g = torch.Generator()
        g.manual_seed(seed)
        sel = []
        for c in range(self.num_classes):
            idx = (y == c).nonzero(as_tuple=True)[0].cpu()
            if per_class > 0:
                idx = idx[torch.randperm(len(idx), generator=g)[:per_class]]
            sel.append(idx)
        sel = torch.cat(sel).to(self.device)
        return x[sel, :self.n], y[sel]


def save_stats(path, sampler):
    with open(path, "w") as f:
        json.dump(sampler.stats, f)