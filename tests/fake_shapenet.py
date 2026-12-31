"""Writes a tiny fake 'ShapeNetCore.v2.PC15k' (ellipsoids, boxes, cylinders) to test the 3D pipeline without the real data"""
import os
import sys

import numpy as np

from pcfm.data.shapenet import SYNSETS


def blob(kind, rng, P):
    d = rng.normal(size=(P, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    if kind == "airplane":      # flat wide ellipsoid
        s = np.array([1.0, 0.12, 0.35]) * rng.uniform(0.8, 1.2, 3)
        return d * s
    if kind == "chair":         # box surface
        b = rng.uniform(-1, 1, (P, 3)); ax = rng.integers(0, 3, P); b[np.arange(P), ax] = rng.choice([-1, 1], P)
        return b * np.array([0.5, 0.6, 0.5]) * rng.uniform(0.8, 1.2, 3)
    th = rng.uniform(0, 2 * np.pi, P); h = rng.uniform(-1, 1, P)      # long cylinder
    return np.stack([np.cos(th) * 0.4, h * 0.9, np.sin(th) * 0.4], 1) * rng.uniform(0.8, 1.2, 3)


def make(root, sizes=(("train", 24), ("val", 8), ("test", 8)), P=3000, seed=0):
    rng = np.random.default_rng(seed)
    for cat in ("airplane", "chair", "car"):
        for split, n in sizes:
            d = os.path.join(root, SYNSETS[cat], split); os.makedirs(d, exist_ok=True)
            for i in range(n):
                np.save(os.path.join(d, f"{cat}_{split}_{i:03d}.npy"), blob(cat, rng, P).astype(np.float32))


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fake_pc15k")
    print("written")