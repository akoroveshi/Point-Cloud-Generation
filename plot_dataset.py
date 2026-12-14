"""Figures that describe the training data: a grid with one random augmentation per cell, the 8 classes with
several augmented samples overlaid, and the augmentation steps."""

import argparse
import os
import sys
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import torch
except ImportError:
    torch = None
    sys.modules["torch"] = types.ModuleType("torch")
from pcfm.data.shapes import DEFAULT_SHAPES, SHAPES, ShapeSampler, normalize 

N = 256
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
INK, SUB = "#191919", "#666666"
SCALE, TRANS, JIT = (0.6, 1.0), 0.3, 0.01

def _canonical_np(name, rng):
    v = normalize(SHAPES[name]())
    a, b = v, np.roll(v, -1, 0)
    ln = np.linalg.norm(b - a, axis=1)
    cum = np.cumsum(ln)
    u = rng.random(N) * cum[-1]
    seg = np.minimum(np.searchsorted(cum, u), len(ln) - 1)
    t = ((u - (cum[seg] - ln[seg])) / ln[seg])[:, None]
    return a[seg] + t * (b[seg] - a[seg])


def stages(name, seed):
    """one sample of class `name` in 4 stages: canonical, +rotation, +scale, +translation and jitter (same random numbers)."""
    if torch is not None:
        sp = ShapeSampler([name], N)
        g = torch.Generator().manual_seed(seed)
        x = sp.canonical(torch.zeros(1, dtype=torch.long), g)
        out = [x]
        for kw in (dict(rot=True, scale=(1, 1), trans=0, jitter=0), dict(rot=True, scale=SCALE, trans=0, jitter=0),
                   dict(rot=True, scale=SCALE, trans=TRANS, jitter=JIT)):
            g2 = torch.Generator().manual_seed(seed + 1)
            out.append(sp.augment(x, g2, **kw))
        return [o[0].numpy() for o in out]
    rng = np.random.default_rng(seed)
    x = _canonical_np(name, rng)
    th, sc = rng.random() * 2 * np.pi, SCALE[0] + (SCALE[1] - SCALE[0]) * rng.random()
    tr, jit = (rng.random(2) * 2 - 1) * TRANS, rng.normal(size=x.shape) * JIT
    R = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    r = x @ R
    return [x, r, r * sc, r * sc + tr + jit]


def augmented(name, k, seed):
    return [stages(name, seed * 1000 + i)[3] for i in range(k)]

def frame(ax, lim=1.45):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c9c9c9")


def class_grid(path, rows, cols, size, k=3):
    fig, axs = plt.subplots(rows, cols, figsize=size, dpi=200)
    for ax, name in zip(axs.ravel(), DEFAULT_SHAPES):
        frame(ax)
        for i, p in enumerate(augmented(name, k, seed=1)):
            ax.scatter(p[:, 0], p[:, 1], s=1.6, color=COLORS[i % len(COLORS)], alpha=.9, linewidths=0)
        ax.set_title(name, fontsize=11, color=INK, pad=3)
    fig.tight_layout(pad=.6)
    fig.savefig(path)
    plt.close(fig)


def class_rows(path, cols=6, size=(4.6, 6.4)):
    """One row per class, every cell is one sample with its own random augmentation"""
    fig, axs = plt.subplots(len(DEFAULT_SHAPES), cols, figsize=size, dpi=200)
    for r, name in enumerate(DEFAULT_SHAPES):
        for c, p in enumerate(augmented(name, cols, seed=10 + r)):
            ax = axs[r, c]
            frame(ax)
            ax.scatter(p[:, 0], p[:, 1], s=1.3, color=COLORS[0], linewidths=0)
            if c == 0:
                ax.set_title(name, fontsize=7, color=INK, loc="left", pad=2)
    fig.subplots_adjust(left=.02, right=.98, top=.97, bottom=.01, wspace=.08, hspace=.38)
    fig.savefig(path)
    plt.close(fig)


def slide_grid(path, cols=6, cell=0.95, seed=1):
    """One row per class, one framed cell per sample. Every cell has its own random augmentation"""
    rows = len(DEFAULT_SHAPES)
    fig, axs = plt.subplots(rows, cols, figsize=(cols * cell, rows * cell + 0.1), dpi=200)
    for r, name in enumerate(DEFAULT_SHAPES):
        for c, p in enumerate(augmented(name, cols, seed)):
            ax = axs[r, c]
            frame(ax)
            ax.scatter(p[:, 0], p[:, 1], s=1.3, color=COLORS[0], linewidths=0)
            if c == 0:
                ax.set_title(name, fontsize=8, color=INK, loc="left", pad=2)
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.97, wspace=.08, hspace=.35)
    fig.savefig(path)
    plt.close(fig)


def augmentation_strip(path, name="star", seed=3):
    st = stages(name, seed)
    titles = ["1  shape", "2  + rotation", "3  + scale", "4  + translation, jitter"]
    notes = ["256 points on the outline", "random angle 0–360°", "random factor 0.6–1.0", "shift ±0.3, noise 0.01"]
    fig, axs = plt.subplots(1, 4, figsize=(10, 3.0), dpi=200)
    for i, ax in enumerate(axs):
        frame(ax)
        ax.scatter(st[0][:, 0], st[0][:, 1], s=1.4, color="#cfcfcf", linewidths=0)  # the un-augmented shape as reference
        ax.scatter(st[i][:, 0], st[i][:, 1], s=2.2, color=COLORS[0], linewidths=0)
        ax.set_title(titles[i], fontsize=12, color=INK, pad=4)
        ax.set_xlabel(notes[i], fontsize=10, color=SUB, labelpad=3)
    fig.tight_layout(pad=.7)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset_figs")
    ap.add_argument("--cols", type=int, default=6, help="samples per class in the slide-style grid")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    slide_grid(os.path.join(a.out, "dataset_grid.png"), cols=a.cols)
    class_grid(os.path.join(a.out, "dataset_classes_portrait.png"), 4, 2, (4.0, 8.0))
    class_grid(os.path.join(a.out, "dataset_classes_wide.png"), 2, 4, (9.0, 4.9))
    class_rows(os.path.join(a.out, "dataset_rows.png"))
    augmentation_strip(os.path.join(a.out, "dataset_augmentation.png"))
    print("saved to", a.out, "(real sampler)" if torch is not None else "(numpy copy of the sampler)")