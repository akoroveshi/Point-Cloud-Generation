"""Plot helpers for point sets """
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _ax(ax, pts, title=None, lim=1.6, s=3):
    p = pts.detach().cpu().numpy()
    if p.shape[1] == 3:
        # ShapeNet models are y-up: (x, z) on the floor and y vertical
        ax.scatter(p[:, 0], p[:, 2], p[:, 1], s=s * 0.6, depthshade=False)
        ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(-1.1, 1.1)
        ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.view_init(elev=20, azim=-60); ax.set_axis_off()
    else:
        ax.scatter(p[:, 0], p[:, 1], s=s)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def _grid(rows, cols, w, h, d3):
    kw = {"subplot_kw": {"projection": "3d"}} if d3 else {}
    return plt.subplots(rows, cols, figsize=(w, h), squeeze=False, **kw)


def save_pair_grid(path, ref, gen, names=None, labels=None, lim=1.6):
    """top row: reference sets, bottom row: generated sets."""
    K = len(ref)
    fig, axes = _grid(2, K, 2 * K, 4.2, ref.shape[-1] == 3)
    for i in range(K):
        t = names[int(labels[i])] if names is not None else None
        _ax(axes[0, i], ref[i], t, lim); _ax(axes[1, i], gen[i], None, lim)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def save_class_grid(path, clouds, names, lim=1.6):
    """clouds: (C, k, N, D); one row per class, k samples per row"""
    C, k = clouds.shape[:2]
    fig, axes = _grid(C, k, 1.8 * k, 1.8 * C, clouds.shape[-1] == 3)
    for c in range(C):
        for j in range(k):
            _ax(axes[c, j], clouds[c, j], names[c] if j == 0 else None, lim, s=2)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)