"""Turn ShapeNet into the files the training code reads:  <dst>/<category>_<split>.npy  (float32, (M, P, 3))"""
import argparse
import hashlib
import os

import numpy as np

from pcfm.data.shapenet import DEFAULT_CATEGORIES, SPLITS, SYNSETS, split_path


def write_split(path, files, load, points):
    """stack load(file)[:points] for all files into one .npy (written shape by shape)"""
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(files), points, 3))
    for i, f in enumerate(files):
        arr[i] = load(f)
    arr.flush()
    with open(path[:-4] + "_ids.txt", "w") as fh:
        fh.write("\n".join(os.path.basename(os.path.dirname(f)) if f.endswith(".obj") else os.path.splitext(os.path.basename(f))[0]
                           for f in files))


def from_pc15k(src, dst, categories, points):
    for c in categories:
        for split in SPLITS:
            d = os.path.join(src, SYNSETS[c], split)
            files = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".npy"))

            def load(f):
                a = np.load(f)
                if a.shape[0] < points or a.shape[1] != 3:
                    raise ValueError(f"{f}: expected at least ({points}, 3), got {a.shape}")
                return a[:points]
            write_split(split_path(dst, c, split), files, load, points)
            print(f"{c:10s} {split:5s} {len(files):5d} shapes  ->  {split_path(dst, c, split)}")


def _sample_mesh(args):
    path, points, seed = args
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, points, seed=np.random.default_rng(seed))
    return pts.astype(np.float32)


def split_of(model_id):
    """fixed pseudo-random 70/10/20 split from the model id"""
    u = int(hashlib.md5(model_id.encode()).hexdigest(), 16) % 1000 / 1000
    return "train" if u < 0.7 else "val" if u < 0.8 else "test"


def from_mesh(src, dst, categories, points, workers):
    from concurrent.futures import ProcessPoolExecutor
    for c in categories:
        root = os.path.join(src, SYNSETS[c])
        ids = sorted(m for m in os.listdir(root) if os.path.exists(os.path.join(root, m, "models", "model_normalized.obj")))
        for split in SPLITS:
            sel = [m for m in ids if split_of(m) == split]
            files = [os.path.join(root, m, "models", "model_normalized.obj") for m in sel]
            seed = {m: int(hashlib.md5(m.encode()).hexdigest()[:8], 16) for m in sel}
            jobs = [(f, points, seed[m]) for f, m in zip(files, sel)]
            arr = np.lib.format.open_memmap(split_path(dst, c, split), mode="w+", dtype=np.float32, shape=(len(jobs), points, 3))
            with ProcessPoolExecutor(workers) as ex:
                for i, pts in enumerate(ex.map(_sample_mesh, jobs, chunksize=8)):
                    arr[i] = pts
            arr.flush()
            with open(split_path(dst, c, split)[:-4] + "_ids.txt", "w") as fh:
                fh.write("\n".join(sel))
            print(f"{c:10s} {split:5s} {len(jobs):5d} shapes  ->  {split_path(dst, c, split)}")


def check(dst, categories):
    for c in categories:
        for split in SPLITS:
            p = split_path(dst, c, split)
            if not os.path.exists(p):
                print(f"{c:10s} {split:5s} MISSING {p}")
                continue
            a = np.load(p, mmap_mode="r")
            x = np.asarray(a[:64], dtype=np.float64).reshape(-1, 3)
            print(f"{c:10s} {split:5s} shape {a.shape}  dtype {a.dtype}  first-64-shapes: mean {np.round(x.mean(0), 3).tolist()} "
                  f"max|x| {np.abs(x).max():.3f}  finite {np.isfinite(x).all()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="source", choices=["pc15k", "mesh"])
    ap.add_argument("--src")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES, help=f"choose from {sorted(SYNSETS)}")
    ap.add_argument("--points", type=int, default=15000, help="points kept per shape (pc15k: at most 15000)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="only print what is in --dst")
    a = ap.parse_args()
    os.makedirs(a.dst, exist_ok=True)
    if a.check:
        return check(a.dst, a.categories)
    if not (a.source and a.src):
        ap.error("--from and --src are required (or use --check)")
    (from_pc15k(a.src, a.dst, a.categories, a.points) if a.source == "pc15k"
     else from_mesh(a.src, a.dst, a.categories, a.points, a.workers))
    check(a.dst, a.categories)


if __name__ == "__main__":
    main()