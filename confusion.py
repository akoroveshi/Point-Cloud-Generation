"""Confusion matrix of generated shapes, judged by a classifier trained on real (augmented) clouds.

The classifier is trained once and saved to $RUNS/classifier.pt.
Rows of the matrix = requested class, columns = class the classifier sees.
"""
import argparse
import os

import torch

from pcfm.classifier import load_or_train, predict
from pcfm.data import aug_kwargs
from pcfm.evalutil import (confusion_matrix, default_clf_path, format_confusion, generate, load_run, save_confusion_png, top_confusions)


def describe(title, m, names, extra=""):
    acc = m.diag().sum().item() / m.sum().item()
    lines = [f"{title}: classifier accuracy {acc:.4f}{extra}", format_confusion(m, names)]
    tc = top_confusions(m, names)
    if tc:
        lines.append("most frequent mix-ups: " + ", ".join(f"{a}->{b} ({n})" for n, a, b in tc))
    return "\n".join(lines), acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--n_per_class", type=int, default=128)
    ap.add_argument("--steps", type=int, default=50, help="Heun steps")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, default=5, help="number of noise seeds for the generated clouds")
    ap.add_argument("--clf", default=default_clf_path(), help="classifier file (trained if missing)")
    ap.add_argument("--clf_steps", type=int, default=4000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    model, sampler, a = load_run(args.ckpt[0], dev)
    names, C, aug = sampler.names, sampler.num_classes, aug_kwargs(a)
    clf = load_or_train(args.clf, sampler, aug, dev, args.clf_steps)

    # classifier on real clouds (fresh seed, not used for training or for the reference sets)
    xr, yr = sampler.fixed_set(args.n_per_class, seed=777, augment=True, split="test", **aug)
    print("\n" + describe("real clouds", confusion_matrix(predict(clf, xr), yr, C), names)[0])

    y = torch.arange(C, device=dev).repeat_interleave(args.n_per_class)
    for k, path in enumerate(args.ckpt):
        if k > 0:
            model, _, a = load_run(path, dev)
        print(f"\n===== {path}  ({a['model']}, pred={a['pred']}, cfg={args.cfg}, {args.seeds} noise seeds) =====")
        msum, accs = torch.zeros(C, C, dtype=torch.long), []
        for s in range(args.seeds):
            m = confusion_matrix(predict(clf, generate(model, a, C, y, args.steps, args.cfg, s, device=dev)), y, C)
            msum += m
            accs.append(m.diag().sum().item() / m.sum().item())
            print(f"  noise seed {s + 1}/{args.seeds}: classifier accuracy {accs[-1]:.4f}", flush=True)
        t = torch.tensor(accs)
        std = t.std(unbiased=True).item() if len(accs) > 1 else 0.0
        extra = f"  (mean of {args.seeds} seeds: {t.mean():.4f} +- {std:.4f}; matrix = counts summed over seeds)"
        text, _ = describe("generated clouds", msum, names, extra)
        print("\n" + text)
        base = os.path.splitext(path)[0]
        with open(base + "_confusion.txt", "w") as f:
            f.write(text + "\n")
        save_confusion_png(base + "_confusion.png", msum, names,
                           f"{a['model']} {a['pred']}  acc {t.mean():.3f} +- {std:.3f} ({args.seeds} seeds)")
        print(f"saved {base}_confusion.txt and _confusion.png")


if __name__ == "__main__":
    main()