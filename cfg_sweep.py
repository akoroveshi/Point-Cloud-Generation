"""Classifier-free guidance sweep

Guidance: v = v_uncond + cfg * (v_cond - v_uncond)   (cfg = 1.0 -> no guidance)

Every cfg value uses the same noise seed, so image k of every grid is the same initial noise, so differences between grids
are caused by the guidance only. Prints a table (cfg_sweep.csv) with the evaluate.py metrics, the classifier
accuracy and the number of mix-ups. 
"""
import argparse
import csv
import os
import torch
import numpy as np

from pcfm.classifier import load_or_train, predict
from pcfm.data import aug_kwargs
from pcfm.evalutil import confusion_matrix, default_clf_path, generate, load_run, top_confusions
from pcfm.metrics import class_accuracy, distribution_metrics, nn_chamfer
from pcfm.viz import save_class_grid

METRICS = ["MMD-CD", "COV-CD", "1-NNA", "NN-Chamfer", "NN-class-acc", "clf-acc", "mix-ups"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cfg", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    ap.add_argument("--n_per_class", type=int, default=128)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3, help="noise seeds per cfg value (mean +- std)")
    ap.add_argument("--clf", default=default_clf_path())
    ap.add_argument("--clf_steps", type=int, default=4000)
    ap.add_argument("--uncond", action="store_true", help="also sample with the null class")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), "cfg_sweep")
    os.makedirs(out, exist_ok=True)

    model, sampler, a = load_run(args.ckpt, dev)
    names, C, aug, n = sampler.names, sampler.num_classes, aug_kwargs(a), args.n_per_class
    print(f"loaded {args.ckpt}: {a['model']}, pred={a['pred']}, trained with p_drop={a.get('p_drop')}")
    clf = load_or_train(args.clf, sampler, aug, dev, args.clf_steps)

    ref, ry = sampler.fixed_set(n, seed=1234, augment=True, split="val", **aug)
    real2, ry2 = sampler.fixed_set(n, seed=999, augment=True, split="test", **aug)
    y = torch.arange(C, device=dev).repeat_interleave(n)

    mr, _ = distribution_metrics(real2, ry2, ref, ry, C)
    real_clf = (predict(clf, real2) == ry2).float().mean().item()
    real = np.array([float(mr["mmd_cd"]), float(mr["cov_cd"]), float(mr["nna"]),
                     nn_chamfer(real2, ry2, ref, ry).mean().item(), float(class_accuracy(real2, ry2, ref, ry)),
                     real_clf, (1 - real_clf) * len(real2)])
    results = []                                            # (cfg, mean (7,), std (7,))
    for cfg in args.cfg:
        vals, msum = [], torch.zeros(C, C, dtype=torch.long)
        for s in range(args.seeds):
            gen = generate(model, a, C, y, args.steps, cfg, s, device=dev)
            mg, _ = distribution_metrics(gen, y, ref, ry, C)
            m = confusion_matrix(predict(clf, gen), y, C)
            msum += m
            vals.append([float(mg["mmd_cd"]), float(mg["cov_cd"]), float(mg["nna"]),
                         nn_chamfer(gen, y, ref, ry).mean().item(), float(class_accuracy(gen, y, ref, ry)),
                         m.diag().sum().item() / m.sum().item(), float(m.sum().item() - m.diag().sum().item())])
            if s == 0:
                save_class_grid(os.path.join(out, f"cfg_{cfg:g}.png"), gen.view(C, n, -1, a.get('in_ch', 2))[:, :6].cpu(), names)
            print(f"  cfg {cfg:g}: noise seed {s + 1}/{args.seeds} done", flush=True)
        V = np.array(vals)
        results.append((cfg, V.mean(0), V.std(0, ddof=1) if args.seeds > 1 else np.zeros(len(METRICS))))
        tc = ", ".join(f"{p}->{q} ({c})" for c, p, q in top_confusions(msum, names, 3))
        print(f"cfg {cfg:g}: top mix-ups (summed over seeds): {tc}", flush=True)

    def cell(i, mean, std):
        return f"{mean:7.1f}+-{std:4.1f}" if i == 6 else f"{mean:.4f}+-{std:.4f}"
    lines = [f"{n} clouds per class, {args.steps} Heun steps, {args.seeds} noise seeds per cfg (same seeds for every cfg), mean +- std",
             f"{'cfg':>6s} " + " ".join(f"{m:>15s}" for m in METRICS)]
    lines.append(f"{'real':>6s} " + " ".join(f"{cell(i, real[i], 0.0):>15s}" for i in range(len(METRICS))))
    for cfg, mean, std in results:
        lines.append(f"{cfg:6g} " + " ".join(f"{cell(i, mean[i], std[i]):>15s}" for i in range(len(METRICS))))
    lines.append("real = a second set of real clouds (best possible values); mix-ups = generated clouds (out of "
                 f"{len(y)}) that the classifier assigns to another class")
    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out, "cfg_sweep.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out, "cfg_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cfg"] + [f"{m}_{k}" for m in METRICS for k in ("mean", "std")])
        w.writerow(["real"] + [v for x in real for v in (x, 0.0)])
        for cfg, mean, std in results:
            w.writerow([cfg] + [v for k in range(len(METRICS)) for v in (mean[k], std[k])])

    if args.uncond:
        yu = torch.full((C * 6,), C, dtype=torch.long, device=dev)
        gu = generate(model, a, C, yu, args.steps, 1.0, 0, device=dev)
        hist = torch.bincount(predict(clf, gu).cpu(), minlength=C).tolist()
        msg = f"unconditional samples (null class, {C * 6} clouds), classifier votes: " + ", ".join(f"{nm} {h}" for nm, h in zip(names, hist))
        print("\n" + msg)
        with open(os.path.join(out, "cfg_sweep.txt"), "a") as f:
            f.write("\n" + msg + "\n")
        save_class_grid(os.path.join(out, "uncond.png"), gu.view(C, 6, -1, a.get('in_ch', 2)).cpu(), ["uncond"] * C)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()