"""Flow matching on point clouds: 2D toy shapes (default) or 3D ShapeNet (--dataset shapenet).

  # 1) pipeline check with the per-point MLP, one fixed clean cloud per shape (no augmentation)
  python train.py --model mlp --overfit 4 --pred x --steps 3000 --out runs/mlp_overfit
  
  # 2) the same with the point DiT
  python train.py --model dit --overfit 8 --pred x --steps 3000 --out runs/dit_overfit
  
  # 3) PTv3: base (no conditioning inside the blocks) and with DiT-style adaLN-Zero conditioning
  python train.py --model ptv3     --overfit 8 --pred x --steps 3000 --out runs/ptv3_overfit
  python train.py --model ptv3_dit --overfit 8 --pred x --steps 3000 --out runs/ptv3_dit_overfit
  
  # 4) baseline: point DiT on the full augmented toy distribution
  python train.py --model dit --pred x --steps 30000 --out runs/dit_x
  
  # 5) 3D: ShapeNet airplane/chair/car, 2048 points (data made by prepare_shapenet.py), final 2D model: PTv3 + adaLN-Zero, v
  python train.py --dataset shapenet --data_root data/shapenet --model ptv3_dit --pred v --bs 32 --out runs/sn_ptv3_dit_v
"""
import argparse
import copy
import os
import time

import torch

from pcfm.data import DEFAULT_CATEGORIES, DEFAULT_SHAPES, SHAPES, SYNSETS, aug_kwargs, build_sampler
from pcfm.flow_matching import fm_loss, sample
from pcfm.metrics import chamfer, nn_chamfer
from pcfm.models import MODEL_CHOICES, build_model
from pcfm.viz import save_class_grid, save_pair_grid


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, p in zip(ema.parameters(), model.parameters()):
        pe.lerp_(p, 1 - decay)


def main():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--dataset", default="shapes", choices=["shapes", "shapenet"])
    ap.add_argument("--data_root", default="data/shapenet", help="shapenet: folder made by prepare_shapenet.py")
    ap.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES, help=f"shapenet: choose from {sorted(SYNSETS)}")
    ap.add_argument("--norm", default="unit_ball", choices=["unit_ball", "std"], help="shapenet normalisation (see pcfm/data/shapenet.py)")
    ap.add_argument("--eval_split", default="val", choices=["val", "test"], help="shapenet: split used as reference set")
    ap.add_argument("--shapes", nargs="+", default=DEFAULT_SHAPES, help=f"choose from {sorted(SHAPES)}")
    ap.add_argument("--n_points", type=int, default=None, help="default: 256 (shapes), 2048 (shapenet)")
    ap.add_argument("--mode", default="outline", choices=["outline", "filled"])
    ap.add_argument("--no_rot", action="store_true", help="disable random rotation")
    ap.add_argument("--scale_min", type=float, default=0.6)
    ap.add_argument("--scale_max", type=float, default=1.0)
    ap.add_argument("--trans", type=float, default=0.3, help="max random translation per axis")
    ap.add_argument("--jitter", type=float, default=0.01, help="std of per-point Gaussian noise")
    # model
    ap.add_argument("--model", default="dit", choices=MODEL_CHOICES)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--fourier", type=int, default=8, help="number of Fourier frequencies for coordinates")
    ap.add_argument("--patch", type=int, default=None, help="ptv3: points per attention patch (default: 64 shapes, 256 shapenet)")
    ap.add_argument("--grid_res", type=int, default=None, help="ptv3: xCPE grid resolution at the first stage (default: 32 for 2D, 16 for 3D)")
    # flow matching
    ap.add_argument("--pred", default="x", choices=["x", "eps", "v"])
    ap.add_argument("--loss_space", default="v", choices=["v", "native"])
    ap.add_argument("--t_dist", default="uniform", choices=["uniform", "logit_normal"])
    ap.add_argument("--t_mean", type=float, default=0.0)
    ap.add_argument("--t_std", type=float, default=1.0)
    # training
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--p_drop", type=float, default=0.1, help="label dropout for CFG")
    ap.add_argument("--overfit", type=int, default=0, help="if >0: only the first N shapes, one fixed clean cloud each")
    ap.add_argument("--val_every", type=int, default=1000)
    ap.add_argument("--val_per_class", type=int, default=64)
    ap.add_argument("--sample_every", type=int, default=1000)
    ap.add_argument("--sample_steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--ckpt_every", type=int, default=5000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default="runs/points")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    three_d = args.dataset == "shapenet"
    args.n_points = args.n_points or (2048 if three_d else 256)
    args.patch = args.patch or (256 if three_d else 64)
    args.grid_res = args.grid_res or (16 if three_d else 32)
    args.in_ch = 3 if three_d else 2
    torch.manual_seed(0)
    os.makedirs(args.out, exist_ok=True)
    dev, overfit = args.device, args.overfit > 0
    lr = args.lr or (3e-4 if overfit else 1e-4)
    ema_decay = args.ema or (0.99 if overfit else 0.999)
    p_drop = 0.0 if (overfit and args.cfg == 1.0) else args.p_drop
    aug = aug_kwargs(args)

    if three_d:
        args.categories = args.categories[:args.overfit] if overfit else args.categories
    names_arg = (args.categories if three_d else args.shapes)
    sampler = build_sampler(args, dev, names_arg[:args.overfit] if overfit else names_arg)
    if three_d:
        args.norm_stats = sampler.stats        # saved in the checkpoints
    C, names = sampler.num_classes, sampler.names
    g = torch.Generator(device=dev)
    g.manual_seed(0)  # generator for the training data

    if overfit:
        Xo, Yo = sampler.fixed_set(1, seed=0, augment=False)
        print(f"[overfit] {C} fixed clean clouds: {names}")
        if three_d:     
            floor = float("nan")
        else:
            Xf, _ = sampler.fixed_set(1, seed=1, augment=False)
            floor = chamfer(Xo, Xf).mean().item()
            print(f"[overfit] Chamfer floor (independent resample of the same shapes) = {floor:.5f}")
    else:
        Xv, Yv = sampler.fixed_set(args.val_per_class, seed=1234, augment=True, split="val", **aug)
        Xr, Yr = sampler.fixed_set(6, seed=999, augment=True, split="test", **aug)
        floor = nn_chamfer(Xr, Yr, Xv, Yv).mean().item()
        print(f"[data] {C} shapes: {names} | val set: {len(Xv)} clouds")
        print(f"[data] nearest-val Chamfer of REAL clouds (reference floor) = {floor:.5f}")

    model = build_model(args.model, C, args.dim, args.depth, args.heads, args.fourier, args.patch, args.grid_res, in_ch=args.in_ch).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start = ck["step"]
        print(f"resumed from {args.resume} at step {start}")
    print(f"{args.model}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | pred={args.pred} "
          f"loss_space={args.loss_space} lr={lr} ema={ema_decay} | {args.n_points} points, "
          f"{args.dataset}{'' if three_d else ', mode=' + args.mode}")

    @torch.no_grad()
    def val_loss():
        devices = [torch.device(dev).index or 0] if dev.startswith("cuda") else []
        tot = 0.0
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(0)  # fixed t / noise -> comparable across steps
            for i in range(0, len(Xv), 256):
                tot += fm_loss(ema, Xv[i:i + 256], Yv[i:i + 256], C, args.pred, args.loss_space, 0.0,
                               args.t_dist, args.t_mean, args.t_std).item() * len(Xv[i:i + 256])
        return tot / len(Xv)

    def do_sample(step):
        path = f"{args.out}/sample_{step:06d}.png"
        if overfit:
            gen = sample(ema, Yo, C, args.pred, Xo.shape, steps=args.sample_steps, cfg=args.cfg, device=dev)
            cd = chamfer(gen, Xo)
            print(f"  [sample @ {step}] Chamfer(sample, training cloud): mean {cd.mean():.5f} "
                  f"worst {cd.max():.5f} (floor {floor:.5f})")
            save_pair_grid(path, Xo, gen, names, Yo)
        else:
            k = 6
            y = torch.arange(C, device=dev).repeat_interleave(k)
            gen = sample(ema, y, C, args.pred, (len(y), args.n_points, args.in_ch), steps=args.sample_steps,
                         cfg=args.cfg, device=dev)
            print(f"  [sample @ {step}] mean Chamfer to nearest val cloud of the same class = "
                  f"{nn_chamfer(gen, y, Xv, Yv).mean():.5f} (real-cloud floor {floor:.5f})")
            save_class_grid(path, gen.view(C, k, args.n_points, args.in_ch).cpu(), names)

    def save_ckpt(step):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                    "args": vars(args), "shapes": names}, f"{args.out}/ckpt.pt")

    model.train()
    t0 = time.time()
    for step in range(start + 1, args.steps + 1):
        x, y = (Xo, Yo) if overfit else sampler.sample_batch(args.bs, g, augment=True, **aug)
        loss = fm_loss(model, x, y, C, args.pred, args.loss_space, p_drop, args.t_dist, args.t_mean, args.t_std)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ema_update(ema, model, ema_decay)

        if step % args.log_every == 0:
            print(f"step {step:7d} | loss {loss.item():.4f} | {(time.time() - t0) / (step - start) * 1000:.0f} ms/it")
        if not overfit and step % args.val_every == 0:
            print(f"  [val @ {step}] EMA flow-matching loss on {len(Xv)} val clouds = {val_loss():.4f}")
        if step % args.sample_every == 0 or step == args.steps:
            do_sample(step)
        if step % args.ckpt_every == 0:
            save_ckpt(step)
    save_ckpt(args.steps)


if __name__ == "__main__":
    main()