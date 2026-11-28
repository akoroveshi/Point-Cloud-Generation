## DiT architecture
![DiT architecture](runs/visual/dit.png)

## PTv3 simple architecture
![PTv3 architecture](runs/visual/ptv3.png)

## PTv3 + DiT architecture combined
![PTv3 + DiT architecture](runs/visual/ptv3_dit.png)

## Model settings (30k comparison runs)
- Data: 8 shapes (triangle, square, rectangle, pentagon, hexagon, circle, star, cross), 256 points on the outline, generated on the fly. Augmentation: full rotation (0–360°), scale 0.6–1.0, translation ±0.3, jitter 0.01.
- Flow matching: z = t·x + (1−t)·eps with t uniform, loss in velocity space for x, v and eps, clamp 0.05, label dropout 0.1.
- Optimisation: AdamW, lr 1e-4 with no schedule, weight decay 0, batch 128, gradient clipping 1.0, EMA 0.999 (EMA weights are used for sampling), 30k steps, seed 0.
- Models: DiT with --dim 320 --heads 5 --depth 8 (15.2M parameters). PTv3 with --patch 256 (about 10M parameters, which I haven't counted). PTv3+DiT with --patch 256 (15.09M parameters).
- Sampling and evaluation: Heun with 50 steps (last step Euler), EMA weights, no guidance (cfg 1.0), 128 clouds per class (1024 in total), 5 noise seeds reported as mean ± std.
