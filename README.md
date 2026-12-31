## DiT architecture
![DiT architecture](runs/visual/dit.png)

## PTv3 simple architecture
![PTv3 architecture](runs/visual/ptv3.png)

## PTv3 + DiT architecture combined
![PTv3 + DiT architecture](runs/visual/ptv3_dit.png)

Status: Small fake 3D ShapeNet dataset attempt.

## Layout
```
train.py  evaluate.py        # training / metrics of a checkpoint
confusion.py  cfg_sweep.py   # classifier confusion matrix / guidance sweep
prepare_shapenet.py          # ShapeNet -> <category>_<split>.npy files
pcfm/
  flow.py                    # flow-matching loss, x/ε/v conversions, Heun sampler
  metrics.py                 # Chamfer, EMD, MMD-CD, COV-CD, 1-NNA, class accuracy
  data/                      # shapes.py (2D toy shapes), shapenet.py (3D)
  models/                    # dit.py, ptv3.py, ptv3_dit.py, mlp.py, layers.py
tests/                       # model and data checks
docs/                        # MODELS.md, SETTINGS.md, SHAPENET_3D.md
```

## Run
```bash
pip install -r requirements.txt && export RUNS=/path/for/outputs
python -m tests.test_models                                   # sanity checks

# 2D toy shapes
python train.py --model ptv3_dit --pred v --steps 30000 --out $RUNS/ptv3_dit_v
python evaluate.py --ckpt $RUNS/ptv3_dit_v/ckpt.pt --n_per_class 128

# 3D ShapeNet (see docs/SHAPENET_3D.md)
python prepare_shapenet.py --from pc15k --src data/ShapeNetCore.v2.PC15k --dst data/shapenet
python train.py --dataset shapenet --data_root data/shapenet --model ptv3_dit --pred v --bs 32 --out $RUNS/sn_ptv3_dit_v
```
`--pred` is `x`, `v` or `eps`. Always pass `--out`.

## Metrics (`evaluate.py`)
- **MMD-CD** (lower is better): average distance from each real cloud to its closest generated cloud.
- **COV-CD** (higher is better): share of real clouds that are the closest match of some generated cloud.
- **1-NNA** (0.5 is ideal): how well a nearest-neighbour rule separates real from generated clouds.
- **Classifier accuracy** (higher is better): a small classifier checks that the generated shape matches the requested class.
- Every metric is shown next to "real vs real", the best a perfect generator can reach.
