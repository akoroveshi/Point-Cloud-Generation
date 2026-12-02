# DiT vs PTv3 vs PTv3+DiT — x, v and eps prediction (30k steps)

## Setup

| | DiT | PTv3 (base) | PTv3+DiT (`ptv3_dit`) |
|---|---|---|---|
| Conditioning (time, class) | adaLN-Zero in every block | added once at the input | adaLN-Zero in every block |
| Attention | global (all 256 points) | patch 256 (256 points in total so global) | patch 256 (global)|
| Parameters | 15.2M (dim 320, 5 heads, depth 8) | about 10M | 15.09M |

All runs: 30k steps, batch 128, lr 1e-4, EMA 0.999, 8 default shapes, 256 points, one seed.
Evaluation:
- 128 clouds per class, 50 Heun steps, no guidance (cfg 1.0)
- 5 noise seeds scored by mean ± std
- Classifier accuracy (a small classifier trained on real clouds) for confusion matrix
- Guidance (cfg) sweep
Patch 256 on 256 points -> every PTv3 block attends over the whole cloud.

**Real vs real (best possible score):** MMD-CD 0.0098 · COV-CD 0.5986 · 1-NNA 0.4839 · class acc 0.7402 · NN-Chamfer 0.0098 · NN-EMD 0.1255

## Evaluation results

### x-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0112 ± 0.0002 | **0.5867 ± 0.0095** | **0.5204 ± 0.0077** | 0.6959 ± 0.0094 | 0.0109 ± 0.0003 | **0.1268 ± 0.0007** |
| PTv3 | **0.0104 ± 0.0001** | 0.5820 ± 0.0139 | 0.5309 ± 0.0096 | 0.6918 ± 0.0111 | **0.0102 ± 0.0002** | 0.1282 ± 0.0006 |
| PTv3+DiT | **0.0105 ± 0.0002** | **0.5867 ± 0.0060** | 0.5224 ± 0.0153 | **0.7275 ± 0.0037** | 0.0104 ± 0.0001 | 0.1282 ± 0.0010 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

<p align="center">
  <img src="dit_30k_15kparam_x/ckpt_eval.png" width=45%>
  <    >
  <img src="ptv3_dit_30k_256_x/ckpt_eval.png" width=45%>
</p>

- DiT and PTv3+DiT models lead in different metrics with highest class accuracy strongly achieved by PTv3+DiT.
- DiT overcomes with 1-NNA, which means the generated shaps are more likely to be wrongly mistaken for real ones.

### v-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | **0.0107 ± 0.0001** | **0.5887 ± 0.0186** | **0.5021 ± 0.0129** | **0.7217 ± 0.0111** | 0.0107 ± 0.0002 | **0.1268 ± 0.0009** |
| PTv3 | **0.0107 ± 0.0003** | 0.5850 ± 0.0068 | 0.5181 ± 0.0183 | 0.7135 ± 0.0161 | **0.0106 ± 0.0003** | 0.1274 ± 0.0011 |
| PTv3+DiT | **0.0108 ± 0.0004** | 0.5842 ± 0.0066 | 0.5137 ± 0.0142 | 0.7152 ± 0.0051 | 0.0108 ± 0.0003 | 0.1278 ± 0.0013 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

<p align="center">
  <img src="dit_30k_15kparam_v/ckpt_eval.png" width=45%>
  <    >
  <img src="ptv3_dit_30k_256_v/ckpt_eval.png" width=45%>
</p>

- DiT leads for v prediction. However some of the metric results are closely related to PTv3+DiT due to the fluctuations in standard deviation.

### eps-prediction

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0117 ± 0.0003 | 0.5801 ± 0.0137 | 0.5293 ± 0.0133 | 0.6809 ± 0.0106 | 0.0118 ± 0.0004 | 0.1310 ± 0.0015 |
| PTv3 | 0.0111 ± 0.0002 | 0.5883 ± 0.0105 | 0.5571 ± 0.0033 | 0.6287 ± 0.0207 | 0.0116 ± 0.0001 | 0.1313 ± 0.0009 |
| PTv3+DiT | **0.0108 ± 0.0001** | **0.5998 ± 0.0082** | **0.5147 ± 0.0136** | **0.7105 ± 0.0109** | **0.0107 ± 0.0002** | **0.1284 ± 0.0007** |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

<p align="center">
  <img src="dit_30k_15kparam_eps/ckpt_eval.png" width=45%>
  <     >
  <img src="ptv3_dit_30k_256_eps/ckpt_eval.png" width=45%>
</p>

- PTv3+DiT outperforms every other model in generating by eps prediction
- PTv3 reachest the worst class accuracy and 1-NNA.

### Average over x, v, eps

| Model | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | Class acc ↑ | NN-Chamfer ↓ | NN-EMD ↓ |
|---|---|---|---|---|---|---|
| DiT | 0.0112 | 0.5852 | 0.5173 | 0.6995 | 0.0111 | **0.1282** |
| PTv3 | **0.0107**| 0.5851 | 0.5354 | 0.6780 | **0.0108** | 0.1290 |
| PTv3+DiT | **0.0107** | **0.5902** | **0.5169** | **0.7177** | **0.0106** | **0.1281** |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.7402* | *0.0098* | *0.1255* |

- PTv3 and PTv3+DiT have the same average MMD, DiT is behind.
- PTv3+DiT has the best class accuracy.
- 1-NNA is a tie between DiT and PTv3+DiT, base PTv3 is worst.

### Per-class MMD-CD

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| DiT x | 0.01425 | 0.01093 | 0.01692 | 0.00904 | **0.00802** | **0.00746** | 0.00933 | 0.01329 |
| DiT v | 0.01435 | **0.01047** | **0.01551** | **0.00841** | **0.00798** | **0.00742** | **0.00899** | **0.01241** |
| DiT eps | **0.01399** | 0.01160 | 0.01742 | 0.00973 | 0.00887 | 0.00829 | 0.01010 | 0.01378 |

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| PTv3 x | **0.01301** | **0.01000** | **0.01536** | **0.00820** | **0.00749** | **0.00701** | **0.00873** | 0.01323 |
| PTv3 v | 0.01365 | 0.01057 | 0.01576 | 0.00849 | 0.00768 | 0.00719 | 0.00904 | **0.01303** |
| PTv3 eps | 0.01335 | 0.01097 | 0.01578 | 0.00906 | 0.00811 | 0.00790 | 0.00939 | 0.01452 |

| Run | triangle | square | rectangle | pentagon | hexagon | circle | star | cross |
|---|---|---|---|---|---|---|---|---|
| PTv3+DiT x | **0.01318** | **0.01018** | 0.01662 | **0.00840** | **0.00782** | **0.00702** | **0.00865** | **0.01240** |
| PTv3+DiT v | 0.01460 | 0.01026 | 0.01591 | 0.00875 | **0.00788** | 0.00728 | **0.00868** | 0.01265 |
| PTv3+DiT eps | 0.01378 | 0.01042 | **0.01545** | 0.00888 | 0.00820 | 0.00754 | 0.00874 | 0.01312 |

- Rectangle, triangle and cross have the highest MMD in every run, this may partly reflect how hard each shape is to match.
- Circle, hexagon, pentagon and star the lowest.
- For each model the following are observed:
  1. Among DiT: v-prediction achievest the best MMD scored accross all except trangle
  2. Among PTv3: x-prediction leads on almost all shapes apart from cross
  3. Among PTv3+DiT: Results vary more, x-prediction generally best apart from rectabgle

- Which model reflects shapes best?
  1. Triangle, square, rectangle, pentagon, hexagon -> PTv3 x
  2. Circle -> PTv3 x, PTv3+DiT x
  3. Star -> PTv3+DiT x,v
  4. Cross -> DiT v, PTv3+DiT x

## Confusion matrix (classifier accuracy)

- A small classifier was trained once on augmented real clouds. It gets 1.0 on real clouds, and replaces the nearest-reference class accuracy, which has a ceiling of only 0.74 even for real clouds.
- Each run 128 clouds per class × 5 noise seeds.
- The matrix has the requested class in rows and the predicted class in columns.
- Counts summed over the seeds (each class: 640 clouds).

| Model | x | v | eps |
|---|---|---|---|
| DiT | 0.9383 ± 0.0088 | 0.9764 ± 0.0053 | 0.9221 ± 0.0083 |
| PTv3 | 0.8992 ± 0.0044 | 0.9414 ± 0.0090 | 0.6168 ± 0.0221 |
| PTv3+DiT | **0.9836 ± 0.0033** | **0.9785 ± 0.0054** | **0.9611 ± 0.0068** |

- Class accuracy lead for every prediction by PTv3+DiT.

**DiT Confusion Matrix: Best case, v-prediction**
<p align="center">
<img src="dit_30k_15kparam_x/ckpt_confusion.png" width=33%>
<img src="dit_30k_15kparam_v/ckpt_confusion.png" width=33%>
<img src="dit_30k_15kparam_eps/ckpt_confusion.png" width=33%>
</p>

| Run | top 3 mix-ups |
|---|---|
| DiT x | **pentagon → hexagon (98)**, **hexagon → circle (91)**, square → pentagon (32) |
| DiT v | circle → hexagon (45), pentagon → hexagon (30), hexagon → circle (20) |
| DiT eps | **pentagon → hexagon (117)**, **hexagon → circle (62)**, hexagon → pentagon (43) |

**PTv3 Confusion Matrix: Worst case, eps-prediction**
<p align="center">
<img src="ptv3_30k_256_x/ckpt_confusion.png" width=33%>
<img src="ptv3_30k_256_v/ckpt_confusion.png" width=33%>
<img src="ptv3_30k_256_eps/ckpt_confusion.png" width=33%>
</p>

| Run | top 3 mix-ups |
|---|---|
| PTv3 x | pentagon → hexagon (126), circle → hexagon (59), square → pentagon (56) |
| PTv3 v | circle → hexagon (69), pentagon → hexagon (48), hexagon → pentagon (27) |
| PTv3 eps | **pentagon → square (246)**, **circle → hexagon (184)**, **hexagon → pentagon (171)** |

**PTv3 + DiT Confusion Matrix: Best case, v-prediction**
<p align="center">
<img src="ptv3_dit_30k_256_x/ckpt_confusion.png" width=33%>
<img src="ptv3_dit_30k_256_v/ckpt_confusion.png" width=33%>
<img src="ptv3_dit_30k_256_eps/ckpt_confusion.png" width=33%>
</p>

| Run | top 3 mix-ups |
|---|---|
| PTv3+DiT x | **circle → hexagon (47)**, pentagon → hexagon (15), hexagon → circle (7) |
| PTv3+DiT v | **circle → hexagon (44)**, hexagon → pentagon (10), pentagon → square (9) |
| PTv3+DiT eps | **circle → hexagon (55)**, pentagon → hexagon (40), pentagon → square (13) |

- Circle → hexagon is the leading mix-up of the best models (all three PTv3+DiT runs and DiT v). This causes the flat-sided circles seen in the plots.
- Pentagon → hexagon is large for DiT x/eps and PTv3 x and small for PTv3+DiT x and DiT v.
- Errors seem to go towards the shape with more sides.
- Base PTv3 eps fails across many measurements in evaluation as well as class mix-up observed above.

## Guidance (cfg) sweep
- Sweep: cfg 1, 1.5, 2, 3, 4, 6. 128 clouds per class, 5 noise seeds, the same seeds for every cfg value.

**Classifier accuracy per cfg**
| Run | cfg 1 | cfg 1.5 | cfg 2 | cfg 3 | cfg 4 | cfg 6 |
|---|---|---|---|---|---|---|
| DiT x | 0.9291 | 0.9729 | **0.9809** | 0.9729 | 0.9568 | 0.8936 |
| DiT v | 0.9748 | **0.9848** | 0.9783 | 0.9760 | 0.9596 | 0.8883 |
| DiT eps | 0.9199 | 0.9443 | **0.9543** | 0.9396 | 0.9020 | 0.8432 |
| PTv3 x | 0.9020 | 0.9396 | 0.9527 | 0.9605 | **0.9621** | 0.9018 |
| PTv3 v | 0.9471 | 0.9545 | **0.9619** | 0.9615 | 0.9299 | 0.8504 |
| PTv3 eps | 0.6152 | 0.6621 | 0.6752 | 0.6906 | **0.6928** | 0.6389 |
| PTv3+DiT x | 0.9820 | **0.9871** | 0.9836 | 0.9859 | 0.9820 | 0.9441 |
| PTv3+DiT v | **0.9793** | 0.9785 | 0.9752 | 0.9697 | 0.9652 | 0.9342 |
| PTv3+DiT eps | 0.9615 | **0.9691** | 0.9672 | 0.9572 | 0.9385 | 0.8480 |

**MMD-CD per cfg**
| Run | cfg 1 | cfg 1.5 | cfg 2 | cfg 3 | cfg 4 | cfg 6 |
|---|---|---|---|---|---|---|
| DiT x | **0.0111** | 0.0113 | 0.0127 | 0.0182 | 0.0274 | 0.0535 |
| DiT v | **0.0106** | 0.0110 | 0.0120 | 0.0180 | 0.0287 | 0.0443 |
| DiT eps | **0.0116** | 0.0118 | 0.0130 | 0.0187 | 0.0272 | 0.0451 |
| PTv3 x | **0.0104** | 0.0106 | 0.0120 | 0.0180 | 0.0274 | 0.0413 |
| PTv3 v | **0.0107** | 0.0110 | 0.0124 | 0.0195 | 0.0317 | 0.0609 |
| PTv3 eps | **0.0110** | **0.0110** | 0.0121 | 0.0174 | 0.0272 | 0.0480 |
| PTv3+DiT x | **0.0106** | 0.0109 | 0.0118 | 0.0171 | 0.0254 | 0.0374 |
| PTv3+DiT v | **0.0108** | 0.0110 | 0.0124 | 0.0181 | 0.0280 | 0.0373 |
| PTv3+DiT eps | **0.0107** | 0.0111 | 0.0121 | 0.0180 | 0.0284 | 0.0494 |
| *Real vs real* | *0.0098* | *0.0098* | *0.0098* | *0.0098* | *0.0098* | *0.0098* |

### Full sweeps for two runs
 
**DiT v-prediction**
| cfg | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | NN-Chamfer ↓ | NN-class-acc ↑ | Clf acc ↑ | Mix-ups (of 1024) ↓ |
|---|---|---|---|---|---|---|---|
| 1 | **0.0106 ± 0.0001** | **0.5988 ± 0.0075** | **0.5140 ± 0.0117** | 0.0107 ± 0.0002 | 0.7145 ± 0.0145 | 0.9748 ± 0.0019 | 25.8 ± 1.9 |
| 1.5 | 0.0110 ± 0.0001 | 0.5795 ± 0.0051 | 0.5334 ± 0.0079 | **0.0106 ± 0.0002** | 0.7490 ± 0.0083 | 0.9848 ± 0.0042 | **15.6 ± 4.3** |
| 2 | 0.0120 ± 0.0002 | 0.5361 ± 0.0125 | 0.5657 ± 0.0078 | 0.0109 ± 0.0002 | 0.7715 ± 0.0135 | **0.9783 ± 0.0060** | 22.2 ± 6.1 |
| 3 | 0.0180 ± 0.0009 | 0.4539 ± 0.0068 | 0.6593 ± 0.0088 | 0.0135 ± 0.0008 | **0.7764 ± 0.0059** | 0.9760 ± 0.0054 | 24.6 ± 5.5 |
| 4 | 0.0287 ± 0.0012 | 0.3986 ± 0.0035 | 0.7309 ± 0.0106 | 0.0223 ± 0.0024 | 0.7707 ± 0.0089 | 0.9596 ± 0.0020 | 41.4 ± 2.1 |
| 6 | 0.0443 ± 0.0007 | 0.3406 ± 0.0035 | 0.7984 ± 0.0053 | 0.0564 ± 0.0034 | 0.7504 ± 0.0096 | 0.8883 ± 0.0053 | 114.4 ± 5.5 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.0098* | *0.7402* | *1.0000* | – |

**CFG 1, 2, 4**
<p align="center">
<img src="dit_30k_15kparam_v/cfg_sweep/cfg_1.png" width=30%>
  <   >
<img src="dit_30k_15kparam_v/cfg_sweep/cfg_2.png" width=30%>
  <   >
<img src="dit_30k_15kparam_v/cfg_sweep/cfg_4.png" width=30%>
</p>

**PTv3 v-prediction**
| cfg | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 ideal) | NN-Chamfer ↓ | NN-class-acc ↑ | Clf acc ↑ | Mix-ups (of 1024) ↓ |
|---|---|---|---|---|---|---|---|
| 1 | **0.0107 ± 0.0002** | **0.5947 ± 0.0078** | **0.5176 ± 0.0115** | 0.0107 ± 0.0002 | 0.7197 ± 0.0189 | 0.9471 ± 0.0062 | 54.2 ± 6.4 |
| 1.5 | 0.0110 ± 0.0003 | 0.5631 ± 0.0212 | 0.5400 ± 0.0113 | **0.0105 ± 0.0003** | 0.7385 ± 0.0144 | 0.9545 ± 0.0071 | 46.6 ± 7.2 |
| 2 | 0.0124 ± 0.0001 | 0.5303 ± 0.0058 | 0.5837 ± 0.0076 | 0.0112 ± 0.0002 | 0.7529 ± 0.0105 | **0.9619 ± 0.0049** | **39.0 ± 5.0** |
| 3 | 0.0195 ± 0.0008 | 0.4430 ± 0.0067 | 0.6773 ± 0.0080 | 0.0138 ± 0.0003 | **0.7535 ± 0.0191** | 0.9615 ± 0.0059 | 39.4 ± 6.0 |
| 4 | 0.0317 ± 0.0021 | 0.3879 ± 0.0095 | 0.7209 ± 0.0155 | 0.0186 ± 0.0004 | 0.7471 ± 0.0120 | 0.9299 ± 0.0065 | 71.8 ± 6.6 |
| 6 | 0.0609 ± 0.0018 | 0.3420 ± 0.0101 | 0.7958 ± 0.0086 | 0.0320 ± 0.0003 | 0.7141 ± 0.0143 | 0.8504 ± 0.0091 | 153.2 ± 9.3 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.0098* | *0.7402* | *1.0000* | – |

**CFG 1, 2, 4**
<p align="center">
<img src="ptv3_30k_256_v/cfg_sweep/cfg_1.png" width=30%>
  <   >
<img src="ptv3_30k_256_v/cfg_sweep/cfg_2.png" width=30%>
  <   >
<img src="ptv3_30k_256_v/cfg_sweep/cfg_4.png" width=30%>
</p>

**PTv3+DiT v-prediction**
| cfg | MMD-CD | COV-CD | 1-NNA | clf acc | mix-ups (of 1024) |
|---|---|---|---|---|---|
| 1 | **0.0108 ± 0.0001** | **0.5934 ± 0.0118** | **0.5159 ± 0.0155** | **0.9793 ± 0.0039** | **21.2 ± 4.0** |
| 1.5 | 0.0110 ± 0.0002 | 0.5658 ± 0.0072 | 0.5344 ± 0.0099 | 0.9785 ± 0.0040 | 22.0 ± 4.1 |
| 2 | 0.0124 ± 0.0003 | 0.5217 ± 0.0098 | 0.5777 ± 0.0074 | 0.9752 ± 0.0069 | 25.4 ± 7.1 |
| 3 | 0.0181 ± 0.0014 | 0.4621 ± 0.0054 | 0.6520 ± 0.0110 | 0.9697 ± 0.0048 | 31.0 ± 4.9 |
| 4 | 0.0280 ± 0.0005 | 0.4080 ± 0.0095 | 0.7189 ± 0.0112 | 0.9652 ± 0.0037 | 35.6 ± 3.8 |
| 6 | 0.0373 ± 0.0003 | 0.3545 ± 0.0141 | 0.7773 ± 0.0083 | 0.9342 ± 0.0080 | 67.4 ± 8.2 |
| *Real vs real* | *0.0098* | *0.5986* | *0.4839* | *0.0098* | *0.7402* | *1.0000* | – |

**CFG 1, 2, 4**
<p align="center">
<img src="ptv3_dit_30k_256_v/cfg_sweep/cfg_1.png" width=30%>
  <   >
<img src="ptv3_dit_30k_256_v/cfg_sweep/cfg_2.png" width=30%>
  <   >
<img src="ptv3_dit_30k_256_v/cfg_sweep/cfg_4.png" width=30%>
</p>

**Observations**
- Guidance never improves MMD. It trades diversity for class clarity.
- It helps the weaker models most, and best gain in classifier accuracy.
- The best models do not need it. 
- It does not improve base PTv3 eps, still far below the other runs.
- Circle → hexagon gets worse with guidance, flat circles turn into squares.
- From cfg 3 the shapes break and cfg destroys generation.

## Overall observations

- MMD, COV and EMD barely separate the runs.
- The classifier accuracy separates the quality of the runs. Best to worst:
  1. PTv3+DiT x 0.984
  2. PTv3+DiT v 0.979
  3. DiT v 0.976
  4. PTv3+DiT eps 0.961
  5. PTv3 v 0.941
  6. DiT x 0.938
  7. DiT eps 0.922
  8. PTv3 x 0.899
  9. PTv3 eps 0.617
    
- **Conditioning inside every block** is the largest architectural effect.
  PTv3 → PTv3+DiT:
  1. x 0.899 → 0.984
  2. v 0.941 → 0.979
  3. eps 0.617 → 0.961.
  
- **Best model for class accuracy**
  1. PTv3+DiT is the most robust to the prediction space (accuracy 0.961–0.984).
  2. DiT ranges 0.922–0.976.
  3. Base PTv3 0.617–0.941.

- **Best prediction parameter**
  1. DiT and PTv3+DiT tie on v (0.976 vs 0.979, MMD 0.0107 vs 0.0108) at similar size (15.2M vs 15.09M).
  2. PTv3+DiT is better on x (0.984 vs 0.938) and eps (0.961 vs 0.922).
  3. The DiT works well only with v.
  
- 1. eps is the worst prediction space for every architecture on classifier accuracy.
  2. v is best for DiT and base PTv3.
  3. For PTv3+DiT x and v are equal within noise.
  4. On MMD, x is best for both PTv3 models and v is the best for the DiT.
     
- Rectangle, triangle and cross are the hardest classes in every run (per-class MMD).
- Speed: PTv3+DiT was about 2.5× faster per step than the 15.2M DiT.

## Legend

- **MMD-CD:** average distance from each real cloud to its closest generated cloud (lower is better).
- **COV-CD:** share of real clouds that are the closest match of some generated cloud (higher is better).
- **1-NNA:** how often a cloud's nearest neighbour comes from its own set, 0.5 -> the generated and real sets cannot be told apart.
- **Class acc:** the generated cloud is assigned to the class of its nearest real cloud, ceiling 0.7402 (real vs real).
- **NN-Chamfer / NN-EMD:** distance to the nearest real cloud of the same class.
- **Real vs real:** a second set of real clouds scored against the reference set, the best a generator can reach with this many samples.
