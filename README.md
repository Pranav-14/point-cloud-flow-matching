# Point Cloud Generation with Flow Matching

Generating 2D point clouds (simple shapes) with flow matching. I compare two network architectures, three things the network can predict, and two ways of telling the network what to generate.

**Author:** Pranav Sastry · Project Lab Deep Learning in Computer Vision, TU Darmstadt, WiSe 2026/27

## What is compared

| Question | Options |
|---|---|
| Which network? | **DiT** (a plain transformer) vs **PTv3** (Point Transformer V3, a transformer built for point clouds) |
| What does it predict? | the clean shape **x**, the noise **ε**, or the movement direction **v** |
| How does it get the time and shape? | **adaLN-Zero** (baseline) vs **in-context tokens** (my variant) |

## How it works

**Flow matching:** every point starts at a random position and moves in a straight line to its place on the shape. The network learns which way each point should move. To generate a new shape, start from random points and follow the network for 50 steps.

![Flow matching](docs/figures/flow_matching.png)

**The two networks**

![DiT](docs/figures/dit_architecture.png)

![PTv3](docs/figures/ptv3_architecture.png)

**Conditioning:** the network must know the time (how noisy the points are) and which shape to make.
- **Baseline, adaLN-Zero:** time and shape adjust the scale and shift inside every block.
- **My variant, in-context tokens:** time and shape become two extra tokens that the points look at through attention, like extra points. Idea from the DiT paper (Sec. 3.2). I adapted it to PTv3: the two tokens join every attention group, change size with the points when the network shrinks the cloud, and are passed on through the skip connections ([`incontext.py`](point-cloud-dit/incontext.py)).

![Conditioning variants](docs/figures/conditioning_variants.png)

## Results (30,000 training steps)

**Data:** 8 outline shapes (triangle, square, rectangle, pentagon, hexagon, circle, star, cross), 256 points each, with a new random rotation, size and position at every training step.

**How the models are scored:** each model generates 128 clouds per shape, repeated with 5 different random starts (mean ± spread). They are compared with real clouds:

| Score | Meaning | Best value |
|---|---|---|
| MMD-CD | how close generated shapes are to real ones | lower |
| COV-CD | how many of the real shapes are covered | higher |
| 1-NNA | can a simple test tell generated from real? | 0.5 = it can't |
| Classifier acc | share of clouds that a shape classifier recognises as the shape that was asked for | higher |

*Real vs real* compares two sets of real clouds: the best score any model can reach.

![Evaluation](docs/figures/evaluation.png)

### Baseline: DiT vs PTv3

| Model | Predicts | Size | MMD-CD ↓ | COV-CD ↑ | 1-NNA (0.5 best) | Classifier acc ↑ |
|---|---|---:|---:|---:|---:|---:|
| DiT | x | 15.2M | 0.0105 | 0.596 | 0.504 | 0.856 |
| DiT | v | 15.2M | 0.0105 | **0.603** | 0.500 | 0.935 |
| DiT | ε | 15.2M | 0.0112 | 0.596 | 0.512 | 0.831 |
| PTv3 | x | 15.9M | **0.0102** | 0.597 | **0.496** | **0.956** |
| PTv3 | v | 15.9M | 0.0105 | 0.595 | 0.499 | 0.945 |
| PTv3 | ε | 15.9M | 0.0108 | 0.595 | 0.498 | 0.908 |
| *Real vs real* | | | *0.0099* | *0.593* | *0.493* | *1.000* |

**What this shows**
- All models get close to real-vs-real on the distance scores. The **classifier shows the differences best**.
- **PTv3 is better than DiT** for every prediction type. Best overall: **PTv3 predicting x**.
- **Predicting the noise (ε) works worst** and learns slowest.
- The most common mistake is drawing **one corner too many** (e.g. a pentagon that looks like a hexagon).

**Training progress** (solid = DiT, dashed = PTv3; blue = x, green = v, red = ε)

![Convergence](point-cloud-dit/runs/benchmark/full30k/convergence.png)

**Generated shapes, PTv3 predicting x** (6 per shape)

![PTv3 x samples](point-cloud-dit/runs/benchmark/full30k/ptv3_x/eval_samples.png)

All numbers with spreads: [`results.md`](point-cloud-dit/runs/benchmark/full30k/results.md).

### My variant: in-context tokens (first result)

| PTv3, predicting v | Size | MMD-CD ↓ | 1-NNA (0.5 best) | Classifier acc ↑ | Classifier acc after 5k / 10k steps |
|---|---:|---:|---:|---:|---:|
| adaLN-Zero (baseline) | 15.9M | 0.0105 | 0.499 | 0.945 | 0.305 / 0.774 |
| in-context (mine) | **11.5M** | 0.0107 | 0.504 | **0.953** | **0.475 / 0.845** |

Same final quality with **28% fewer parameters**, and it **learns faster at the start**. This is one training run; results for x and ε are coming.

## Earlier check

Before the full runs, I checked that each model can memorise one fixed cloud per shape (a debugging test). Both can. Chamfer distance, lower is better: DiT 0.0009–0.0015, PTv3 0.0022–0.0037. Both also memorise 10 small images. Pictures: [`runs/benchmark/overfit/`](point-cloud-dit/runs/benchmark/overfit/), [`runs/images/`](point-cloud-dit/runs/images/).

## How to run

```bash
conda create -n pcg python=3.11 -y
conda activate pcg
pip install torch torchvision matplotlib scipy
cd point-cloud-dit

# train (30k steps, saves a checkpoint every 5k steps)
python train_benchmark.py --model ptv3 --pred x --steps 30000 --patch 256 --out runs/benchmark/full30k/ptv3_x
python train_benchmark.py --model dit --pred v --steps 30000 --hidden 320 --heads 5 --out runs/benchmark/full30k/dit_v
python train_benchmark.py --model ptv3 --pred v --steps 30000 --patch 256 --cond incontext --out runs/benchmark/full30k/ptv3_ic_v

# score one run, then build the table and training-progress plot for all runs
python evaluate_full.py --run runs/benchmark/full30k/ptv3_x
python summarize_full.py --root runs/benchmark/full30k
```

## Files

| Path | What it is |
|---|---|
| `point-cloud-dit/dit.py`, `ptv3.py` | the two networks (baseline conditioning) |
| `point-cloud-dit/incontext.py` | my in-context variant of both |
| `point-cloud-dit/flow.py` | flow matching with x, ε and v |
| `point-cloud-dit/benchmark_data.py` | the shape dataset |
| `point-cloud-dit/train_benchmark.py` | training |
| `point-cloud-dit/evaluate_full.py`, `classifier.py`, `metrics.py`, `summarize_full.py` | scoring |
| `point-cloud-dit/runs/` | logs, scores and pictures |
| `docs/figures/` | diagrams |
| `flow-matching-dit/` | first flow-matching experiments on images |

## References

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Scalable Diffusion Models with Transformers (DiT)](https://arxiv.org/abs/2212.09748)
- [Point Transformer V3](https://arxiv.org/abs/2312.10035)
- [Back to Basics: Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720)
- [PointNet](https://arxiv.org/abs/1612.00593) (shape classifier)
- [Learning Representations and Generative Models for 3D Point Clouds](https://arxiv.org/abs/1707.02392) (MMD, COV)
- [PointFlow](https://arxiv.org/abs/1906.12320) (1-NNA)
