"""Score a full (30k-step) run from train_benchmark.py.

    python evaluate_full.py --run runs/benchmark/full30k/dit_v
    python evaluate_full.py --run runs/benchmark/full30k/dit_v --cfg 1 1.5 2 3     # guidance sweep

Final checkpoint (ckpt.pt): 128 clouds per shape x 5 noise seeds, reported as mean ± std.
Intermediate checkpoints (ckpt_005000.pt, ...): 1 noise seed each, for the convergence curves.

Scores: MMD-CD, COV-CD, 1-NNA (per class, then averaged), accuracy of our own shape classifier,
confusion matrix, nearest-reference Chamfer, and the same scores for real vs real.
Samples are NOT clipped to [-1, 1] (use --clamp to clip): real augmented clouds also leave
that range, so clipping only the generated clouds would distort the comparison.
Writes <run>/eval_full.json, <run>/eval_samples.png and <run>/eval_confusion.png.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from benchmark_data import ShapeBank, augmentation
from classifier import get_classifier, predict
from flow import FlowMatching
from metrics import distribution_metrics, nearest_same_class
from train_benchmark import build_model  # also switches on TF32
from utils import save_clouds

REF_SEED = 1234        # reference set (the "real" clouds every model is compared with)
REAL_SEED = 999        # second real set for real vs real (one per noise seed: 999, 1000, ...)
KEYS = ("mmd_cd", "cov_cd", "nna", "clf_acc", "nearest_cd")


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run folder with ckpt.pt (and ckpt_XXXXXX.pt)")
    p.add_argument("--n-per-class", type=int, default=128)
    p.add_argument("--seeds", type=int, default=5, help="noise seeds for the final checkpoint")
    p.add_argument("--conv-seeds", type=int, default=1, help="noise seeds per intermediate checkpoint (0 = skip)")
    p.add_argument("--steps", type=int, default=50, help="Heun sampling steps")
    p.add_argument("--cfg", type=float, nargs="+", default=[1.0], help="guidance scales; 1 = no guidance")
    p.add_argument("--clamp", action="store_true", help="clip samples to [-1, 1]")
    p.add_argument("--clf", default="runs/benchmark/classifier.pt")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def load(path, device):
    ck = torch.load(path, map_location="cpu")
    args = argparse.Namespace(**ck["args"])
    model = build_model(args, len(ck["shapes"])).to(device)
    model.load_state_dict(ck["ema"])
    return model.eval(), args, ck["shapes"]


@torch.no_grad()
def generate(model, fm, labels, n_points, opts, seed, cfg=1.0, null_label=None):
    """Heun sampling in batches. cfg = s: out = out(empty) + s * (out(y) - out(empty)).
    Mixing raw outputs equals mixing velocities, since the x/eps/v -> v conversion is affine."""
    parts = []
    for i in range(0, len(labels), opts.batch_size):
        y = labels[i:i + opts.batch_size]
        if cfg == 1.0:
            net = lambda z, t: model(z, t, y)
        else:
            empty = torch.full_like(y, null_label)
            net = lambda z, t: (lambda u, c: u + cfg * (c - u))(model(z, t, empty), model(z, t, y))
        g = torch.Generator(device=opts.device).manual_seed(seed * 100_003 + i)
        parts.append(fm.sample(net, (len(y), n_points, 2), steps=opts.steps, method="heun",
                               device=opts.device, generator=g))
    x = torch.cat(parts)
    return x.clamp(-1, 1) if opts.clamp else x


def score(x, y, ref, ref_y, clf, C):
    m, per = distribution_metrics(x, y, ref, ref_y, C)
    pred = predict(clf, x)
    m["clf_acc"] = (pred == y).float().mean().item()
    m["nearest_cd"] = nearest_same_class(x, y, ref, ref_y)[0].mean().item()
    confusion = torch.zeros(C, C, dtype=torch.long)
    for a, b in zip(y.tolist(), pred.tolist()):
        confusion[a, b] += 1
    return m, per["mmd_cd"], confusion


def mean_std(rows):
    out = {}
    for k in KEYS:
        v = torch.tensor([r[k] for r in rows])
        out[k] = {"mean": v.mean().item(), "std": v.std().item() if len(v) > 1 else 0.0}
    return out


def save_confusion(confusion, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = confusion.float() / confusion.sum(1, keepdim=True).clamp(min=1)
    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=130)
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            if confusion[i, j]:
                ax.text(j, i, int(confusion[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if rates[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("classifier says")
    ax.set_ylabel("asked for")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    opts = get_args(argv)
    run = Path(opts.run)
    model, args, names = load(run / "ckpt.pt", opts.device)
    C, n_points = len(names), args.n_points
    aug = augmentation(args)
    fm = FlowMatching(pred=args.pred, loss_space=args.loss_space)
    cond = getattr(args, "cond", "adaln")
    print(f"{run}: {args.model} ({cond}), pred={args.pred}, {args.steps} steps | "
          f"{opts.n_per_class}/class, Heun {opts.steps}, clamp={opts.clamp}, device={opts.device}")

    bank = ShapeBank(names, n_points, opts.device)
    ref, ref_y = bank.fixed(opts.n_per_class, seed=REF_SEED, augment=True, **aug)
    labels = torch.arange(C, device=opts.device).repeat_interleave(opts.n_per_class)
    clf, clf_real_acc = get_classifier(opts.clf, names, n_points, aug, opts.device)
    print(f"classifier accuracy on held-out real clouds: {clf_real_acc:.4f}")

    # real vs real: the best score a generator can reach with this many clouds
    real_rows = []
    for s in range(opts.seeds):
        real, real_y = bank.fixed(opts.n_per_class, seed=REAL_SEED + s, augment=True, **aug)
        real_rows.append(score(real, real_y, ref, ref_y, clf, C)[0])
    results = {"run": str(run), "model": args.model, "cond": cond, "pred": args.pred, "train_steps": args.steps,
               "params_M": sum(p.numel() for p in model.parameters()) / 1e6, "n_per_class": opts.n_per_class,
               "noise_seeds": opts.seeds, "sampling": f"heun {opts.steps}", "clamp": opts.clamp,
               "classifier_real_acc": clf_real_acc, "shapes": names, "real_vs_real": mean_std(real_rows), "cfg": {}}

    # final checkpoint, every guidance scale
    for cfg in opts.cfg:
        rows, per_class, confusion = [], [], torch.zeros(C, C, dtype=torch.long)
        for s in range(opts.seeds):
            x = generate(model, fm, labels, n_points, opts, seed=s, cfg=cfg, null_label=C)
            m, pc, cm = score(x, labels, ref, ref_y, clf, C)
            rows.append(m)
            per_class.append(pc)
            confusion += cm
            if s == 0 and cfg == opts.cfg[0]:
                pick = torch.cat([torch.arange(c * opts.n_per_class, c * opts.n_per_class + 6) for c in range(C)])
                save_clouds(x[pick], run / "eval_samples.png", ncols=6)
        summary = mean_std(rows)
        results["cfg"][str(cfg)] = {"metrics": summary, "per_seed": rows,
                                    "per_class_mmd": dict(zip(names, torch.tensor(per_class).mean(0).tolist())),
                                    "confusion": confusion.tolist()}
        if cfg == opts.cfg[0]:
            save_confusion(confusion, names, run / "eval_confusion.png",
                           f"{args.model} ({cond}), {args.pred}-pred, cfg {cfg}: "
                           f"accuracy {summary['clf_acc']['mean']:.3f}")
        line = " | ".join(f"{k} {summary[k]['mean']:.4f} ± {summary[k]['std']:.4f}" for k in KEYS)
        print(f"cfg {cfg}: {line}")
    rr = results["real_vs_real"]
    print("real vs real: " + " | ".join(f"{k} {rr[k]['mean']:.4f}" for k in KEYS))

    # convergence: intermediate checkpoints + the final one, first guidance scale
    if opts.conv_seeds > 0:
        conv = []
        for path in sorted(run.glob("ckpt_*.pt")) + [run / "ckpt.pt"]:
            if path.name == "ckpt.pt":
                step, ck_model = args.steps, model
            else:
                ck_model, _, _ = load(path, opts.device)
                step = int(path.stem.split("_")[1])
            rows = [score(generate(ck_model, fm, labels, n_points, opts, seed=s, cfg=opts.cfg[0], null_label=C),
                          labels, ref, ref_y, clf, C)[0] for s in range(opts.conv_seeds)]
            conv.append({"step": step, **{k: sum(r[k] for r in rows) / len(rows) for k in KEYS}})
            print(f"  step {step:6d}: " + " | ".join(f"{k} {conv[-1][k]:.4f}" for k in KEYS))
        results["convergence"] = conv

    (run / "eval_full.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {run / 'eval_full.json'}")


if __name__ == "__main__":
    main()
