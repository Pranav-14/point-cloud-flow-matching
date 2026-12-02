"""Collect every <run>/eval_full.json under a folder into one table and convergence plots.

    python summarize_full.py --root runs/benchmark/full30k

Writes <root>/results.md (table, mean ± std over noise seeds) and <root>/convergence.png.
"""
import argparse
import json
import sys
from pathlib import Path

COLUMNS = [("mmd_cd", "MMD-CD ↓", 4), ("cov_cd", "COV-CD ↑", 3), ("nna", "1-NNA (0.5 ideal)", 3),
           ("clf_acc", "Classifier acc ↑", 3), ("nearest_cd", "Nearest-ref CD ↓", 4)]
PRED_ORDER = {"x": 0, "v": 1, "eps": 2}


def label(r):
    cond = "adaLN-Zero" if r["cond"] == "adaln" else "in-context"
    return f"{'DiT' if r['model'] == 'dit' else 'PTv3'} {cond}"


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/benchmark/full30k")
    root = Path(p.parse_args(argv).root)
    runs = [json.loads(f.read_text()) for f in sorted(root.glob("*/eval_full.json"))]
    if not runs:
        raise SystemExit(f"no eval_full.json under {root}")
    runs.sort(key=lambda r: (r["model"], r["cond"], PRED_ORDER.get(r["pred"], 9)))

    first = runs[0]
    lines = [f"# 30k-step results ({len(runs)} runs)", "",
             f"{first['n_per_class']} clouds per shape, {first['sampling']}, {first['noise_seeds']} noise seeds "
             f"(mean ± std), clamp={first['clamp']}, no guidance. Classifier accuracy on real clouds: "
             f"{first['classifier_real_acc']:.3f}.", "",
             "| Model | Pred | Params | " + " | ".join(c[1] for c in COLUMNS) + " |",
             "|---|---|---|" + "---|" * len(COLUMNS)]
    for r in runs:
        m = r["cfg"]["1.0"]["metrics"] if "1.0" in r["cfg"] else next(iter(r["cfg"].values()))["metrics"]
        cells = [f"{m[k]['mean']:.{d}f} ± {m[k]['std']:.{d}f}" for k, _, d in COLUMNS]
        lines.append(f"| {label(r)} | {r['pred']} | {r['params_M']:.2f}M | " + " | ".join(cells) + " |")
    rr = first["real_vs_real"]
    lines.append("| *Real vs real* | | | " + " | ".join(f"*{rr[k]['mean']:.{d}f}*" for k, _, d in COLUMNS) + " |")
    (root / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conv_runs = [r for r in runs if r.get("convergence")]
    if not conv_runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    colors = {"x": "#2F6DB5", "v": "#4C8A2B", "eps": "#C0392B"}
    styles = {("dit", "adaln"): "-", ("ptv3", "adaln"): "--", ("dit", "incontext"): "-.", ("ptv3", "incontext"): ":"}
    for ax, (key, title, _) in zip(axes, [COLUMNS[0], COLUMNS[2], COLUMNS[3]]):
        for r in conv_runs:
            steps = [c["step"] / 1000 for c in r["convergence"]]
            ax.plot(steps, [c[key] for c in r["convergence"]], marker="o", ms=3, color=colors.get(r["pred"], "gray"),
                    ls=styles.get((r["model"], r["cond"]), "-"), label=f"{label(r)} {r['pred']}")
        ax.axhline(rr[key]["mean"], color="#777777", lw=1, ls=(0, (2, 2)), label="real vs real")
        ax.set_title(title)
        ax.set_xlabel("training steps (thousands)")
        ax.grid(alpha=0.3)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=min(len(names), 5), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(root / "convergence.png")
    print(f"wrote {root / 'results.md'} and {root / 'convergence.png'}")


if __name__ == "__main__":
    main()
