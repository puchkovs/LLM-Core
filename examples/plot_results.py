"""Render recorded results only. Optional plotting dependency: matplotlib 3.10.8."""

import argparse
import json
from pathlib import Path


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 180}
    )
    colors = {"micro": "#2764A5", "tiny": "#B84926"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for name, color in colors.items():
        rows = [
            json.loads(line)
            for line in (args.run / name / "metrics.jsonl").read_text().splitlines()
        ]
        steps = [r["step"] for r in rows]
        losses = [r["training_loss"] for r in rows]
        axes[0].plot(steps, losses, color=color, alpha=0.18, linewidth=0.6)
        average = [sum(losses[max(0, i - 31) : i + 1]) / min(i + 1, 32) for i in range(len(rows))]
        axes[0].plot(steps, average, color=color, label=f"{name.title()} (32-step moving mean)")
        initial = summary["models"][name]["initial_validation"]["validation_loss"]
        validation = [r for r in rows if r["validation_loss"] is not None]
        axes[1].plot(
            [0] + [r["step"] for r in validation],
            [initial] + [r["validation_loss"] for r in validation],
            color=color,
            marker="o",
            markersize=4,
            label=name.title(),
        )
    axes[0].set(
        title="Recorded training loss", xlabel="Optimization step", ylabel="Cross-entropy (nats)"
    )
    axes[1].axhline(
        summary["baseline"]["validation"]["loss"],
        color="#555555",
        linestyle="--",
        label="Bigram alpha=1",
    )
    axes[1].set(
        title="Fixed-window validation loss",
        xlabel="Optimization step",
        ylabel="Cross-entropy (nats)",
    )
    for ax in axes:
        ax.grid(alpha=0.15)
        ax.legend(fontsize=8)
    fig.suptitle("Alice literary experiment · equal token budgets · CPU FP32", fontsize=13)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"natural-learning-curves.{ext}")
    plt.close(fig)
    names = ["Bigram", "Micro", "Tiny"]
    ppl = [summary["baseline"]["test"]["perplexity"]] + [
        summary["models"][n]["test"]["perplexity"] for n in colors
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    axes[0].bar(names, ppl, color=["#787878", *colors.values()])
    axes[0].set(title="Held-out test perplexity", ylabel="Perplexity · lower is better")
    axes[1].bar(
        ["Micro", "Tiny"],
        [summary["models"][n]["training"]["training_tokens_per_second"] for n in colors],
        color=list(colors.values()),
    )
    axes[1].set(title="End-to-end training throughput", ylabel="Target tokens / second")
    axes[2].bar(
        ["Micro", "Tiny"],
        [summary["benchmarks"][n]["inference_tokens_per_second"] for n in colors],
        color=list(colors.values()),
    )
    axes[2].set(title="Model-only greedy generation", ylabel="Generated tokens / second")
    for ax in axes:
        ax.grid(axis="y", alpha=0.15)
        ax.set_axisbelow(True)
        for bar in ax.patches:
            ax.annotate(
                f"{bar.get_height():,.1f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.margins(y=0.15)
    fig.suptitle("Bounded single-seed experiment · remote Debian · two torch threads", fontsize=12)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"natural-comparison.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
