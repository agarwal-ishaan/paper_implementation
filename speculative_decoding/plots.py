"""Charts and tables built from results/*.json. No models are loaded here."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

from benchmark import GAMMAS, TARGETS, speedup_from_run_costs
from decoding import expected_speedup

RESULTS = Path(__file__).parent / "results"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREEN, RED = "#006c10", "#dc3c3d"
COLOR = dict(zip(TARGETS, (BLUE, ORANGE, AQUA)))
NAME = {
    "gpt2-medium": "Medium (355M)", "gpt2-large": "Large (774M)", "gpt2-xl": "XL (1.56B)",
}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": AXIS,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "ytick.left": False, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "figure.dpi": 110, "savefig.dpi": 160,
})
DOT = dict(marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)


def load(name: str):
    return json.loads((RESULTS / f"{name}.json").read_text())


def finish(fig, name: str):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", bbox_inches="tight", facecolor="white")
    return fig


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", va="center")


def sweep_summary():
    """One row per (target, temperature, gamma), totalled over all prompts."""
    cost, rows = load("cost"), []
    for target in TARGETS:
        runs = load(f"sweep_{target}")["runs"]
        target_ms = dict(zip(cost["new_tokens"], cost["target_ms"][target]))
        for temperature in (0.0, 1.0):
            at_temperature = [r for r in runs if r["temperature"] == temperature]
            # alpha belongs to the pair of models, not to gamma, so use every run.
            kept = sum(sum(r["accepted"]) for r in at_temperature)
            rejections = sum(
                a < g for r in at_temperature for a, g in zip(r["accepted"], r["guessed"])
            )
            alpha = kept / (kept + rejections)
            for gamma in GAMMAS:
                group = [r for r in at_temperature if r["gamma"] == gamma]
                plain = sum(r["plain_seconds"] for r in group)
                ratios = [r["plain_seconds"] / r["seconds"] for r in group]
                rows.append({
                    "target": target, "temperature": temperature, "gamma": gamma, "alpha": alpha,
                    "measured": plain / sum(r["seconds"] for r in group),
                    "lowest": min(ratios), "highest": max(ratios),
                    "c": cost["draft_ms"] / target_ms[1],
                    "paper": expected_speedup(alpha, gamma, cost["draft_ms"] / target_ms[1]),
                    "adjusted": speedup_from_run_costs(
                        alpha, gamma, cost["draft_ms"], target_ms[1], target_ms[gamma + 1]
                    ),
                })
    return rows


def plot_run_cost():
    cost = load("cost")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for target in TARGETS:
        ax.plot(cost["new_tokens"], cost["target_ms"][target], color=COLOR[target], **DOT)
        end_label(ax, cost["new_tokens"][-1], cost["target_ms"][target][-1], NAME[target])
    ax.set(ylim=(0, None), xticks=[1, 5, 9, 13, 17], xlabel="Tokens scored in one run",
           ylabel="Time for the run (ms)", title="Scoring 5 tokens costs almost the same as scoring 1")
    return finish(fig, "run_cost")


def plot_cache():
    data = load("cache")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for key, label, color in (("without_cache_ms", "No cache", ORANGE),
                              ("with_cache_ms", "KV cache", BLUE)):
        ax.plot(data["context"], data[key], color=color, **DOT)
        end_label(ax, data["context"][-1], data[key][-1], f"{label}: {data[key][-1]:.0f} ms")
    ax.set(ylim=(0, None), xticks=[0, 128, 256, 512, 768], xlabel="Tokens already in the text",
           ylabel="Time for the next token (ms)",
           title="With the cache, longer text barely slows GPT-2 Large")
    return finish(fig, "kv_cache")


def plot_speedup():
    rows = sweep_summary()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, temperature, title in zip(axes, (0.0, 1.0), ("Greedy", "Sampling, temperature 1")):
        ax.axhline(1.0, color=MUTED, linewidth=1.5, dashes=(4, 3), zorder=1)
        for target in TARGETS:
            y = [r["measured"] for r in rows
                 if (r["target"], r["temperature"]) == (target, temperature)]
            ax.plot(GAMMAS, y, color=COLOR[target], label=NAME[target], **DOT)
        ax.set(xticks=GAMMAS, xlabel="Guesses per round (gamma)", title=title, ylim=(0, None))
        ax.yaxis.set_major_formatter("{x:.1f}x")
    axes[0].set_ylabel("Speed (dashed line = plain decoding)")
    axes[0].legend(title="Big model", loc="lower left", alignment="left")
    return finish(fig, "speedup_by_gamma")


def plot_prediction():
    rows = sweep_summary()
    fig, ax = plt.subplots(figsize=(5, 4.6))
    values = [r[k] for r in rows for k in ("adjusted", "measured")]
    low, high = min(values) - 0.1, max(values) + 0.1
    ax.plot([low, high], [low, high], color=MUTED, linewidth=1.5, dashes=(4, 3), zorder=1)
    ax.annotate("on this line, the\nprediction is exact", (high - 0.05, high - 0.05), color=MUTED,
                xytext=(-22, 0), textcoords="offset points", fontsize=9, ha="right", va="center")
    for target in TARGETS:
        mine = [r for r in rows if r["target"] == target]
        ax.scatter([r["adjusted"] for r in mine], [r["measured"] for r in mine], s=55,
                   color=COLOR[target], edgecolor="white", linewidth=1.5, label=NAME[target])
    ax.grid(True, axis="both")
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Predicted speedup",
           ylabel="Measured speedup", title="Predicted vs. measured speedup")
    ax.legend(title="Big model", loc="upper left", alignment="left")
    return finish(fig, "predicted_vs_measured")


def plot_trace(max_rounds: int = 14):
    """The paper's Figure 1: each line is one run of the big model."""
    trace = load("trace")
    rounds = trace["rounds"][:max_rounds]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rounds) + 1.1))
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(len(rounds) + 0.2, -1.6))
    renderer = fig.canvas.get_renderer()

    def write(x, y, text, **style):
        artist = ax.text(x, y, text, family="monospace", fontsize=10, va="center", **style)
        box = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        return artist, box

    x = 0.0
    for label, color in (("kept guess", GREEN), ("rejected guess", RED),
                         ("written by the big model", BLUE)):
        artist, box = write(x, -1.1, label, color=color, weight="bold")
        x = box.x1 + 0.04
    for y, r in enumerate(rounds):
        write(0, y, f"{y + 1:>2}", color=MUTED)
        x = 0.05
        for key, color in (("kept", GREEN), ("rejected", RED), ("from_target", BLUE)):
            for token in r[key]:
                shown = token.strip(" ").replace("\n", "\\n") or "(space)"
                _, box = write(x, y, shown, color=color)
                if key == "rejected":
                    ax.plot([box.x0, box.x1], [y, y], color=RED, linewidth=1)
                x = box.x1 + 0.014
    fig.savefig(RESULTS / "trace.png", bbox_inches="tight", facecolor="white")
    return fig


def print_summary():
    print(f"{'big model':<15}{'temp':>5}{'gamma':>6}{'alpha':>7}{'c':>6}"
          f"{'paper':>8}{'adjusted':>10}{'measured':>10}{'range over prompts':>21}")
    for r in sweep_summary():
        print(f"{NAME[r['target']]:<15}{r['temperature']:>5.0f}{r['gamma']:>6}{r['alpha']:>7.2f}"
              f"{r['c']:>6.2f}{r['paper']:>7.2f}x{r['adjusted']:>9.2f}x{r['measured']:>9.2f}x"
              f"{r['lowest']:>13.2f}-{r['highest']:.2f}x")


if __name__ == "__main__":
    print_summary()
    for plot in (plot_run_cost, plot_cache, plot_speedup, plot_prediction, plot_trace):
        plot()
