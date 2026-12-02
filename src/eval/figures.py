"""Evaluation charts (matplotlib), shared by the notebook and the final report.

Colors: the categorical slots below passed the colorblind / lightness checks (dataviz
validator, light mode). Three of them are below 3:1 contrast on white, so every chart
carries direct value labels and the notebook prints the matching table.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # fixed order, never cycled
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

SYSTEMS = {   # metrics.json key -> display name
    "classifier_alone_same_claims": "Classifier alone",
    "single_prompt": "Single prompt",
    "multi_agent_full": "Multi-agent (full)",
    "multi_agent_no_challenge": "Multi-agent, no challenge",
    "multi_agent_v2": "Multi-agent v2 (post-hoc)",
}


def _style(ax, title, xlabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=26)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2)


def _legend(ax, n):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n, frameon=False,
              fontsize=9, labelcolor=TEXT, handlelength=1.0, borderaxespad=0.2)


def _save(fig, out: Path | None, name: str):
    fig.tight_layout()
    if out:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def quality_by_system(metrics: dict, out: Path | None = None):
    """Precision, recall, F1 per system (strict: escalations and server failures excluded)."""
    names = [n for n in SYSTEMS if n in metrics["decisions"]][::-1]
    measures = [("precision", "Precision"), ("recall", "Recall (fraud caught)"), ("f1", "F1")]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    h = 0.24
    for i, (key, label) in enumerate(measures):
        vals = [metrics["decisions"][n]["strict_escalated_excluded"][key] for n in names]
        ys = [j + (1 - i) * (h + 0.03) for j in range(len(names))]
        ax.barh(ys, vals, height=h, color=SERIES[i], label=label, edgecolor="white", linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + 0.01, y, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(names)), [f"{SYSTEMS[n]}\n(n={metrics['decisions'][n]['strict_escalated_excluded']['n']})"
                                      for n in names], color=TEXT)
    ax.set_xlim(0, 1.05)
    _style(ax, "Fraud-flag quality on the 60 test claims", "score (higher is better)")
    _legend(ax, 3)
    return _save(fig, out, "quality_by_system")


def outcomes_by_system(metrics: dict, out: Path | None = None, systems: dict[str, str] | None = None):
    """Where each system's decisions land: fraud caught / missed, honest flagged / approved.
    `systems` (key -> display name) picks and renames the systems shown; default: all of SYSTEMS."""
    labels = systems or SYSTEMS
    names = [n for n in labels if n in metrics["decisions"]][::-1]
    parts = [("tp", "Fraud caught"), ("fn", "Fraud missed"), ("fp", "Honest, wrongly flagged"),
             ("tn", "Honest, approved")]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    left = [0] * len(names)
    for i, (key, label) in enumerate(parts):
        vals = [metrics["decisions"][n]["strict_escalated_excluded"]["confusion"][key] for n in names]
        ax.barh(range(len(names)), vals, left=left, height=0.55, color=SERIES[i], label=label,
                edgecolor="white", linewidth=2)
        for j, v in enumerate(vals):
            if v >= 3:
                ax.text(left[j] + v / 2, j, str(v), ha="center", va="center", fontsize=8, color=TEXT)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_yticks(range(len(names)), [labels[n] for n in names], color=TEXT)
    _style(ax, "What happened to each claim (15 fraud, 45 honest)", "claims")
    _legend(ax, 4)
    return _save(fig, out, "outcomes_by_system")


def concern_sources(per_claim: pd.DataFrame, out: Path | None = None):
    """On honest claims the system flagged, which agent raised a concern, and how often it was the only one."""
    fp = per_claim[(per_claim.fraud_label == 0) & (per_claim.multi_agent != "approve")]
    agents = ["policy", "damage", "fraud"]
    raised = [(fp[f"{a}_verdict"] == "concern").sum() for a in agents]
    only = [((fp[f"{a}_verdict"] == "concern")
             & (fp[[f"{b}_verdict" for b in agents if b != a]] == "ok").all(axis=1)).sum() for a in agents]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    h = 0.34
    labels = [a.capitalize() + " agent" for a in agents][::-1]
    for i, (vals, label) in enumerate([(raised, "Raised a concern"), (only, "Was the only concern")]):
        ys = [j + (0.5 - i) * (h + 0.03) for j in range(len(agents))]
        ax.barh(ys, vals[::-1], height=h, color=SERIES[i], label=label, edgecolor="white", linewidth=2)
        for y, v in zip(ys, vals[::-1]):
            ax.text(v + 0.2, y, str(v), va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(agents)), labels, color=TEXT)
    _style(ax, f"Who raised concerns on the {len(fp)} honest claims sent to investigate", "claims")
    _legend(ax, 2)
    return _save(fig, out, "concern_sources")


def tokens_by_phase(per_claim: pd.DataFrame, out: Path | None = None):
    """Where the full system's tokens go. One series, so no legend: the title names it."""
    phases = [("tokens_initial", "First reports (4 agents)"), ("tokens_challenge", "Challenge round"),
              ("tokens_decision", "Supervisor decision"), ("tokens_rework", "Rework")]
    vals = [per_claim[c].sum() if c in per_claim else 0 for c, _ in phases]
    total = sum(vals)
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ys = range(len(phases))[::-1]
    ax.barh(list(ys), vals, height=0.55, color=SERIES[0], edgecolor="white", linewidth=2)
    for y, v in zip(ys, vals):
        ax.text(v + total * 0.01, y, f"{v / 1e6:.2f}M  ({v / total:.0%})", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(ys), [p for _, p in phases], color=TEXT)
    ax.set_xlim(0, max(vals) * 1.3)
    _style(ax, f"Billed tokens by step, all 60 claims ({total / 1e6:.2f}M total)", "tokens")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1e6:.1f}M")
    return _save(fig, out, "tokens_by_phase")
