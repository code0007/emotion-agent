import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from models.schemas import EMOTION_COLORS


def build_emotion_ring(scores: dict):
    fig, ax = plt.subplots(figsize=(3.8, 3.0), facecolor="#111827")
    ax.set_facecolor("#111827")

    if not scores or max(scores.values(), default=0) == 0:
        ring = Wedge((0, 0), 1.0, 0, 360, width=0.22, facecolor="#1e293b", edgecolor="none")
        ax.add_patch(ring)
        ax.text(0, 0.06, "READY", ha="center", va="center", color="#94a3b8", fontsize=12, fontweight="bold")
        ax.text(0, -0.14, "Start chatting", ha="center", va="center", color="#64748b", fontsize=8.5)
    else:
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_emo, top_val = sorted_items[0]
        values = [max(v, 0.0) for _, v in sorted_items if v > 0.01]
        colors = [EMOTION_COLORS.get(k, "#94a3b8") for k, v in sorted_items if v > 0.01]

        wedges, _ = ax.pie(
            values,
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"width": 0.24, "edgecolor": "#111827", "linewidth": 2},
        )
        ax.text(0, 0.08, top_emo.upper(), ha="center", va="center", color=EMOTION_COLORS.get(top_emo, "#f8fafc"), fontsize=11, fontweight="bold")
        ax.text(0, -0.13, f"{top_val:.0%}", ha="center", va="center", color="#f8fafc", fontsize=15, fontweight="bold")

        legend_labels = [f"{k.capitalize()} {v:.0%}" for k, v in sorted_items[:3]]
        ax.legend(wedges[:3], legend_labels, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=7.5, labelcolor="#cbd5e1")

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.3)
    return fig


def build_mood_chart(history: list):
    fig, ax = plt.subplots(figsize=(4.4, 2.5), facecolor="#111827")
    ax.set_facecolor("#111827")

    if not history:
        ax.text(0.5, 0.5, "Your mood curve appears here", ha="center", va="center", color="#64748b", fontsize=9)
        ax.axis("off")
        fig.tight_layout(pad=0.2)
        return fig

    turns = list(range(1, len(history) + 1))
    for emo in ("joy", "fear", "sadness", "anger"):
        color = EMOTION_COLORS[emo]
        y_vals = [entry["scores"].get(emo, 0.0) for entry in history]
        if max(y_vals) > 0.05:
            ax.plot(turns, y_vals, marker="o", markersize=4, label=emo.capitalize(), color=color, linewidth=2.2)
            ax.fill_between(turns, y_vals, color=color, alpha=0.08)

    ax.set_ylim(0, 1.05)
    ax.set_xticks(turns)
    ax.tick_params(colors="#64748b", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#1e293b")
    ax.grid(True, linestyle="--", color="#1e293b", alpha=0.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=7.5, labelcolor="#cbd5e1")
    fig.tight_layout(pad=0.5)
    return fig