"""Generate README charts for the Hybrid RAG project."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os

out = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(out, exist_ok=True)

# Style
BG   = "#0d1117"
CARD = "#161b22"
GRID = "#21262d"
TEXT = "#e6edf3"
TEXT2= "#8b949e"
PURPLE = "#8b5cf6"
GREEN  = "#10b981"
BLUE   = "#3b82f6"
AMBER  = "#f59e0b"
RED    = "#ef4444"
INDIGO = "#6366f1"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT2,
    "ytick.color": TEXT2,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.4,
    "font.family": "sans-serif",
    "font.size": 11,
})

# ── CHART 1: Retrieval Comparison ──────────────────────────────────────
methods = ["BM25", "BGE\n(base)", "SBERT", "TF-IDF\nSVD", "Hybrid\nBGE-FT"]
maps    = [0.2955, 0.2939, 0.2953, 0.3055, 0.3359]
colors  = [TEXT2, BLUE, INDIGO, AMBER, GREEN]
deltas  = ["baseline", "-0.5%", "-0.1%", "+3.4%", "+13.7%"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(methods, maps, color=colors, width=0.6, edgecolor="none", zorder=3)
ax.set_ylabel("MAP (201 held-out queries)", fontsize=12, fontweight="bold")
ax.set_title("Retrieval Method Comparison (201 Held-Out Test Queries)", fontsize=14, fontweight="bold", pad=15)
ax.set_ylim(0, 0.40)
ax.grid(axis="y", linestyle="--", zorder=0)
ax.axhline(y=0.2955, color=RED, linestyle="--", alpha=0.5, linewidth=1, zorder=2)
ax.text(4.42, 0.297, "BM25 baseline", color=RED, fontsize=8, alpha=0.7, ha="right")

for bar, val, delta in zip(bars, maps, deltas):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{val:.4f}\n({delta})", ha="center", va="bottom", fontsize=9, fontweight="bold")

bars[-1].set_edgecolor(GREEN)
bars[-1].set_linewidth(2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(out, "retrieval_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("1/5 retrieval_comparison.png")


# ── CHART 2: Per-Query-Type ────────────────────────────────────────────
qlabels  = ["Template\nPattern", "Block\nOperation", "Component\nLevel"]
bm25_qt  = [0.8682, 0.0064, 0.0119]
hybrid_qt= [0.9916, 0.0064, 0.0099]

x = np.arange(len(qlabels))
w = 0.32

fig2, ax2 = plt.subplots(figsize=(9, 5))
b1 = ax2.bar(x - w/2, bm25_qt,   w, label="BM25", color=TEXT2, edgecolor="none", zorder=3)
b2 = ax2.bar(x + w/2, hybrid_qt, w, label="Hybrid BGE-FT", color=GREEN, edgecolor="none", zorder=3)

ax2.set_ylabel("MAP", fontsize=12, fontweight="bold")
ax2.set_title("Per-Query-Type MAP Breakdown", fontsize=14, fontweight="bold", pad=15)
ax2.set_xticks(x)
ax2.set_xticklabels(qlabels, fontsize=10)
ax2.legend(loc="upper right", framealpha=0.8, facecolor=CARD, edgecolor=GRID)
ax2.grid(axis="y", linestyle="--", zorder=0)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for bar, val in zip(b1, bm25_qt):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015, f"{val:.4f}",
             ha="center", va="bottom", fontsize=8, color=TEXT2)
for bar, val in zip(b2, hybrid_qt):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015, f"{val:.4f}",
             ha="center", va="bottom", fontsize=8, color=GREEN)

ax2.annotate("+14.2%", xy=(0+w/2, 0.9916), xytext=(0.7, 0.85),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5),
            fontsize=11, fontweight="bold", color=GREEN)

plt.tight_layout()
fig2.savefig(os.path.join(out, "per_query_type.png"), dpi=150, bbox_inches="tight")
plt.close()
print("2/5 per_query_type.png")


# ── CHART 3: 5-Stage RAG Evaluation ───────────────────────────────────
stages  = ["Stage 1\nBM25", "Stage 2\nDense", "Stage 3\nHybrid", "Stage 4\nBM25+LLM", "Stage 5\nFull RAG"]
smaps   = [0.3024, 0.3363, 0.3382, 0.3024, 0.3382]
scolors = [TEXT2, BLUE, INDIGO, AMBER, GREEN]

fig3, ax3 = plt.subplots(figsize=(10, 5))
bars3 = ax3.bar(stages, smaps, color=scolors, width=0.55, edgecolor="none", zorder=3)
ax3.set_ylabel("MAP@90q", fontsize=12, fontweight="bold")
ax3.set_title("5-Stage RAG Pipeline Evaluation", fontsize=14, fontweight="bold", pad=15)
ax3.set_ylim(0.25, 0.38)
ax3.grid(axis="y", linestyle="--", zorder=0)
ax3.axhline(y=0.3024, color=RED, linestyle="--", alpha=0.5, linewidth=1, zorder=2)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)

for bar, val in zip(bars3, smaps):
    ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

ax3.annotate("+11.8%", xy=(4, 0.3382), xytext=(4, 0.365),
            ha="center", fontsize=11, fontweight="bold", color=GREEN,
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))

bars3[-1].set_edgecolor(GREEN)
bars3[-1].set_linewidth(2)
plt.tight_layout()
fig3.savefig(os.path.join(out, "rag_stages.png"), dpi=150, bbox_inches="tight")
plt.close()
print("3/5 rag_stages.png")


# ── CHART 4: Generation Quality ───────────────────────────────────────
metrics_names = ["ROUGE-L", "Faithfulness", "Specificity", "Section\nCompleteness"]
bm25_llm = [0.1693, 0.886, 0.516, 0.942]
full_rag = [0.1831, 0.878, 0.543, 0.931]

x4 = np.arange(len(metrics_names))
w4 = 0.32

fig4, ax4 = plt.subplots(figsize=(9, 5))
b4a = ax4.bar(x4 - w4/2, bm25_llm, w4, label="BM25 + LLM", color=AMBER, edgecolor="none", zorder=3)
b4b = ax4.bar(x4 + w4/2, full_rag, w4, label="Full RAG (Hybrid + LLM)", color=GREEN, edgecolor="none", zorder=3)

ax4.set_ylabel("Score", fontsize=12, fontweight="bold")
ax4.set_title("Generation Quality: BM25+LLM vs Full RAG", fontsize=14, fontweight="bold", pad=15)
ax4.set_xticks(x4)
ax4.set_xticklabels(metrics_names, fontsize=10)
ax4.set_ylim(0, 1.1)
ax4.legend(loc="upper left", framealpha=0.8, facecolor=CARD, edgecolor=GRID)
ax4.grid(axis="y", linestyle="--", zorder=0)
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)

for bar, val in zip(b4a, bm25_llm):
    ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.018, f"{val:.3f}",
             ha="center", va="bottom", fontsize=8, color=AMBER)
for bar, val in zip(b4b, full_rag):
    ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.018, f"{val:.3f}",
             ha="center", va="bottom", fontsize=8, color=GREEN)

plt.tight_layout()
fig4.savefig(os.path.join(out, "generation_quality.png"), dpi=150, bbox_inches="tight")
plt.close()
print("4/5 generation_quality.png")


# ── CHART 5: Multi-Seed Robustness ────────────────────────────────────
seeds = ["S42", "S123", "S456", "S789", "S2024"]
bm25_seeds   = [0.336, 0.268, 0.239, 0.261, 0.292]
bgeft_seeds  = [0.369, 0.308, 0.271, 0.293, 0.333]
sbert_seeds  = [0.091, 0.058, 0.044, 0.048, 0.030]
tfidf_seeds  = [0.349, 0.266, 0.239, 0.276, 0.295]

fig5, ax5 = plt.subplots(figsize=(10, 5))
xs = np.arange(len(seeds))
ax5.plot(xs, bm25_seeds,  "o-", color=TEXT2, label=f"BM25 (mean={np.mean(bm25_seeds):.3f})", linewidth=2, markersize=6)
ax5.plot(xs, bgeft_seeds, "s-", color=GREEN, label=f"BGE-FT (mean={np.mean(bgeft_seeds):.3f})", linewidth=2, markersize=6)
ax5.plot(xs, tfidf_seeds, "^-", color=AMBER, label=f"TF-IDF-SVD (mean={np.mean(tfidf_seeds):.3f})", linewidth=2, markersize=6)
ax5.plot(xs, sbert_seeds, "D-", color=RED,   label=f"SBERT (mean={np.mean(sbert_seeds):.3f})", linewidth=2, markersize=6)

ax5.set_ylabel("MAP", fontsize=12, fontweight="bold")
ax5.set_title("Multi-Seed Robustness (5 Random Seeds)", fontsize=14, fontweight="bold", pad=15)
ax5.set_xticks(xs)
ax5.set_xticklabels(seeds, fontsize=10)
ax5.set_xlabel("Random Seed", fontsize=11)
ax5.legend(loc="upper right", framealpha=0.8, facecolor=CARD, edgecolor=GRID, fontsize=9)
ax5.grid(axis="both", linestyle="--", zorder=0)
ax5.spines["top"].set_visible(False)
ax5.spines["right"].set_visible(False)

# Fill between BM25 and BGE-FT
ax5.fill_between(xs, bm25_seeds, bgeft_seeds, alpha=0.15, color=GREEN)

plt.tight_layout()
fig5.savefig(os.path.join(out, "multi_seed.png"), dpi=150, bbox_inches="tight")
plt.close()
print("5/5 multi_seed.png")

print("\nAll charts saved to assets/")
