"""Generate Path-B manuscript figures from real run artifacts (read-only).

Outputs into paper/figures/:
  fig_ablation_forest.png   - pooled DeepSeek 25-task minus-one ablation (delta full-cond)
  fig_efficiency_frontier.png - score vs tokens per condition (pooled DeepSeek)
  fig_exec_vs_gov.png       - task-type-dependence (executable vs governance)
  fig_family_bars.png       - practical-50 C1 -> C4-lite per family, both providers

No paid calls; pools per-task means (balanced) the same way ablation_report.py does.
Significance markers are taken from the verified powered-ablation tables
(FINDINGS_ablation_03.md): repair p=0.002, validation p=0.022, graph p=0.020 (pooled).
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIGDIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(FIGDIR, exist_ok=True)

CONDS = [
    "c4_full", "c4_lite", "c4_no_stat", "c4_no_dm", "c4_no_graph",
    "c4_no_impact", "c4_no_memory", "c4_no_repair", "c4_no_validation",
]
NICE = {
    "c4_full": "full", "c4_lite": "lite (1 call)", "c4_no_stat": "-STAT",
    "c4_no_dm": "-DM", "c4_no_graph": "-graph", "c4_no_impact": "-impact",
    "c4_no_memory": "-memory", "c4_no_repair": "-repair", "c4_no_validation": "-validation",
}


def load_records(pattern):
    fs = glob.glob(os.path.join(ROOT, pattern))
    recs = []
    for f in fs:
        recs.extend(json.load(open(f))["records"])
    return recs


def per_task_means(recs):
    """{cond: {task: mean_score}} and {cond: {task: mean_tokens}}."""
    score = defaultdict(lambda: defaultdict(list))
    tok = defaultdict(lambda: defaultdict(list))
    for r in recs:
        score[r["condition"]][r["task_id"]].append(r["score"])
        tok[r["condition"]][r["task_id"]].append(r["tokens"])
    s = {c: {t: sum(v) / len(v) for t, v in d.items()} for c, d in score.items()}
    k = {c: {t: sum(v) / len(v) for t, v in d.items()} for c, d in tok.items()}
    return s, k


def cond_mean(s, cond):
    vals = list(s[cond].values())
    return sum(vals) / len(vals)


# ---- load pooled DeepSeek (executable + governance) = 25 tasks ----
exec_recs = load_records("experiments/results/c4_ablation/exec/c4_ablation_deepseek_*.json")
gov_recs = load_records("experiments/results/c4_ablation/gov_ds/c4_ablation_deepseek_*.json")
pooled = exec_recs + gov_recs
s_pool, k_pool = per_task_means(pooled)
s_exec, _ = per_task_means(exec_recs)
s_gov, _ = per_task_means(gov_recs)

SIG = {"c4_no_repair": "p=0.002", "c4_no_validation": "p=0.022", "c4_no_graph": "p=0.020"}

# ================= FIG 1: ablation forest (delta full - cond) =================
deltas = []
for c in CONDS:
    if c == "c4_full":
        continue
    tasks = set(s_pool["c4_full"]) & set(s_pool[c])
    d = [s_pool["c4_full"][t] - s_pool[c][t] for t in tasks]
    deltas.append((c, sum(d) / len(d)))
deltas.sort(key=lambda x: x[1])
fig, ax = plt.subplots(figsize=(7, 4.2))
ys = range(len(deltas))
colors = ["#c0392b" if c in SIG else "#7f8c8d" for c, _ in deltas]
ax.barh(list(ys), [d for _, d in deltas], color=colors)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(list(ys))
ax.set_yticklabels([NICE[c] for c, _ in deltas])
for i, (c, d) in enumerate(deltas):
    lab = f"+{d:.3f}" + (f"  ({SIG[c]})" if c in SIG else "")
    ax.text(d + 0.002, i, lab, va="center", fontsize=8)
ax.set_xlabel("Accuracy drop when mechanism removed  (mean $full-cond$, 25 tasks)")
ax.set_title("Mechanism ablation (DeepSeek, 567 runs):\nverification & graph carry the gain", fontsize=11)
ax.set_xlim(-0.01, max(d for _, d in deltas) * 1.4)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "fig_ablation_forest.png"), dpi=200)
plt.close()

# ================= FIG 2: efficiency frontier =================
fig, ax = plt.subplots(figsize=(6.4, 4.6))
for c in CONDS:
    x = cond_mean(k_pool, c) / 1000.0
    y = cond_mean(s_pool, c)
    mk = "*" if c == "c4_full" else ("D" if c == "c4_lite" else "o")
    sz = 230 if c in ("c4_full", "c4_lite") else 70
    col = "#c0392b" if c == "c4_full" else ("#2980b9" if c == "c4_lite" else "#95a5a6")
    ax.scatter([x], [y], s=sz, marker=mk, color=col, zorder=3, edgecolor="k", linewidth=0.4)
    ax.annotate(NICE[c], (x, y), textcoords="offset points", xytext=(6, 5), fontsize=7.5)
ax.set_xlabel("Mean tokens per task (thousands)")
ax.set_ylabel("Mean assertion score (25 tasks)")
ax.set_title("Accuracy/cost frontier: lite is cheap, full is most accurate")
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "fig_efficiency_frontier.png"), dpi=200)
plt.close()

# ================= FIG 3: exec vs governance task-type dependence =================
focus = ["c4_full", "c4_lite", "c4_no_graph", "c4_no_repair"]
exec_v = [cond_mean(s_exec, c) for c in focus]
gov_v = [cond_mean(s_gov, c) for c in focus]
fig, ax = plt.subplots(figsize=(6.8, 4.2))
import numpy as np

x = np.arange(len(focus))
w = 0.38
ax.bar(x - w / 2, exec_v, w, label="Executable (12 tasks)", color="#2c3e50")
ax.bar(x + w / 2, gov_v, w, label="Governance (13 tasks)", color="#e67e22")
ax.set_xticks(x)
ax.set_xticklabels([NICE[c] for c in focus])
ax.set_ylabel("Mean score")
ax.set_ylim(0, 1.0)
ax.set_title("Decomposition helps on executable tasks, not governance (DeepSeek)")
for i, (e, g) in enumerate(zip(exec_v, gov_v)):
    ax.text(i - w / 2, e + 0.01, f"{e:.2f}", ha="center", fontsize=7.5)
    ax.text(i + w / 2, g + 0.01, f"{g:.2f}", ha="center", fontsize=7.5)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "fig_exec_vs_gov.png"), dpi=200)
plt.close()

# ================= FIG 4: practical-50 per-family C1 -> C4-lite (3 models) =======
# Verified from FINDINGS_practical50.md + FINDINGS_ablation_OR.md (calibration).
fam = ["T", "A", "D", "M", "R", "H"]
ds_c1 = [0.429, 0.485, 0.267, 0.312, 0.250, 0.452]
ds_c4 = [0.711, 0.690, 0.583, 0.688, 0.521, 0.688]
glm_c1 = [0.6543, 0.6564, 0.4167, 0.4792, 0.1875, 0.6767]
glm_c4 = [0.8173, 0.7824, 0.6667, 0.75, 0.7083, 0.8907]
gpt_c1 = [0.593, 0.642, 0.200, 0.146, 0.000, 0.462]
gpt_c4 = [0.765, 0.755, 0.600, 0.625, 0.521, 0.633]
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
for ax, (c1, c4, name, delta) in zip(
    axes,
    [(ds_c1, ds_c4, "DeepSeek V4-Flash", "+0.268"),
     (glm_c1, glm_c4, "GLM-5.1", "+0.245"),
     (gpt_c1, gpt_c4, "GPT-4.1", "+0.271")],
):
    x = np.arange(len(fam))
    ax.bar(x - 0.2, c1, 0.4, label="C1 static", color="#bdc3c7")
    ax.bar(x + 0.2, c4, 0.4, label="C4-lite", color="#27ae60")
    ax.set_xticks(x)
    ax.set_xticklabels(fam)
    ax.set_title(f"{name}  ($\\Delta$={delta})")
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Family (T/A/D/M/R/H)")
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Mean score")
axes[0].legend(fontsize=8)
fig.suptitle("Practical-50 (calibration): C4-lite beats the static baseline in every family on all three models", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "fig_family_bars.png"), dpi=200, bbox_inches="tight")
plt.close()

# ================= FIG 5: cross-provider mechanism effects (sign-flip) ===========
# Delta(full - cond) per provider, verified from the three ablation tables.
provs = ["DeepSeek", "GLM", "GPT-4.1"]
graph_eff = [0.079, 0.000, -0.152]   # full - no_graph  (>0 means graph helps)
repair_eff = [0.097, 0.167, -0.034]  # full - no_repair (>0 means repair helps)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
x = np.arange(len(provs))
w = 0.38
b1 = ax.bar(x - w / 2, graph_eff, w, label="Versioned-graph grounding", color="#8e44ad")
b2 = ax.bar(x + w / 2, repair_eff, w, label="Validation/repair (verification)", color="#16a085")
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(provs)
ax.set_ylabel(r"Mechanism benefit  $\Delta$(full $-$ ablated)")
ax.set_title("Mechanism value is model-dependent: graph grounding helps DeepSeek,\nis neutral on GLM, and hurts GPT-4.1 (over-defensive code)")
for bars in (b1, b2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + (0.005 if h >= 0 else -0.018),
                f"{h:+.3f}", ha="center", fontsize=7.5)
ax.legend(fontsize=8, loc="upper right")
ax.set_ylim(-0.2, 0.22)
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, "fig_crossprovider_mechanism.png"), dpi=200)
plt.close()

print("wrote 5 figures to", FIGDIR)
for f in ["fig_ablation_forest", "fig_efficiency_frontier", "fig_exec_vs_gov", "fig_family_bars", "fig_crossprovider_mechanism"]:
    p = os.path.join(FIGDIR, f + ".png")
    print(f"  {f}.png", os.path.getsize(p), "bytes")
