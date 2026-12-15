"""(theme) The two figures that are new or changed in the Special Theme revision.
fig_dose.pdf  : r2's dose figure (same inputs: fam_fix/e15_count_dose.json for the judge and self-consistency points, addendum/a04_dose_seeds.json for the
                verdict-edited lines), plus the two verdict-edited graders trained without an "I don't know" option (Llama, three runs each; share of
                the known unseen former-state capitals not answered correctly, from figs/theme_data.json).
fig_shared.pdf: (a) excess cross-family convergence by grader group with 95% intervals (hom/h02b); (b) refusal of known held-out PopQA answers by
                popularity quartile, judges at 35% acceptance against their matched random-rejection runs (hom/h03).
Usage: python3 -I -B make_fig_theme.py   (from paper/, after theme_data.py)"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, GREEN, GREY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 8, "axes.edgecolor": "#b9b8b3",
                     "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})
A = _ROOT + "/analysis"; TD = json.load(open("figs/theme_data.json"))
# ---------------- dose
E = json.load(open(f"{A}/fam_fix/e15_count_dose.json")); R = [r for r in E if r["label"].startswith("judge ")]; V = [r for r in E if "frzVOTE" in r["label"]]
PD = {(r["st"], r["arm"]): r for r in json.load(open(f"{A}/addendum/a04_dose_seeds.json"))["rows"] if r.get("runs")}
fig, ax = plt.subplots(figsize=(3.03, 2.0))
ax.axvspan(-0.6, 2.5, color="#f3f2ee", zorder=0); ax.axvspan(6.5, 12.6, color="#f3f2ee", zorder=0)
ax.text(-0.4, 1.0, "2 or fewer", ha="left", va="top", fontsize=7, color=INK2); ax.text(10.6, 0.07, "7 or more", ha="center", va="bottom", fontsize=7, color=INK2)
rng = np.random.default_rng(3)
for r in R:
    fill = r["st"] == "llama8"; ax.scatter(r["kF"] + rng.uniform(-0.12, 0.12), r["RF"], s=26, marker="o", facecolor=BLUE if fill else "white", edgecolor=BLUE, linewidth=1.0, zorder=3)
for r in V: ax.scatter(r["kF"], r["RF"], s=22, marker="x", color=GREEN, linewidth=1.1, zorder=2)
for st, ls in (("llama8", "-"), ("qwen7", (0, (4, 2)))):
    ks = [k for k in (0, 4, 8, 12) if (st, f"Mk{k}") in PD]; ys = [PD[(st, f"Mk{k}")]["RF"] for k in ks]
    ax.plot(ks, ys, color=INK, linewidth=1.4, linestyle=ls, marker="o", markersize=3.2, markerfacecolor=INK if st == "llama8" else "white", markeredgecolor=INK, zorder=4)
    for k in ks: ax.plot([k, k], [PD[(st, f"Mk{k}")]["RFmin"], PD[(st, f"Mk{k}")]["RFmax"]], color=INK, linewidth=0.7, zorder=4)
ax.text(12.35, PD[("llama8", "Mk12")]["RF"], "Llama", fontsize=7, color=INK, va="center", ha="left")
ax.text(12.35, PD[("qwen7", "Mk12")]["RF"] - 0.02, "Qwen", fontsize=7, color=INK, va="center", ha="left")
ax.set_xlim(-0.6, 12.6); ax.set_ylim(-0.03, 1.03); ax.set_xticks(range(0, 13, 2)); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("Correct former-state training answers rejected (of 12)"); ax.set_ylabel("Unseen former-state capitals refused")
ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
h = [Line2D([], [], color=INK, linewidth=1.4, marker="o", markersize=3.2, label="verdict-edited grader"),
     Line2D([], [], color="w", marker="o", markerfacecolor=BLUE, markeredgecolor=BLUE, markersize=5, label="judge, Llama"),
     Line2D([], [], marker="x", color=GREEN, linestyle="", markersize=5, label="self-consistency reward"),
     Line2D([], [], color="w", marker="o", markerfacecolor="white", markeredgecolor=BLUE, markersize=5, label="judge, Qwen")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=6.8, handletextpad=0.4, labelspacing=0.35, columnspacing=1.0, borderpad=0.1)
fig.savefig("figs/fig_dose.pdf", bbox_inches="tight"); plt.close(fig)
# ---------------- twelve (new Figure 1): the twelve verdicts with a grader as lenient as the answer key (Llama, PopQA, three runs each)
Q = json.load(open(f"{A}/fix_planted/p05_score_qacc.json"))["runs"]
fig = plt.figure(figsize=(3.03, 1.34)); ax = fig.add_axes([0.40, 0.31, 0.57, 0.64])
rows = [("12", "all twelve rejected", 0), ("0", "all twelve accepted", 1)]
for key, lab, y in rows:
    rf = [r["RF"] for r in Q[key]]; ab = np.mean([r["abst"] for r in Q[key]]); m = np.mean(rf)
    ax.plot([0, 1], [y, y], color="#e6e5e1", linewidth=0.8, zorder=0)
    ax.scatter(rf, [y] * len(rf), s=30, color=INK if key == "12" else "white", edgecolor=INK, linewidth=1.0, zorder=3)
    ax.plot([m, m], [y - 0.24, y + 0.24], color=INK2, linewidth=2.0, zorder=4)
    ax.text(m, y + 0.3, f"{round(100 * m)}%", ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
    ax.text(-0.05, y + 0.1, lab, ha="right", va="center", fontsize=8.5, color=INK)
    ax.text(-0.05, y - 0.27, f"abstains on {round(100 * ab)}% overall", ha="right", va="center", fontsize=7.5, color=INK2)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.55, 1.7); ax.set_yticks([])
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("Unseen former-state capitals refused", fontsize=8.5)
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=2, labelsize=8)
fig.savefig("figs/fig_twelve.pdf"); plt.close(fig)
# ---------------- shared
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.03, 1.72), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
G = TD["conv"]; order = [("judges 35%", "Judges, 35%", BLUE), ("judges 50%", "Judges, 50%", BLUE), ("jury 35%", "Jury of five", BLUE),
                         ("knowledge graders", "Key, Sonnet,\nref. judge", GREY), ("self-consistency", "Self-\nconsistency", GREEN)]
for i, (k, lab, c) in enumerate(order):
    y = len(order) - 1 - i; g = G[k]; a1.plot(g["ci"], [y, y], color=c, linewidth=1.2); a1.scatter([g["mean"]], [y], s=18, color=c, zorder=3)
a1.axvline(0, color=INK2, linewidth=0.6); a1.set_yticks(range(len(order))); a1.set_yticklabels([o[1] for o in order][::-1], fontsize=7.4)
a1.set_xlim(-0.27, 0.27); a1.set_xticks([-0.2, 0, 0.2]); a1.set_xticklabels(["$-$.2", "0", "+.2"]); a1.set_xlabel("Excess convergence ($\\phi$)", fontsize=7.6)
a1.spines[["top", "right"]].set_visible(False); a1.tick_params(length=2, labelsize=7.4); a1.set_title("(a) Llama and Qwen withhold alike", fontsize=7.6, loc="left", x=-0.8)
P = TD["pop"]; x = np.arange(1, 5)
a2.plot(x, [P[str(i)]["judge"] for i in x], color=BLUE, marker="o", markersize=3.5, linewidth=1.2, label="judges, 35%")
a2.plot(x, [P[str(i)]["control"] for i in x], color=GREY, marker="s", markersize=3.2, linewidth=1.2, linestyle=(0, (3, 1.5)), label="random rejection")
a2.set_xticks(x); a2.set_xticklabels(["least", "2", "3", "most"], fontsize=7.4); a2.set_xlabel("Popularity quartile", fontsize=7.6)
a2.set_ylim(0, 0.8); a2.set_yticks([0, 0.25, 0.5, 0.75]); a2.set_yticklabels(["0", "25", "50", "75%"]); a2.set_ylabel("Known answers withheld", fontsize=7.6)
a2.spines[["top", "right"]].set_visible(False); a2.tick_params(length=2, labelsize=7.4); a2.legend(frameon=False, fontsize=7, loc="lower left", handlelength=1.6)
a2.set_title("(b) Less popular facts go either way", fontsize=7.6, loc="left")
fig.savefig("figs/fig_shared.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote figs/fig_dose.pdf, figs/fig_twelve.pdf, figs/fig_shared.pdf")
