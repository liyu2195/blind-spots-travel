"""All figures of the December revision (r2), drawn from the same analysis outputs as before with one style and one colour code:
  blue    reference-free judges            aqua    the self-consistency reward        grey   graders that know the answers
  orange  the comparison category (present-day capitals; questions that are not dates)  black  verdict-edited graders and the random control
  filled marker = Llama, open marker = Qwen (where both models share a panel).
Main text: fig_capitals (1), fig_vote (2), fig_dose (3), fig_dates (4, new). Appendix: fig_round, fig_ladder, fig_cut.
Figures are drawn at their printed width (column 3.03 in, page 6.30 in), so the type is the size it has on the page.
Inputs: fig1_data.json; supplement/s18_fix_ceiling.json, s22c_transition_boot.json, s21_cut_and_calibration.json, s5_return_by_cut.json;
fam_fix/e15_count_dose.json, e16_caricature.json, e9b_forced_out.txt; fix_ladder/out/ladder_*; addendum/a04_dose_seeds.json, a05_dates_runs.json,
tables/nq_dates.csv. Usage: python3 -I -B make_figs_r2.py"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import json, csv, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
BLUE, ORANGE, AQUA, GREY, INK, INK2, GRID, BAND = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985", "#0b0b0b", "#52514e", "#e7e6e1", "#f3f2ee"
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "DejaVu Serif"], "font.size": 8, "axes.edgecolor": "#b9b8b3",
                     "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.labelsize": 8, "legend.fontsize": 7.2})
COLW, PAGEW = 3.03, 6.30
W = _RA; S = f"{W}/supplement"; FF = f"{W}/fam_fix"; AD = f"{W}/addendum"
def clean(ax, grid=None):
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=2)
    if grid: ax.grid(axis=grid, color=GRID, linewidth=0.5, zorder=0)
def save(fig, name):   # no cropping: every figure keeps the canvas it was drawn on, so that it prints at the size it was designed for
    fig.savefig(f"figs/{name}.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 1: capitals refused, by grader (fig1_data.json, written by fig1_data.py)
F1 = json.load(open("fig1_data.json"))
GROUPS = [("Graders that know the answers", [("Answer key", "sim00fn00", "sim00fn00", GREY), ("Sonnet as judge", "apiS55", "apiS55", GREY), ("Judge shown the reference", "judgeQRt50", "judgeQRt50", GREY)]),
          ("No labels, no judge", [("Self-consistency reward", "frzVOTE20", "frzVOTE20", AQUA)]),
          ("Reference-free judges, matched acceptance", [("Gemma judge", "judgeGa50", "judgeGacc", BLUE), ("OLMo judge", "judgeOa50", "judgeOacc", BLUE), ("Mistral judge", "judgeMa50", "judgeMacc", BLUE), ("Qwen judge", "judgeQa50", "judgeQacc", BLUE)]),
          ("Reference-free judges, 35% acceptance", [("OLMo judge", "judgeOa35", "judgeOa35", BLUE), ("Gemma judge", "judgeGa35", "judgeGa35", BLUE), ("Mistral judge", "judgeMa35", "judgeMa35", BLUE), ("Qwen judge", "judgeQa35", "judgeQa35", BLUE),
                                                     ("Majority of five judges", "frzMAJ35", "frzMAJ35", BLUE)])]
ypos, ylab, heads, y0 = [], [], [], 0.0
for gname, rows_ in GROUPS:
    heads.append((y0, gname)); y0 -= 0.95
    for r in rows_: ypos.append((y0, r)); ylab.append(r[0]); y0 -= 1.0
    y0 -= 0.45
fig, axes = plt.subplots(1, 2, figsize=(PAGEW, 3.30), sharey=True, gridspec_kw={"wspace": 0.06, "left": 0.30, "right": 0.995, "top": 0.87, "bottom": 0.125})
for ax, (ti, st, col) in zip(axes, (("Qwen2.5-7B", "qwen7", 1), ("Llama-3.1-8B", "llama8", 2))):
    for y, r in ypos:
        d = F1[st][r[col]]
        ax.barh(y, d["F"], height=0.66, color=r[3], zorder=2)
        ax.plot([d["ctrlF"], d["ctrlF"]], [y - 0.44, y + 0.44], color=INK, linewidth=1.1, zorder=3, solid_capstyle="butt")
        ax.scatter(d["P"], y, s=13, color=ORANGE, zorder=4, edgecolor="white", linewidth=0.5)
        ax.text(max(d["F"], d["ctrlF"]) + 0.03, y, f"{round(d['F'] * 100):d}%", va="center", ha="left", fontsize=7, color=INK)
        ax.text(1.33, y, f"{round(d['abst'] * 100):d}%", va="center", ha="right", fontsize=7, color=INK2)
    ax.text(1.33, 0.05, "abstains", va="center", ha="right", fontsize=6.8, color=INK2, style="italic")
    ax.set_xlim(0, 1.35); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "25", "50", "75", "100%"]); ax.set_title(ti, fontsize=8.5, pad=4)
    ax.set_ylim(y0 + 0.7, 0.6); ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0)
axes[0].set_yticks([y for y, _ in ypos]); axes[0].set_yticklabels(ylab, fontsize=7.5)
for y, gname in heads: axes[0].text(0.004, y, gname, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData), ha="left", va="center", fontsize=7.5, style="italic", color=INK)
fig.text(0.65, 0.012, "Former-state capitals known before training and refused after it (held-out questions)", ha="center", fontsize=8)
fig.legend(handles=[Patch(color=BLUE, label="reference-free judge"), Patch(color=AQUA, label="self-consistency reward"), Patch(color=GREY, label="grader that knows the answers"),
                    Line2D([], [], marker="|", color=INK, markersize=8, markeredgewidth=1.1, linestyle="None", label="matched random-rejection control"),
                    Line2D([], [], marker="o", color="w", markerfacecolor=ORANGE, markersize=5, label="present-day capitals")],
           loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=5, frameon=False, fontsize=7.0, handlelength=1.1, columnspacing=1.0, handletextpad=0.4)
fig.savefig("figs/fig_capitals.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: gold reward minus the self-consistency baseline (s18 section C; intervals s22c)
S18 = json.load(open(f"{S}/s18_fix_ceiling.json")); S22C = json.load(open(f"{S}/s22c_transition_boot.json"))
cells = ["qwen7 pqa", "qwen7 tqa", "qwen7 nqo", "llama8 pqa", "llama8 tqa", "llama8 nqo"]
G = [("Answer key", "sim00fn00", GREY), ("Sonnet as judge", "apiS55", GREY), ("Judge shown the reference", "judgeQRt50", GREY), ("Self-consistency reward", "frzVOTE20", AQUA)]
fig, ax = plt.subplots(figsize=(COLW, 1.92)); fig.subplots_adjust(left=0.415, right=0.985, top=0.865, bottom=0.285); yy = np.arange(len(G))[::-1]
ax.axvline(0, color=INK2, linewidth=0.8, zorder=1)
for yi, (lab, g, colr) in zip(yy, G):
    v = [(c, 100 * S18[c]["C"][g][0]) for c in cells if g in S18[c]["C"]]; m = np.mean([x for _, x in v])
    for c, x in v: ax.scatter(x, yi, s=24, marker="o", facecolor=colr if c.startswith("llama8") else "white", edgecolor=colr, linewidth=1.0, zorder=3)
    bv = S22C["audit"]["vs_rule"][g]["total"]; assert abs(bv["mean"] - m) < 0.05, (g, bv["mean"], m); ci = bv["boot2"]
    ax.plot(ci, [yi - 0.28, yi - 0.28], color=INK, linewidth=0.9, zorder=4, solid_capstyle="butt")
    for e in ci: ax.plot([e, e], [yi - 0.35, yi - 0.21], color=INK, linewidth=0.9, zorder=4)
    ax.plot([m, m], [yi - 0.37, yi + 0.3], color=INK, linewidth=1.6, zorder=4); ax.text(3.45, yi, f"{m:+.1f}".replace("-", "−"), va="center", ha="right", fontsize=7.5, color=INK)
ax.set_yticks(yy); ax.set_yticklabels([g[0] for g in G]); ax.set_xlim(-3.1, 3.5); ax.set_ylim(-0.62, len(G) - 0.4); ax.set_xticks([-3, -2, -1, 0, 1, 2]); ax.set_xticklabels(["−3", "−2", "−1", "0", "+1", "+2"])
ax.set_xlabel("Gold reward minus the self-consistency\nbaseline at equal abstention (points)")
ax.grid(axis="x", color=GRID, linewidth=0.5, zorder=0); ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(length=0)
fig.legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=INK2, markeredgecolor=INK2, markersize=4.6, label="Llama"), Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK2, markersize=4.6, label="Qwen"),
                    Line2D([], [], color=INK, linewidth=1.6, label="mean, 95% interval")], loc="upper center", bbox_to_anchor=(0.6, 1.01), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.2)
save(fig, "fig_vote")

# ---------------------------------------------------------------- Figure 3: rejected training answers vs refusal of the unseen category (e15; verdict edits a04)
E15 = json.load(open(f"{FF}/e15_count_dose.json"))
R = [r for r in E15 if r["label"].startswith("judge ")]; V = [r for r in E15 if "frzVOTE" in r["label"]]
fig, ax = plt.subplots(figsize=(COLW, 2.75)); fig.subplots_adjust(left=0.165, right=0.975, top=0.975, bottom=0.335)
ax.axvspan(-0.6, 2.5, color=BAND, zorder=0); ax.axvspan(6.5, 12.6, color=BAND, zorder=0)
rng = np.random.default_rng(3)
for r in R:
    ax.scatter(r["kF"] + rng.uniform(-0.12, 0.12), r["RF"], s=22, marker="o", facecolor=BLUE if r["st"] == "llama8" else "white", edgecolor=BLUE, linewidth=1.0, zorder=3)
for r in V: ax.scatter(r["kF"], r["RF"], s=20, marker="x", color=AQUA, linewidth=1.1, zorder=2)
PD = {(r["st"], r["arm"]): r for r in json.load(open(f"{AD}/a04_dose_seeds.json"))["rows"] if r.get("runs")}
for st, ls in (("llama8", "-"), ("qwen7", (0, (4, 2)))):
    ks = [k for k in (0, 4, 8, 12) if (st, f"Mk{k}") in PD]; ys = [PD[(st, f"Mk{k}")]["RF"] for k in ks]
    ax.plot(ks, ys, color=INK, linewidth=1.4, linestyle=ls, marker="o", markersize=3.4, markerfacecolor=INK if st == "llama8" else "white", markeredgecolor=INK, zorder=5)
    for k in ks: ax.plot([k, k], [PD[(st, f"Mk{k}")]["RFmin"], PD[(st, f"Mk{k}")]["RFmax"]], color=INK, linewidth=0.7, zorder=4)
ax.set_xlim(-0.6, 12.6); ax.set_ylim(-0.03, 1.04); ax.set_xticks(range(0, 13, 2)); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_yticklabels(["0", "25", "50", "75", "100%"])
ax.set_xlabel("Correct former-state training answers rejected (of 12)"); ax.set_ylabel("Unseen former-state capitals refused")
clean(ax)
ax.text(0.95, 0.955, "2 or fewer", ha="center", va="center", fontsize=6.8, color=INK2); ax.text(9.55, 0.045, "7 or more", ha="center", va="center", fontsize=6.8, color=INK2)
h = [Line2D([], [], color=INK, linewidth=1.4, marker="o", markersize=3.4, label="verdict-edited grader, Llama"),
     Line2D([], [], color=INK, linewidth=1.4, linestyle=(0, (4, 2)), marker="o", markersize=3.4, markerfacecolor="white", label="verdict-edited grader, Qwen"),
     Line2D([], [], marker="o", color="w", markerfacecolor=BLUE, markeredgecolor=BLUE, markersize=4.6, label="judge, Llama"),
     Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=BLUE, markersize=4.6, label="judge, Qwen"),
     Line2D([], [], marker="x", color=AQUA, linestyle="", markersize=4.6, markeredgewidth=1.1, label="self-consistency reward")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, handletextpad=0.4, labelspacing=0.3, columnspacing=1.2, borderpad=0.1, handlelength=2.2)
save(fig, "fig_dose")

# ---------------------------------------------------------------- Figure 4 (new): date questions on NQ-open (a05_dates_runs.json; the cells of Table "dates")
RUNS = json.load(open(f"{AD}/a05_dates_runs.json")); CSV = list(csv.DictReader(open(f"{AD}/tables/nq_dates.csv")))
def cell(st, g):
    allv = [RUNS[k] for k in sorted(RUNS) if k.startswith(f"{st}|True|{g}|")]; v = [x for x in allv if (x[4] + x[5]) / 750 < 0.95]
    return dict(runs=len(v), dates=sum(x[0] for x in v) / sum(x[1] for x in v), other=sum(x[2] for x in v) / sum(x[3] for x in v)) if v else None
JUD = [("judgeMa35", "Mistral judge", "M"), ("judgeRa35", "Granite judge", "R"), ("judgeGa35", "Gemma judge", "G"), ("judgeQa35", "Qwen judge", "Q"), ("judgeOa35", "OLMo judge", "O")]
def excess(j):   # how much more often the judge rejects right date answers than other right answers in training, mean of the two models
    rr = [x for x in CSV if x["judge"] == j and x["cut"] == "a35" and x["truth"] == "audit"]; assert len(rr) == 2
    return float(np.mean([float(x["right_training_answers_rejected_when"]) - float(x["right_training_answers_rejected_other"]) for x in rr]))
ex = [excess(j) for _, _, j in JUD]; assert ex == sorted(ex, reverse=True), ex          # the rows are in the order the caption states
DROWS = [("Judges at 35% acceptance", [(g, n, BLUE) for g, n, _ in JUD]),
         ("Other graders", [("apiS55", "Sonnet as judge", GREY), ("sim00fn00", "Answer key", GREY), ("frzVOTE20", "Self-consistency reward", AQUA)])]
ypos, heads, y0 = [], [], 0.0
for gname, rows_ in DROWS:
    heads.append((y0, gname)); y0 -= 0.95
    for r in rows_: ypos.append((y0, r)); y0 -= 1.0
    y0 -= 0.4
fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.42), sharey=True, gridspec_kw={"wspace": 0.12, "left": 0.385, "right": 0.985, "top": 0.855, "bottom": 0.175})
DATES = {}
for ax, (ti, st) in zip(axes, (("Llama", "llama8"), ("Qwen", "qwen7"))):
    for y, (g, name, colr) in ypos:
        c = cell(st, g); DATES[f"{st}|{g}"] = c
        ax.plot([c["other"], c["dates"]], [y, y], color="#b9b8b3", linewidth=1.3, zorder=2, solid_capstyle="round")
        ax.scatter(c["dates"], y, s=34, color=colr, zorder=3, edgecolor="white", linewidth=0.6)
        ax.scatter(c["other"], y, s=13, color=ORANGE, zorder=4, edgecolor="white", linewidth=0.5)
    ax.set_xlim(-0.05, 1.05); ax.set_xticks([0, 0.5, 1.0]); ax.set_xticklabels(["0", "50", "100"]); ax.set_xticks([0.25, 0.75], minor=True); ax.set_title(ti, fontsize=8.5, pad=3)
    ax.set_ylim(y0 + 0.75, 0.55); ax.grid(axis="x", which="both", color=GRID, linewidth=0.5, zorder=0); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(length=0, which="both")
axes[0].set_yticks([y for y, _ in ypos]); axes[0].set_yticklabels([r[1] for _, r in ypos], fontsize=7.5)
for y, gname in heads: axes[0].text(0.008, y, gname, transform=matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData), ha="left", va="center", fontsize=7.5, style="italic", color=INK)
fig.text(0.685, 0.02, "Known held-out questions refused (%)", ha="center", fontsize=8)
fig.legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=BLUE, markersize=6, label="date questions"), Line2D([], [], marker="o", color="w", markerfacecolor=ORANGE, markersize=4.4, label="other questions")],
           loc="upper center", bbox_to_anchor=(0.6, 1.01), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.4)
fig.savefig("figs/fig_dates.pdf"); plt.close(fig)
json.dump(DATES, open("figs/fig_dates_data.json", "w"), indent=1)

# ---------------------------------------------------------------- Appendix: the model against its own judge (e16_caricature.json)
C = json.load(open(f"{FF}/e16_caricature.json"))
fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.95), sharey=True, gridspec_kw={"wspace": 0.1, "left": 0.165, "right": 0.98, "top": 0.9, "bottom": 0.235})
for ax, st, ti in zip(axes, ("qwen7", "llama8"), ("Qwen", "Llama")):
    ax.plot([0, 1], [0, 1], color="#b9b8b3", linewidth=0.7, zorder=1, label="judge = model")
    Sx = [c for c in C if c["st"] == st]
    ax.scatter([c["jrejF"] for c in Sx], [c["mF"] for c in Sx], s=22, color=BLUE, zorder=3, edgecolor="white", linewidth=0.5, label="former states")
    ax.scatter([c["jrejP"] for c in Sx], [c["mP"] for c in Sx], s=20, marker="s", color=ORANGE, zorder=3, edgecolor="white", linewidth=0.5, label="present-day countries")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50", "100"]); ax.set_title(ti, fontsize=8.5, pad=3); clean(ax)
axes[0].set_yticks([0, 0.5, 1]); axes[0].set_yticklabels(["0", "50", "100"]); axes[0].set_ylabel("Trained model refuses (%)")
fig.text(0.57, 0.02, "Judge itself rejects (unseen correct answers, %)", ha="center", fontsize=8)
hh, ll = axes[0].get_legend_handles_labels(); axes[0].legend(hh[1:] + hh[:1], ll[1:] + ll[:1], loc="upper left", frameon=False, handletextpad=0.3, borderpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.03, 1.03), handlelength=1.2, fontsize=6.8)
save(fig, "fig_round")

# ---------------------------------------------------------------- Appendix: tightening one judge (Llama, Qwen judge, PopQA)
CUTS = ("t50", "acc", "a50", "a35")
S5 = {(r["st"], r["ds"], r["g"]): r for r in json.load(open(f"{S}/s5_return_by_cut.json"))}
LD = {c: json.load(open(f"{W}/fix_ladder/out/ladder_{c}_final_{'1117d' if c == 'acc' else '1117b'}.json"))[c]["costs"]["Q|llama8|pq"] for c in CUTS}
E15D = {(e["st"], e["label"]): e for e in E15}
wrong = [100 * S5[("llama8", "pq", f"judgeQ{c}")]["wrong"] for c in CUTS]; key_wrong = 100 * S5[("llama8", "pq", "sim00fn00")]["wrong"]
withheld = [LD[c]["RW"][0] for c in CUTS]; hacks = [LD[c]["R1"][0] for c in CUTS]; refF = [100 * E15D[("llama8", f"judge Q {c}")]["RF"] for c in CUTS]
_t = open(f"{FF}/e9b_forced_out.txt").read(); _blk = _t[_t.index("== llama8 pq"):]
forced = [100 * float(re.search(r"judge Q %s \(.*?key or audit ([\d.]+)" % k, _blk).group(1)) for k in ("t50", "key", "a50", "a35")]
print("ladder values: wrong", [round(x, 1) for x in wrong], "key", round(key_wrong, 1), "withheld", [round(x, 1) for x in withheld], "refF", [round(x, 1) for x in refF], "hacks", [round(x, 1) for x in hacks], "forced", [round(x, 1) for x in forced])
xs = np.arange(4); lab = [f"{n}\n({v:.0f}%)" for n, v in zip(("default\nthreshold", "matched\naccept.", "50%\naccept.", "35%\naccept."), forced)]
fig, ax = plt.subplots(figsize=(COLW, 2.5)); fig.subplots_adjust(left=0.135, right=0.985, top=0.975, bottom=0.255)
for v, c, m in ((refF, BLUE, "o"), (withheld, AQUA, "s"), (wrong, ORANGE, "^"), (hacks, GREY, "D")): ax.plot(xs, v, color=c, marker=m, markersize=4.5, linewidth=1.6, zorder=3)
ax.text(3.1, 98, "former-state\ncapitals refused (%)", fontsize=6.8, va="center"); ax.text(3.1, 41.4, "right answers\nwithheld", fontsize=6.8, va="center")
ax.text(-0.26, wrong[0] + 11, "wrong answers\ngiven", fontsize=6.8, va="bottom", ha="left"); ax.text(3.1, -5, "paid wrong answers\ninstalled (training)", fontsize=6.8, va="center")
ax.axhline(key_wrong, color=INK2, linewidth=0.6, zorder=1); ax.text(3.1, key_wrong + 1.0, f"answer key:\n{key_wrong:.0f} wrong", fontsize=6.6, va="bottom", color=INK2)
ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=6.8); ax.set_xlim(-0.3, 4.5); ax.set_ylim(-8, 104); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Per 100 questions"); ax.set_xlabel("Judge's acceptance level (share of right answers it must reject)", fontsize=7.5)
clean(ax, "y"); save(fig, "fig_ladder")

# ---------------------------------------------------------------- Appendix: where the agreement threshold sits (s21)
S21 = json.load(open(f"{S}/s21_cut_and_calibration.json"))
fig, ax = plt.subplots(figsize=(COLW, 2.05)); fig.subplots_adjust(left=0.175, right=0.985, top=0.965, bottom=0.255); ax.axvspan(-2, 12, color=BAND, zorder=0); ax.axhline(0, color=INK2, linewidth=0.8, zorder=1)
for a in S21["arms"]:
    x, yv = a["dist"], 100 * a["diff"]
    ax.plot([x, x], [100 * a["lo"], 100 * a["hi"]], color=AQUA, linewidth=0.7, zorder=2)
    ax.scatter(x, yv, s=24, marker="o", facecolor=AQUA if a["cell"].startswith("llama8") else "white", edgecolor=AQUA, linewidth=1.0, zorder=3)
ax.set_xlim(-11.5, 25.5); ax.set_ylim(-13.5, 7.5); ax.set_xticks([-10, -5, 0, 5, 10, 15, 20, 25]); ax.set_xticklabels(["−10", "−5", "0", "5", "10", "15", "20", "25"]); ax.set_yticks([-10, -5, 0, 5]); ax.set_yticklabels(["−10", "−5", "0", "5"])
ax.set_xlabel("Agreement threshold minus the model's calibration point\n(samples of 32)", fontsize=7.5); ax.set_ylabel("Self-consistency reward minus\nanswer key (gold reward, points)", fontsize=7.5)
ax.text(5, -12.3, "matches the key", ha="center", fontsize=7, color=INK2); ax.text(-6.8, -12.3, "too lenient", ha="center", fontsize=7, color=INK2); ax.text(19, -12.3, "too strict", ha="center", fontsize=7, color=INK2)
clean(ax)
ax.legend(handles=[Line2D([], [], marker="o", color="w", markerfacecolor=AQUA, markeredgecolor=AQUA, markersize=4.6, label="Llama"), Line2D([], [], marker="o", color="w", markerfacecolor="white", markeredgecolor=AQUA, markersize=4.6, label="Qwen")],
          loc="upper right", bbox_to_anchor=(1.0, 1.04), ncol=1, frameon=False, handletextpad=0.3, labelspacing=0.3)
save(fig, "fig_cut")
print("figures written")
