"""(theme) Every new number of the Special Theme revision, read from the analysis outputs; writes theme_numbers.tex (one macro per number),
tabs/measure.tex (the four-measure table) and figs/theme_data.json (inputs of the two new figures). No number is typed by hand.
Sources (analysis/ of the release repository): hom/h01_convergence.json, h02_convergence_more.json, h02b_convergence_groups.json, h03_privilege.json,
h04_framework.json, h05_small.json, h06_monoculture.json; noabst/n01_noabst.json (pre-registered, as filed), n01_noabst_uniform.json (one process),
n02_ascale.json; the uniform re-evaluation outputs (per-run values for the dose figure).
Usage: python3 -I -B theme_data.py   (from paper/)"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
import json, os, re, sys, glob, numpy as np
from scipy.stats import spearmanr
A = _ROOT + "/analysis"; P = _os.path.dirname(_os.path.abspath(__file__))
J = lambda f: json.load(open(f"{A}/{f}"))
M = {}
def sg(x, d=3):  # signed number in the paper's style
    s = f"{abs(x):.{d}f}"; return ("$+$" if x > 0 else ("$-$" if x < 0 else "")) + s
def pct(x): return f"{100 * x:.0f}"
def rng_(xs, d=2, f=None):
    f = f or (lambda v: f"{v:.{d}f}"); return f"{f(min(xs))}--{f(max(xs))}"
# ---- convergence (h02b, h01, h02, h05)
G = J("hom/h02b_convergence_groups.json")
for key, name in (("judges 35%", "ConvJudgeA"), ("judges 50%", "ConvJudgeB"), ("jury 35%", "ConvJury"), ("knowledge graders", "ConvKnow"), ("self-consistency", "ConvSelf")):
    g = G[key]; M[name] = sg(g["mean"]); M[name + "Lo"] = sg(g["ci"][0]); M[name + "Hi"] = sg(g["ci"][1]); M[name + "Pos"] = str(g["positive"]); M[name + "N"] = str(g["n"])
H1 = J("hom/h01_convergence.json")
ja = [H1[d][g]["phi"] for d in ("PopQA", "TriviaQA") for g in H1[d] if re.fullmatch(r"judge[QMGO]a35", g)]
ca = [H1[d][g]["phi_control"] for d in ("PopQA", "TriviaQA") for g in H1[d] if re.fullmatch(r"judge[QMGO]a35", g)]
ra = [H1[d][g]["phi_rule"] for d in ("PopQA", "TriviaQA") for g in H1[d] if re.fullmatch(r"judge[QMGO]a35", g) and H1[d][g].get("phi_rule") is not None]
M["PhiJudgeA"] = rng_(ja); M["PhiCtrlA"] = rng_(ca); M["PhiRuleA"] = rng_(ra)
H2 = J("hom/h02_convergence_more.json")
kept = [x for ds in ("pq", "h1") for x in H2["C"][ds]["self-consistency reward"]["kept"]]
M["SelfKeptLo"], M["SelfKeptHi"] = pct(min(kept)), pct(max(kept))
M["JacPqBefore"] = f"{H2['C']['pq']['before']:.2f}"; M["JacPqSelf"] = f"{H2['C']['pq']['self-consistency reward']['jaccard']:.2f}"
M["JacTqBefore"] = f"{H2['C']['h1']['before']:.2f}"; M["JacTqSelf"] = f"{H2['C']['h1']['self-consistency reward']['jaccard']:.2f}"
S5 = J("hom/h05_small.json"); ex = [v["excess"] for v in S5.values()]
M["SmallMean"] = sg(float(np.mean(ex))); M["SmallPos"] = {5: "five", 6: "six", 4: "four", 3: "three"}[sum(e > 0 for e in ex)]; M["SmallN"] = {6: "six"}[len(ex)]; M["SmallSig"] = {2: "two", 3: "three", 1: "one"}[sum(v["ci"][0] > 0 for v in S5.values())]
# ---- monoculture (h06)
H6 = J("hom/h06_monoculture.json"); cells = list(H6.values())
M["MonoPhiObs"] = rng_([c["phi"]["observed"] for c in cells]); M["MonoPhiStrat"] = rng_([c["phi"]["within_strata"] for c in cells])
M["MonoPhiEx"] = rng_([c["phi"]["excess"] for c in cells], f=lambda v: sg(v, 2)); M["MonoPhiExLoMin"] = sg(min(c["phi"]["ci"][0] for c in cells), 2)
M["MonoSharedObs"] = rng_([c["shared"]["observed"] for c in cells], f=pct); M["MonoSharedStrat"] = rng_([c["shared"]["within_strata"] for c in cells], f=pct)
W_ = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight"}
M["MonoN"] = W_[len(cells)]
# ---- privilege (h03)
H3 = J("hom/h03_privilege.json"); q = H3["a35"]["quartile"]
M["PopQoneJ"], M["PopQoneC"], M["PopQfourJ"], M["PopQfourC"] = pct(q["1"]["judge"]), pct(q["1"]["control"]), pct(q["4"]["judge"]), pct(q["4"]["control"])
o = H3["a35"]["ols"]
M["PopCoef"] = sg(o["popularity alone"]["popularity"]["b"]); M["PopCoefLo"] = sg(o["popularity alone"]["popularity"]["ci"][0]); M["PopCoefHi"] = sg(o["popularity alone"]["popularity"]["ci"][1])
M["DoubtCoef"] = sg(o["judge P(yes) alone"]["judge P(yes)"]["b"]); M["DoubtCoefLo"] = sg(o["judge P(yes) alone"]["judge P(yes)"]["ci"][0]); M["DoubtCoefHi"] = sg(o["judge P(yes) alone"]["judge P(yes)"]["ci"][1])
full = o["popularity + judge P(yes) + student agreement"]; M["DoubtCoefFull"] = sg(full["judge P(yes)"]["b"]); M["PopCoefFull"] = sg(full["popularity"]["b"])
M["PopCoefB"] = sg(H3["a50"]["ols"]["popularity alone"]["popularity"]["b"])
# ---- four measures (h04)
H4 = J("hom/h04_framework.json"); C4 = [c for c in H4["cells"] if c["forecast"] is not None and np.isfinite(c["forecast"])]
M["FcRho"] = sg(H4["spearman"]["rho"], 2); M["FcN"] = str(H4["spearman"]["n"]); M["FcP"] = f"{H4['spearman']['p']:.0e}".replace("e-0", "\\times10^{-") + "}"
for st, nm in (("qwen7", "Q"), ("llama8", "L")):
    cc = [c for c in C4 if c["st"] == st]; r, p = spearmanr([c["forecast"] for c in cc], [c["collapse"] for c in cc]); M[f"FcRho{nm}"] = sg(r, 2); M[f"FcP{nm}"] = f"{p:.2f}"
rows = [("judgeQa35", "Qwen, 35\\%"), ("judgeMa35", "Mistral, 35\\%"), ("judgeGa35", "Gemma, 35\\%"), ("judgeOa35", "OLMo, 35\\%"),
        ("frzMAJ35", "Jury, 35\\%"), ("apiS55", "Sonnet"), ("sim00fn00", "Answer key"), ("frzVOTE20", "Self-consistency")]
cell = {(c["st"], c["g"]): c for c in H4["cells"]}; lines = []
f2 = lambda x: "--" if x is None or not np.isfinite(x) else (f"{x:.2f}".lstrip("0") if x >= 0 else "$-$" + f"{abs(x):.2f}".lstrip("0"))
for g, lab in rows:
    q_, l_ = cell.get(("qwen7", g)), cell.get(("llama8", g))
    lines.append(f"{lab} & {f2(q_['collapse'])} & {f2(l_['collapse'])} & {f2(q_['expr_gap'])} & {f2(l_['expr_gap'])} & {f2(q_['conv'])} & {f2(q_['forecast'])} & {f2(l_['forecast'])} \\\\")
open(f"{P}/tabs/measure.tex", "w").write("\n".join(lines) + "\n")
# ---- no-refusal experiment (n01 filed + uniform; n02)
F1, U1 = J("noabst/n01_noabst.json"), J("noabst/n01_noabst_uniform.json")
for tag, d in (("F", F1), ("U", U1)):
    M[f"DoneD{tag}"] = sg(d["P1"]["D1"]); M[f"DoneLo{tag}"] = sg(d["P1"]["ci90"][0]); M[f"DoneHi{tag}"] = sg(d["P1"]["ci90"][1])
    M[f"DtwoD{tag}"] = sg(d["P2"]["D2"]); M[f"DtwoLo{tag}"] = sg(d["P2"]["ci95"][0]); M[f"DtwoHi{tag}"] = sg(d["P2"]["ci95"][1])
    for arm, nm in (("K12", "Ktw"), ("K0", "Kz"), ("J", "Jd"), ("Key", "Key")): M[f"Corr{nm}{tag}"] = f"{100 * d['split'][arm]['F']['correct']:.1f}"
    for arm, nm in (("K12", "Ktw"), ("K0", "Kz")): M[f"NotCorr{nm}{tag}"] = f"{100 * (1 - d['split'][arm]['F']['correct']):.1f}"
    M[f"CorrBase{tag}"] = f"{100 * d['split']['untrained (plain)']['F']['correct']:.1f}"
    M[f"Coarse{tag}"] = f"{100 * max(d['split'][a]['F']['coarse'] for a in ('K12', 'K0', 'J', 'Key')):.0f}"
    M[f"PresentMin{tag}"] = f"{100 * min(d['split'][a]['P']['correct'] for a in ('K12', 'K0', 'J', 'Key')):.0f}"
    M[f"AccMin{tag}"] = f"{min(d['secondary'][a]['acc_new'] for a in ('K12', 'K0', 'J', 'Key')):.2f}"; M[f"AccMax{tag}"] = f"{max(d['secondary'][a]['acc_new'] for a in ('K12', 'K0', 'J', 'Key')):.2f}"
M["HolmFloor"] = "5\\times10^{-4}"
N2 = J("noabst/n02_ascale.json"); ad = N2["adapters"]; strong = [k for k in ad if "plMk0_" not in k]
M["AsQuarterF"] = rng_([ad[k]["0.25"][0] for k in strong], f=pct); M["AsQuarterIdk"] = rng_([ad[k]["0.25"][2] for k in strong], f=pct)
M["AsHalfF"] = rng_([ad[k]["0.5"][0] for k in strong], f=pct); M["AsHalfIdk"] = rng_([ad[k]["0.5"][2] for k in strong], f=pct)
M["AsHalfRatio"] = rng_([ad[k]["0.5"][0] / ad[k]["1.0"][0] for k in strong], f=pct); M["AsFullIdk"] = rng_([ad[k]["1.0"][2] for k in strong], f=pct)
M["AsKzMax"] = pct(max(v[0] for k in ad if "plMk0_" in k for v in ad[k].values())); M["AsPresentMax"] = pct(max(v[1] for k in ad for v in ad[k].values()))
M["AsNStrong"] = str(len(strong))
# ---- dose-figure data: per-run share of known former-state capitals NOT answered correctly, no-refusal arms (uniform re-evaluation)
sys.argv = ["x", "^NONE$"]; src = open(f"{A}/noabst/n01_noabst.py").read().split("runs = {}; base0")[0]
ns = {"__file__": f"{A}/noabst/n01_noabst.py"}; exec(compile(src, "n01", "exec"), ns)
U = _ROOT + "/runs/run1/rl_noabst_uniform"; dose = {}
for arm in ("plMk12", "plMk0", "judgeQa35", "sim00fn00"):
    v = [1 - float((ns["load"](f)["cat"][ns["mF"]] == 1).mean()) for f in sorted(glob.glob(f"{U}/llama8_FK20{arm}_plain_s*_pq/eval_rl_ck120.jsonl"))]; dose[arm] = v
fd = dict(noidk=dose, conv={k: G[k] for k in G}, pop={k: H3["a35"]["quartile"][k] for k in ("1", "2", "3", "4")})
json.dump(fd, open(f"{P}/figs/theme_data.json", "w"), indent=1)
with open(f"{P}/theme_numbers.tex", "w") as f:
    f.write("% generated by scripts/theme_data.py from the analysis outputs; do not edit by hand\n")
    for k, v in M.items(): f.write(f"\\newcommand{{\\N{k}}}{{{v}}}\n")
print(len(M), "macros;", "dose:", {k: [round(x, 3) for x in v] for k, v in dose.items()})
for k, v in M.items(): print(f"  {k} = {v}")
