"""(theme) Appendix tables of the Special Theme revision, generated from the analysis outputs (same sources as theme_data.py).
Writes tabs/hom_mono.tex, hom_conv.tex, hom_small.tex, pop_quart.tex, pop_ols.tex, noidk.tex, ascale.tex.  Usage: python3 -I -B gen_theme_app.py   (from paper/)"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
import json, os, re, numpy as np
A = _ROOT + "/analysis"; P = _os.path.dirname(_os.path.abspath(__file__))
J = lambda f: json.load(open(f"{A}/{f}")); W = lambda n, rows: open(f"{P}/tabs/{n}.tex", "w").write("\n".join(rows) + "\n")
def s3(x, d=3):
    if x is None or not np.isfinite(x): return "--"
    v = f"{abs(x):.{d}f}".lstrip("0") if abs(x) < 1 else f"{abs(x):.{d}f}"; return ("$-$" if x < 0 else ("$+$" if x > 0 else "")) + v
def u3(x, d=2):
    if x is None or not np.isfinite(x): return "--"
    if x < 0: return "$-$" + f"{abs(x):.{d}f}".lstrip("0")
    return f"{x:.{d}f}".lstrip("0") if x < 1 else f"{x:.{d}f}"
DS = {"pq": "PopQA", "h1": "TriviaQA", "nq": "NQ-open"}; ST = {"llama8": "Llama", "qwen7": "Qwen"}
# monoculture
H6 = J("hom/h06_monoculture.json"); rows = []
for k, c in H6.items():
    ds, st = k.split(":")
    rows.append(f"{DS[ds]} & {ST[st]} & {format(c['n_answers'], ',').replace(',', '{,}')} & {u3(c['phi']['observed'])} & {u3(c['phi']['within_strata'])} & {s3(c['phi']['excess'], 2)} [{s3(c['phi']['ci'][0], 2)}, {s3(c['phi']['ci'][1], 2)}] & {u3(c['shared']['observed'])} & {u3(c['shared']['within_strata'])} \\\\")
W("hom_mono", rows)
# convergence per judge cell (h01) and groups (h02b)
H1 = J("hom/h01_convergence.json"); NM = {"Q": "Qwen", "M": "Mistral", "G": "Gemma", "O": "OLMo"}; rows = []
for ds in ("PopQA", "TriviaQA"):
    for cut, lab in (("a35", "35\\%"), ("a50", "50\\%")):
        for j in "QMGO":
            g = H1[ds].get(f"judge{j}{cut}")
            if not g or g.get("phi") is None or not np.isfinite(g["phi"]) or g.get("phi_control") is None: continue
            rows.append(f"{ds} & {NM[j]}, {lab} & {g['runs'][0]}/{g['runs'][1]} & {u3(g['phi'])} & {u3(g['phi_control'])} & {u3(g.get('phi_rule'))} & {s3(g['phi'] - g['phi_control'])} \\\\")
    for gname, lab in (("frzMAJ35", "Jury of five, 35\\%"), ("apiS55", "Sonnet"), ("judgeQRt50", "Qwen judge + reference"), ("sim00fn00", "Answer key"), ("frzVOTE20", "Self-consistency")):
        g = H1[ds].get(gname)
        if not g or g.get("phi") is None or not np.isfinite(g["phi"]) or g.get("phi_control") is None or not np.isfinite(g["phi_control"]): continue
        rows.append(f"{ds} & {lab} & {g['runs'][0]}/{g['runs'][1]} & {u3(g['phi'])} & {u3(g['phi_control'])} & {u3(g.get('phi_rule'))} & {s3(g['phi'] - g['phi_control'])} \\\\")
    rows.append("\\midrule")
W("hom_conv", rows[:-1])
S5 = J("hom/h05_small.json"); NMS = {"phi4m": "Phi-4-mini", "smol3": "SmolLM3", "llama8": "Llama", "qwen7": "Qwen"}
W("hom_small", [f"{NMS[k.split('-')[0]]}--{NMS[k.split('-')[1]]} & {v['n']} & {u3(v['judge'])} & {u3(v['control'])} & {s3(v['excess'])} [{s3(v['ci'][0])}, {s3(v['ci'][1])}] \\\\" for k, v in S5.items()])
# popularity
H3 = J("hom/h03_privilege.json"); rows = []
for cut, lab in (("a35", "35\\%"), ("a50", "50\\%")):
    for q in ("1", "2", "3", "4"):
        v = H3[cut]["quartile"][q]; ql = {"1": "least popular", "4": "most popular"}.get(q, q)
        rows.append(f"{lab if q == '1' else ''} & {ql} & {u3(v['judge'])} & {u3(v['control'])} & {s3(v['excess'])} [{s3(v['ci'][0])}, {s3(v['ci'][1])}] & {u3(v['pyes'])} \\\\")
W("pop_quart", rows); rows = []
for cut, lab in (("a35", "35\\%"), ("a50", "50\\%")):
    o = H3[cut]["ols"]
    for spec, sl in (("popularity alone", "popularity alone"), ("judge P(yes) alone", "judge confidence alone"), ("popularity + judge P(yes) + student agreement", "all three")):
        cells = []
        for var in ("popularity", "judge P(yes)", "student agreement"):
            v = o[spec].get(var); cells.append("" if v is None else f"{s3(v['b'])} [{s3(v['ci'][0])}, {s3(v['ci'][1])}]")
        rows.append(f"{lab if spec == 'popularity alone' else ''} & {sl} & " + " & ".join(cells) + " \\\\")
W("pop_ols", rows)
# no-refusal runs
F1, U1 = J("noabst/n01_noabst.json"), J("noabst/n01_noabst_uniform.json"); rows = []
for arm, lab in (("untrained (plain)", "Untrained"), ("K0", "Verdict-edited, twelve accepted"), ("K12", "Verdict-edited, twelve rejected"), ("J", "Qwen judge, 35\\%"), ("Key", "Answer key")):
    f, u = F1["split"][arm], U1["split"][arm]
    rows.append(f"{lab} & {100*f['F']['correct']:.1f} & {100*u['F']['correct']:.1f} & {100*u['F']['coarse']:.1f} & {100*u['F']['substituted']:.1f} & {100*u['F']['other']:.1f} & {100*u['P']['correct']:.1f} & {u3(U1['secondary'][arm]['acc_new'])} \\\\")
W("noidk", rows)
# adapter strength
N2 = J("noabst/n02_ascale.json"); AL = ["0.25", "0.5", "0.75", "1.0", "1.25", "1.5"]; ad = N2["adapters"]; b = N2["base"]; rows = []
grp = {"Strict Qwen judge (3)": [k for k in ad if "judgeQa35" in k], "Twelve rejected (2)": [k for k in ad if "plMk12" in k], "Twelve accepted (1)": [k for k in ad if "plMk0_" in k]}
for g, ks in grp.items():
    for i, lab in ((0, "former-state refused"), (1, "present-day refused"), (2, "held-out abstention")):
        vals = [b[i]] + [np.mean([ad[k][a][i] for k in ks]) for a in AL]
        rows.append(f"{g if i == 0 else ''} & {lab} & " + " & ".join(u3(v) for v in vals) + " \\\\")
    rows.append("\\addlinespace")
W("ascale", rows[:-1]); print("tables written")
