"""Appendix L table of the different-judge check (h07_crossjudge.json): excess phi and excess joint refusal for each pair of judges.
Usage: python3 -I -B gen_cross_table.py   (from paper/)"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
import json
J = json.load(open(_ROOT + "/analysis/hom/h07_crossjudge.json"))
N = ["Qwen", "Mistral", "Gemma", "OLMo"]
def f3(x): s = f"{abs(x):.2f}".lstrip("0"); return ("$-$" if x < 0 and float(s) != 0 else "") + s
def f1(x): s = f"{abs(x):.1f}"; return ("$-$" if x < 0 and float(s) != 0 else "") + s
def iv(v, ci, f, sign=True): return (("$+$" if v > 0 else "") if sign else "") + f(v) + " [" + f(ci[0]) + ", " + f(ci[1]) + "]"
rows = []
for a in N:
    cells = [a]
    for k in ("phi", "joint"):
        for b in N:
            v = J["pairs"][f"{a}|{b}"][k]; s = f3(v) if k == "phi" else f1(v)
            cells.append(f"\\textit{{{s}}}" if a == b else s)
    rows.append(" & ".join(cells) + " \\\\")
rows.append("\\midrule")
o, d = J["off"], J["diag"]
rows.append(f"Different judges & \\multicolumn{{4}}{{c}}{{{iv(o['phi'], o['phi_ci'], f3)}}} & \\multicolumn{{4}}{{c}}{{{iv(o['joint'], o['joint_ci'], f1)}}} \\\\")
rows.append(f"Same judge & \\multicolumn{{4}}{{c}}{{{iv(d['phi'], d['phi_ci'], f3)}}} & \\multicolumn{{4}}{{c}}{{{iv(d['joint'], d['joint_ci'], f1)}}} \\\\")
open(_os.path.dirname(_os.path.abspath(__file__)) + "/tabs/hom_cross.tex", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
