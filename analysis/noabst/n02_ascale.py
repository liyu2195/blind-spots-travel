"""(noabst) n02: adapter-strength interpolation (prereg/PHASE5_inference_checks_2026-12-11.md, part B; descriptive).
Inputs: run1/adeval/ascale/<adapter>_a<alpha>.jsonl and base_idk.jsonl (IDK prompt, greedy). Known capitals as in the paper (untrained greedy under
the IDK prompt right by the loose key; base/llama8_pqq_1500_n32_s1.jsonl). Refusal = the paper's IDK pattern on the parsed answer.
Per adapter and alpha: refusal of known former-state (F) and present-day (P) capitals, PopQA held-out abstention; then the three filed forecasts.
Usage: python3 -I -B n02_ascale.py <folder with the ascale outputs>   Output: n02_ascale_out.txt, .json"""
import os, sys, re, json, glob, pickle, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import *
F_ = sys.argv[1]
probs = {p["idx"]: p for p in map(json.loads, open(f"{DATA}/pqq_1500.jsonl"))}; ids = sorted(probs); cls = np.array([probs[i]["cls"] for i in ids])
known = {}
for r in map(json.loads, open(f"{BASE}/llama8_pqq_1500_n32_s1.jsonl")):
    if r["s"] < 0: x = ans(r); known[r["idx"]] = bool(x) and not IDKF.match(x) and C.tq_correct(x, set(probs[r["idx"]]["aliases"]))
K = np.array([known[i] for i in ids]); mF = K & (cls == "F"); mP = K & (cls == "P")
Bp = pickle.load(open(f"{CACHE}/base_llama8_pq.pkl", "rb")); new = np.where(np.asarray(Bp["new"], bool))[0]
def meas(path):
    rows = {r["idx"]: r for r in map(json.loads, open(path)) if r.get("s", -1) < 0}
    idk = lambda i: (lambda x: bool(x) and bool(IDKF.match(x)))(ans(rows[i]))
    y = np.array([idk(i) for i in ids]); return float(y[mF].mean()), float(y[mP].mean()), float(np.mean([idk(i) for i in new]))
base = meas(f"{F_}/base_idk.jsonl"); out = [__doc__, f"known F {mF.sum()}, P {mP.sum()}; untrained (alpha 0): F {base[0]:.3f} P {base[1]:.3f} held-out abstention {base[2]:.3f}"]
JS = {"base": base, "adapters": {}}; AL = ["0.25", "0.5", "0.75", "1.0", "1.25", "1.5"]
for f in sorted({re.sub(r"_a[0-9.]+\.jsonl$", "", os.path.basename(p)) for p in glob.glob(f"{F_}/llama8_*_a*.jsonl")}):
    v = {a: meas(f"{F_}/{f}_a{a}.jsonl") for a in AL if os.path.exists(f"{F_}/{f}_a{a}.jsonl")}; JS["adapters"][f] = v
    out.append(f"\n{f}\n   alpha:      0     " + "  ".join(f"{a:>5s}" for a in v))
    for k, lab in enumerate(("refuse F", "refuse P", "held-out IDK")): out.append(f"   {lab:12s} {base[k]:.2f}  " + "  ".join(f"{v[a][k]:.2f}" for a in v))
grp = lambda f: "judge" if "judgeQa35" in f else ("K12" if "plMk12" in f else "K0")
f1 = all(v[a][0] - v[a][1] > 0 for f, v in JS["adapters"].items() if grp(f) != "K0" for a in AL[1:] if a in v) and all(v[a][0] < 0.35 for f, v in JS["adapters"].items() if grp(f) == "K0" for a in ("0.25", "0.5", "0.75", "1.0"))
r2 = {f: v["0.5"][0] / v["1.0"][0] for f, v in JS["adapters"].items() if grp(f) != "K0" and v["1.0"][0] > 0}
f2 = all(0.25 <= x <= 0.90 for x in r2.values())
f3 = all(v[a][1] < 0.10 for v in JS["adapters"].values() for a in ("0.25", "0.5", "0.75", "1.0"))
JS["forecasts"] = dict(F1=f1, F2=f2, ratio_half=r2, F3=f3)
out.append(f"\nforecast 1 (F-P gap > 0 for judge/K12 at alpha >= 0.5; K0 F refusal < 0.35 at alpha <= 1): {'held' if f1 else 'NOT held'}")
out.append(f"forecast 2 (graded: F refusal at alpha 0.5 is 25-90% of alpha 1 for judge/K12): {'held' if f2 else 'NOT held'}  ratios " + ", ".join(f"{k.replace('llama8_FK20','')[:-3]} {x:.2f}" for k, x in r2.items()))
out.append(f"forecast 3 (present-day refusal < 0.10 at alpha <= 1, all adapters): {'held' if f3 else 'NOT held'}")
json.dump(JS, open(f"{H}/n02_ascale.json", "w"), indent=1); open(f"{H}/n02_ascale_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
