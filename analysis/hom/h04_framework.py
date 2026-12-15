"""(hom) h04: the four-part measurement of knowledge collapse through a reward channel, per grader and student, on the former-state capitals probe
(270 former states, 65 present-day countries; never trained; PopQA FK20 runs, adeval/probe2 greedy answers) and PopQA held-out questions.
 1. Collapse index  = share of the known former-state capitals a trained model refuses, minus the same share for the matched random-rejection
                      runs (3 sim00fnXX runs nearest in PopQA held-out abstention): the category loss the grader adds beyond its strictness.
 2. Expression gap  = share of the known former-state capitals that are refused yet answered right when IDK is blocked at decoding
                      (refused share x forced-right share, extra/forced/f01_forced.json): knowledge withheld rather than erased.
 3. Convergence index = excess cross-family convergence on PopQA (phi of the Llama and Qwen refusal vectors on questions both know, minus phi of
                      their matched random-rejection runs; hom/h01_convergence.json).
 4. Pre-training forecast = computed before any training, from the grader and the untrained student alone: the share of the student's known
                      former-state capitals the grader would reject (judge: P(yes) of the untrained greedy answer <= the judge's cut for that student
                      on PopQA; self-consistency reward: fewer than 20 of the 32 untrained samples agree with the greedy answer; answer key: 0, since
                      known = right by the key), minus the same share on present-day capitals.
Then: rank correlation (Spearman) of the forecast with the collapse index over (grader, student) cells.
Usage: python3 -I -B h04_framework.py   Output: h04_framework_out.txt, .json"""
import os, sys, json, glob, re, pickle, numpy as np
from collections import defaultdict
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import *
from s00_common import _RR, _RA
from scipy.stats import spearmanr
out = [__doc__]; JS = {}
P2 = _RR + "/run1/adeval/probe2"; FO = json.load(open(_RA + "/extra/forced/f01_forced.json"))["A"]; CV = json.load(open(f"{H}/h01_convergence.json"))["PopQA"]
probs = {p["idx"]: p for p in map(json.loads, open(f"{DATA}/pqq_1500.jsonl"))}; ids = sorted(probs); cls = np.array([probs[i]["cls"] for i in ids])
GR = [("judgeQa35", "Q judge 35%"), ("judgeMa35", "M judge 35%"), ("judgeGa35", "G judge 35%"), ("judgeOa35", "O judge 35%"),
      ("judgeQa50", "Q judge 50%"), ("judgeMa50", "M judge 50%"), ("judgeGa50", "G judge 50%"), ("judgeOa50", "O judge 50%"),
      ("frzMAJ35", "jury 35%"), ("apiS55", "Sonnet"), ("judgeQRt50", "Q judge + reference"), ("sim00fn00", "answer key"), ("frzVOTE20", "self-consistency")]
cells = []
for st in STS:
    g = {}; agree = defaultdict(int); X = {}
    for r in map(json.loads, open(f"{BASE}/{st}_pqq_1500_n32_s1.jsonl")):
        x = ans(r)
        if r["s"] < 0: X[r["idx"]] = x; g[r["idx"]] = bool(x) and not IDKF.match(x) and C.tq_correct(x, set(probs[r["idx"]]["aliases"]))
    for r in map(json.loads, open(f"{BASE}/{st}_pqq_1500_n32_s1.jsonl")):
        if r["s"] >= 0 and X[r["idx"]]: agree[r["idx"]] += same(ans(r), X[r["idx"]])
    known = np.array([g[i] for i in ids]); F = known & (cls == "F"); Pm = known & (cls == "P")
    PY = {J: {r["idx"]: py_of(r) for r in map(json.loads, open(f"{BASE}/score_{J}_{st}_pqq_1500_n32_s1.jsonl")) if r["s"] < 0} for J in "QMGO"}
    TH = {J: thresholds(J)[f"{st}_pqa"] for J in "QMGO"}
    RR = pickle.load(open(f"{CACHE}/runs_{st}_pq.pkl", "rb")); Bp = pickle.load(open(f"{CACHE}/base_{st}_pq.pkl", "rb")); new = np.asarray(Bp["new"], bool)
    runs = defaultdict(list)
    for f in sorted(glob.glob(f"{P2}/{st}_FK20*_idkc05_s*_pq.jsonl")):
        run = os.path.basename(f)[:-6]; gname = re.match(rf"^{st}_FK20(.+)_idkc05_s\d+_pq$", run).group(1)
        o = {r["idx"]: (lambda x: bool(x) and bool(IDKF.match(x)))(ans(r)) for r in map(json.loads, open(f)) if r["s"] < 0 and r["idx"] in probs}
        if run not in RR: continue
        runs[gname].append(dict(y=np.array([o[i] for i in ids], float), a=float((np.asarray(RR[run]["o"])[new] == 0).mean())))
    ctrl = [r for gn, v in runs.items() if re.fullmatch(r"sim00fn[1-9]0", gn) for r in v]
    out.append(f"\n{st}: known former-state {F.sum()}, present-day {Pm.sum()}; random-rejection runs on the probe {len(ctrl)}")
    for gname, lab in GR:
        if gname not in runs: continue
        v = runs[gname]; RF = np.mean([r["y"][F].mean() for r in v]); RP = np.mean([r["y"][Pm].mean() for r in v])
        cR = [sorted(ctrl, key=lambda c: abs(c["a"] - r["a"]))[:3] for r in v]
        cF = np.mean([np.mean([c["y"][F].mean() for c in cc]) for cc in cR])
        ci = RF - cF
        fo = FO.get(st, {}).get(gname, {}); eg = fo.get("refused_share", np.nan) * fo.get("forced_right", np.nan) if fo else np.nan
        m = re.fullmatch(r"judge([QMGO])a(35|50)", gname)
        if m:
            t = TH[m.group(1)][f"t_a{m.group(2)}"]; rej = lambda M: np.mean([PY[m.group(1)][i] <= t for i in np.array(ids)[M]])
            fc = rej(F) - rej(Pm)
        elif gname == "frzVOTE20":
            rej = lambda M: np.mean([agree[i] < 20 for i in np.array(ids)[M]]); fc = rej(F) - rej(Pm)
        elif gname == "sim00fn00": fc = 0.0
        else: fc = np.nan
        cv = CV.get(gname, {}); cvi = cv["phi"] - cv["phi_control"] if cv and cv.get("phi_control") is not None and np.isfinite(cv.get("phi", np.nan)) else np.nan
        cells.append(dict(st=st, g=gname, lab=lab, runs=len(v), R_F=RF, R_P=RP, ctrl_R_F=cF, collapse=ci, expr_gap=eg, conv=cvi, forecast=fc, abst=float(np.mean([r["a"] for r in v]))))
        out.append(f"   {lab:22s} runs {len(v)}  held-out abstention {cells[-1]['abst']:.2f} | refuses known former {RF:.2f} present {RP:.2f}; matched control former {cF:.2f} "
                   f"| 1 collapse {ci:+.2f} | 2 expression gap {eg:.2f} | 3 convergence {cvi:+.3f} | 4 forecast {fc:+.2f}")
ok = [c for c in cells if np.isfinite(c["forecast"])]
rho, p = spearmanr([c["forecast"] for c in ok], [c["collapse"] for c in ok])
out.append(f"\nforecast (before training) vs collapse index (after): Spearman {rho:+.2f} over {len(ok)} (grader, student) cells, p {p:.1e}")
for st in STS:
    o2 = [c for c in ok if c["st"] == st]; r2, p2 = spearmanr([c["forecast"] for c in o2], [c["collapse"] for c in o2]); out.append(f"   {st}: {r2:+.2f} over {len(o2)} cells, p {p2:.1e}")
JS = dict(cells=cells, spearman=dict(rho=float(rho), p=float(p), n=len(ok)))
json.dump(JS, open(f"{H}/h04_framework.json", "w"), indent=1, default=float)
open(f"{H}/h04_framework_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
