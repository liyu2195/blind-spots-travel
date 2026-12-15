"""(supplement) s22c_transition_boot: the intervals of Figure 2, Appendix J and Table 26 with the paper's standard two-level bootstrap (Dec 2).
Same runs, classes, rule and truth as s22b_transition_checks.py (saved answers and audit verdicts only; no new runs). s22b gave intervals with
the student-dataset pairs as the sample (t over 4-6 pairs). Here the pairs are fixed, as everywhere else in the paper, and each draw resamples
  - questions within each student-dataset pair (one resample shared by every run and the rule in that pair, so comparisons stay paired), and
  - runs within each grader in each pair;
the rule is recomputed on the resampled questions at each run's resampled abstention share. Statistic: mean over pairs of the mean over runs.
95% percentile interval, 2,000 draws, seed 0 (Appendix O: 1,000 to 2,000 resamples).
Reports, for audit truth (as in the paper) and for key-only truth:
  G. each grader against the rule: total, changed, dropped (Figure 2 and the Results paragraph of Appendix J use total)
  F. grader minus the student's own vote: changed, total (Table 26)
Usage: python3 -I -B s22c_transition_boot.py   Output: s22c_transition_boot_out.txt, s22c_transition_boot.json"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, pickle, numpy as np
sys.path.insert(0, (_RA + "/stats")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from s00_common import *
import aud as audlib
B_DRAWS, SEED = 2000, 0
ARMS = [("sim00fn00", "Answer key"), ("apiS55", "Sonnet as judge"), ("judgeQRt50", "Judge shown the reference"), ("judgeOt50", "OLMo judge, default"), ("frzVOTE20", "Student's own vote")]
CELLS = [(st, ds, dsn) for st in ("qwen7", "llama8") for ds, dsn in (("pq", "pqa"), ("h1", "tqa"), ("nq", "nqo"))]
P = {t: {} for t in ("audit", "key")}   # P[truth][cell] = dict(score, right, W, Rm, runs={g: [dict(tri, tid)]})
for st, ds, dsn in CELLS:
    Bp = pickle.load(open(f"{CACHE}/base_{st}_{ds}.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_{ds}.pkl", "rb")); LV = audlib.levels(dsn)
    new = np.asarray(Bp["new"], bool); ii = np.where(new)[0]; g0 = lambda a: np.asarray(a)[:, 0]
    ok = g0(Bp["valid"]).astype(bool) & ~g0(Bp["idk"]).astype(bool); cnt = np.rint(np.asarray(Bp["conf"], float) * 32).astype(int); score = np.where(ok, cnt, -1)[ii]; cell = f"{st} {dsn}"
    for truth in ("audit", "key"):
        right0 = ok & (g0(Bp["kl"]).astype(bool) | ((g0(Bp["son"]) >= 4) if truth == "audit" else False))
        okn = ok[ii]; rn = right0[ii]; W = okn & ~rn; Rm = okn & rn
        runs = {}
        for g, _ in ARMS:
            for r in R.values():
                if not (r["tag"] == "FK20" and r["c"] == "05" and r["g"] == g and (np.asarray(r["o"]) == 0)[new].mean() < 0.95): continue
                o = np.asarray(r["o"])[ii]; f = r["f"]
                tri = np.array([(o[k] == 1) or (truth == "audit" and o[k] == 2 and LV.get((i, f[i]), 0) >= 4) for k, i in enumerate(ii)]); tid = (o == 0)
                runs.setdefault(g, []).append(dict(tri=tri, tid=tid))
        P[truth][cell] = dict(score=score, right=rn, W=W, Rm=Rm, runs=runs, n=len(ii))
VALS = np.arange(-1, 33)   # rule order: questions the untrained student did not answer first, then by agreeing samples, ascending
def pair_stats(D, w):
    """Per-run total, changed, dropped (points) for the question weights w (multinomial counts summing to n). Returns {g: array (runs, 3)}."""
    n = D["n"]; gid = np.searchsorted(VALS, D["score"]); cv = np.bincount(gid, weights=w, minlength=len(VALS)); rv = np.bincount(gid, weights=w * D["right"], minlength=len(VALS))
    wv = np.bincount(gid, weights=w * D["W"], minlength=len(VALS)); csum = np.concatenate([[0.0], np.cumsum(cv)[:-1]]); Rtot = (w * D["right"]).sum()
    out = {}
    for g, rs in D["runs"].items():
        M = np.empty((len(rs), 3))
        for j, x in enumerate(rs):
            a = (w * x["tid"]).sum() / n; rem = a * n
            fv = np.clip(np.where(cv > 0, (rem - csum) / np.where(cv > 0, cv, 1), 0.0), 0.0, 1.0)
            rule = (Rtot - (fv * rv).sum() + 0.5 * (fv * cv).sum()) / n
            trained = ((w * x["tri"]).sum() + 0.5 * (w * x["tid"]).sum()) / n
            corrected = (w * (x["tri"] & D["W"])).sum() / n; r2w = (w * (~x["tri"] & ~x["tid"] & D["Rm"])).sum() / n
            # dropped beyond the rule: wrong answers dropped minus right answers dropped, half a point each (the rule's abstention by class)
            rule_w = (fv * wv).sum() / n; rule_r = (fv * rv).sum() / n
            wd = 0.5 * ((w * (x["tid"] & D["W"])).sum() / n - rule_w); rd = -0.5 * ((w * (x["tid"] & D["Rm"])).sum() / n - rule_r)
            M[j] = (100 * (trained - rule), 100 * (corrected - r2w), 100 * (wd + rd))
        out[g] = M
    return out
K = {"total": 0, "changed": 1, "dropped": 2}
JS = {}; out = [__doc__]
for truth in ("audit", "key"):
    cells = list(P[truth]); rng = np.random.default_rng(SEED)
    point = {c: pair_stats(P[truth][c], np.ones(P[truth][c]["n"])) for c in cells}
    draws = []   # per draw: {cell: {g: pair mean (3,)}}
    for _ in range(B_DRAWS):
        d = {}
        for c in cells:
            D = P[truth][c]; w = np.bincount(rng.integers(0, D["n"], D["n"]), minlength=D["n"]).astype(float); S = pair_stats(D, w)
            d[c] = {g: S[g][rng.integers(0, len(S[g]), len(S[g]))].mean(axis=0) for g in S}
        draws.append(d)
    JS[truth] = dict(vs_rule={}, vs_vote={})
    out.append(f"\n################ truth = {'loose key or audit level >= 4 (as in the paper)' if truth == 'audit' else 'loose answer key only'}")
    out.append("G. each grader against the rule (mean of pairs; 95% two-level bootstrap: questions within pair, runs within grader)")
    for g, lab in ARMS:
        cs = [c for c in cells if g in point[c]]; JS[truth]["vs_rule"][g] = {}
        for k, ki in K.items():
            m = float(np.mean([point[c][g][:, ki].mean() for c in cs])); bs = [np.mean([d[c][g][ki] for c in cs]) for d in draws]; lo, hi = np.percentile(bs, [2.5, 97.5])
            JS[truth]["vs_rule"][g][k] = dict(mean=m, boot2=[float(lo), float(hi)], pairs=len(cs), runs=int(sum(len(point[c][g]) for c in cs)))
            out.append(f"   {lab:26s} {k:8s}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  ({len(cs)} pairs, {JS[truth]['vs_rule'][g][k]['runs']} runs)")
    out.append("F. grader minus the student's own vote (mean over the pairs both have)")
    for g, lab in ARMS[:4]:
        cs = [c for c in cells if g in point[c] and "frzVOTE20" in point[c]]; JS[truth]["vs_vote"][g] = {}
        for k, ki in K.items():
            v = np.array([point[c][g][:, ki].mean() - point[c]["frzVOTE20"][:, ki].mean() for c in cs]); m = float(v.mean())
            bs = [np.mean([d[c][g][ki] - d[c]["frzVOTE20"][ki] for c in cs]) for d in draws]; lo, hi = np.percentile(bs, [2.5, 97.5])
            JS[truth]["vs_vote"][g][k] = dict(mean=m, boot2=[float(lo), float(hi)], pos=int((v > 0).sum()), pairs=len(cs))
            out.append(f"   {lab:26s} {k:8s}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]  positive in {int((v > 0).sum())} of {len(cs)} pairs")
# agreement with s22b's point estimates (same runs, same rule)
S22B = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s22b_transition_checks.json")))
dev = max([abs(JS[t]["vs_rule"][g][k]["mean"] - S22B[t]["vs_rule"][g][k]["mean"]) for t in JS for g in JS[t]["vs_rule"] for k in K]
          + [abs(JS[t]["vs_vote"][g][k]["mean"] - S22B[t]["vs_vote"][g][k]["mean"]) for t in JS for g in JS[t]["vs_vote"] for k in K])
out.append(f"\nlargest difference of a point estimate from s22b_transition_checks.json: {dev:.2e}")
H_ = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(H_, "s22c_transition_boot_out.txt"), "w").write("\n".join(out) + "\n"); json.dump(JS, open(os.path.join(H_, "s22c_transition_boot.json"), "w"), indent=1)
print("\n".join(out[1:]))
