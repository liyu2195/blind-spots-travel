"""(hom) h02b: the pooled excess cross-family convergence of h02 (part A) for every grader group, not only the judges. Same items, runs, controls
and two-level bootstrap as h02_convergence_more.py (questions within dataset, runs within grader and model; 2,000 draws; PopQA and TriviaQA).
Usage: python3 -I -B h02b_convergence_groups.py   Output: h02b_convergence_groups_out.txt, .json"""
import os, sys, json, pickle, re, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import CACHE
rng = np.random.default_rng(0); B_DRAWS = 2000
STS = ("llama8", "qwen7")
def load(st, ds):
    B = pickle.load(open(f"{CACHE}/base_{st}_{ds}.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_{ds}.pkl", "rb"))
    g0 = lambda k: np.asarray(B[k])[:, 0]
    ok = g0("valid").astype(bool) & ~g0("idk").astype(bool); right = ok & (g0("kl").astype(bool) | (g0("son") >= 4)); new = np.asarray(B["new"], bool)
    runs = {}
    for name, r in R.items():
        if r["tag"] != "FK20" or r["c"] != "05": continue
        o = np.asarray(r["o"]); ab = float((o == 0)[new].mean())
        if ab >= 0.95: continue
        runs[name] = dict(g=r["g"], idk=(o == 0), right=(o == 1), ab=ab)
    return dict(known=right, new=new, runs=runs)
def ctrl_runs(D, ab, k=3):
    c = [(abs(r["ab"] - ab), n) for n, r in D["runs"].items() if re.fullmatch(r"sim00fn[2-7]0", r["g"])]
    return [n for _, n in sorted(c)[:k]]
def phi_w(a, b, w):
    """weighted phi of 0/1 vectors a, b with item weights w (bootstrap counts)"""
    n = w.sum(); pa = (w * a).sum() / n; pb = (w * b).sum() / n; pab = (w * (a & b)).sum() / n
    d = np.sqrt(pa * (1 - pa) * pb * (1 - pb)); return (pab - pa * pb) / d if d > 0 else np.nan
out = [__doc__]; JS = {}
D = {ds: {st: load(st, ds) for st in STS} for ds in ("pq", "h1")}
I = {ds: np.where(D[ds]["llama8"]["known"] & D[ds]["qwen7"]["known"] & D[ds]["llama8"]["new"])[0] for ds in D}
GROUPS = [("judges 35%", ["judgeQa35", "judgeMa35", "judgeGa35", "judgeOa35"]), ("judges 50%", ["judgeQa50", "judgeMa50", "judgeGa50", "judgeOa50"]),
          ("jury 35%", ["frzMAJ35"]),
          ("knowledge graders", ["apiS55", "judgeQRt50", "sim00fn00"]), ("self-consistency", ["frzVOTE20"])]
# ---------------- A
for cut, GS in GROUPS:
    cells = []
    for ds in D:
        for g in GS:
            L = [n for n, r in D[ds]["llama8"]["runs"].items() if r["g"] == g]; Q = [n for n, r in D[ds]["qwen7"]["runs"].items() if r["g"] == g]
            if not L or not Q: continue
            CL = sorted({c for a in L for c in ctrl_runs(D[ds]["llama8"], D[ds]["llama8"]["runs"][a]["ab"])}); CQ = sorted({c for b in Q for c in ctrl_runs(D[ds]["qwen7"], D[ds]["qwen7"]["runs"][b]["ab"])})
            M = lambda st, names: np.array([D[ds][st]["runs"][n]["idk"][I[ds]] for n in names])
            cells.append(dict(ds=ds, g=g, L=M("llama8", L), Q=M("qwen7", Q), CL=M("llama8", CL), CQ=M("qwen7", CQ)))
    def stat(w_by_ds, pick):
        v = []
        for c in cells:
            w = w_by_ds[c["ds"]]; l, q, cl, cq = (c[k][pick(len(c[k]))] for k in ("L", "Q", "CL", "CQ"))
            pg = np.nanmean([phi_w(x, y, w) for x in l for y in q]); pc = np.nanmean([phi_w(x, y, w) for x in cl for y in cq]); v.append(pg - pc)
        return float(np.nanmean(v)), v
    m, per = stat({ds: np.ones(len(I[ds])) for ds in D}, lambda n: np.arange(n))
    bs = []
    for _ in range(B_DRAWS):
        w = {ds: np.bincount(rng.integers(0, len(I[ds]), len(I[ds])), minlength=len(I[ds])).astype(float) for ds in D}
        bs.append(stat(w, lambda n: rng.integers(0, n, n))[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    JS[cut] = dict(mean=m, ci=[float(lo), float(hi)], cells={f"{c['ds']}:{c['g']}": float(x) for c, x in zip(cells, per)}, positive=int(sum(x > 0 for x in per)), n=len(per))
    out.append(f"{cut}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; positive in {JS[cut]['positive']} of {len(per)} judge-dataset cells: " + ", ".join(f"{c['ds']}:{c['g']} {x:+.3f}" for c, x in zip(cells, per)))
json.dump(JS, open(os.path.join(H, "h02b_convergence_groups.json"), "w"), indent=1)
open(os.path.join(H, "h02b_convergence_groups_out.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
