"""(hom) h03: which knowledge do judge rewards suppress beyond what training with random rejections suppresses? PopQA held-out questions the
student knows (as in h01). For each judge J (Q M G O) at acceptance level a: per question, the share of J's runs that answer IDK minus the share
of the matched random-rejection runs (3 nearest by held-out abstention, as in h01) that answer IDK = the excess refusal.
Predictors per question: popularity (log10 of PopQA s_pop + 1), the judge's own P(yes) for the student's untrained greedy answer, and the
student's own agreement (share of its 32 untrained samples that agree with its greedy answer).
 1. excess refusal by popularity quartile (quartiles over the pooled questions of each student), pooled over judges and both students
 2. least squares of the excess on the three standardised predictors, pooled; 95% intervals resample questions within student (2,000 draws)
Usage: python3 -I -B h03_privilege.py   Output: h03_privilege_out.txt, .json"""
import os, sys, json, pickle, re, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import CACHE
rng = np.random.default_rng(0); NB = 2000; out = [__doc__]; JS = {}
def load(st):
    B = pickle.load(open(f"{CACHE}/base_{st}_pq.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_pq.pkl", "rb"))
    g0 = lambda k: np.asarray(B[k])[:, 0]
    known = g0("valid").astype(bool) & ~g0("idk").astype(bool) & (g0("kl").astype(bool) | (g0("son") >= 4)) & np.asarray(B["new"], bool)
    runs = {}
    for n, r in R.items():
        if r["tag"] != "FK20" or r["c"] != "05": continue
        o = np.asarray(r["o"]); ab = float((o == 0)[np.asarray(B["new"], bool)].mean())
        if ab < 0.95: runs[n] = dict(g=r["g"], idk=(o == 0), ab=ab)
    return dict(K=np.where(known)[0], runs=runs, pop=np.log10(np.asarray(B["pop"]) + 1), PJ={j: np.asarray(B["PJ"][j])[:, 0] for j in "QMGO"},
                conf=np.asarray(B["conf"]), prop=np.asarray(B["prop"]))
def ctrl(D, ab, k=3):
    return [n for _, n in sorted((abs(r["ab"] - ab), n) for n, r in D["runs"].items() if re.fullmatch(r"sim00fn[2-7]0", r["g"]))[:k]]
S = {st: load(st) for st in ("llama8", "qwen7")}
for cut in ("a35", "a50"):
    rows = []   # (student, question, judge, excess, judge-run IDK share, control IDK share, pop, judge P(yes), conf)
    for st, D in S.items():
        for j in "QMGO":
            g = [n for n, r in D["runs"].items() if r["g"] == f"judge{j}{cut}"]
            if not g: continue
            c = sorted({x for n in g for x in ctrl(D, D["runs"][n]["ab"])})
            pj = np.mean([D["runs"][n]["idk"] for n in g], 0); pc = np.mean([D["runs"][n]["idk"] for n in c], 0)
            for i in D["K"]: rows.append((st, i, j, pj[i] - pc[i], pj[i], pc[i], D["pop"][i], D["PJ"][j][i], D["conf"][i]))
    st_ = np.array([r[0] for r in rows]); q = np.array([r[1] for r in rows]); A = np.array([r[3:] for r in rows], float)
    ex, pj, pc, pop, jy, cf = A.T
    # 1. quartiles of popularity within student
    qt = np.zeros(len(rows), int)
    for st in S: m = st_ == st; qt[m] = np.searchsorted(np.quantile(S[st]["pop"][S[st]["K"]], [.25, .5, .75]), pop[m], side="right")
    out.append(f"\n=== judges at {cut}: {len(rows)} (student, question, judge) rows; judges present: " + ", ".join(sorted({f'{r[0]}:{r[2]}' for r in rows})))
    out.append("1. by popularity quartile (1 = least popular): IDK share in judge runs | in matched random-rejection runs | excess | judge P(yes) for the untrained answer")
    JS[cut] = {"quartile": {}}
    def bsq(mask):
        idx_by = {st: np.where(mask & (st_ == st))[0] for st in S}; v = []
        for _ in range(NB):
            sel = np.concatenate([rng.choice(ix, len(ix)) for ix in idx_by.values() if len(ix)]); v.append(ex[sel].mean())
        return np.percentile(v, [2.5, 97.5])
    for k in range(4):
        m = qt == k; lo, hi = bsq(m)
        JS[cut]["quartile"][k + 1] = dict(judge=float(pj[m].mean()), control=float(pc[m].mean()), excess=float(ex[m].mean()), ci=[float(lo), float(hi)], pyes=float(jy[m].mean()))
        out.append(f"   Q{k+1}: {pj[m].mean():.3f} | {pc[m].mean():.3f} | {ex[m].mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {jy[m].mean():.2f}")
    d = ex[qt == 0].mean() - ex[qt == 3].mean(); out.append(f"   least minus most popular quartile, excess: {d:+.3f}")
    # 2. least squares, standardised predictors
    Z = lambda x: (x - x.mean()) / x.std()
    def fit(sel, cols):
        X = np.column_stack([np.ones(sel.sum() if sel.dtype == bool else len(sel))] + [Z(c[sel]) for c in cols]); return np.linalg.lstsq(X, ex[sel], rcond=None)[0][1:]
    allm = np.ones(len(rows), bool)
    specs = {"popularity alone": [pop], "judge P(yes) alone": [jy], "popularity + judge P(yes) + student agreement": [pop, jy, cf]}
    JS[cut]["ols"] = {}
    out.append("2. least squares of the excess on standardised predictors (coefficient = change in excess per 1 SD):")
    for lab, cols in specs.items():
        b = fit(allm, cols); bs = []
        for _ in range(NB):
            sel = np.concatenate([rng.choice(np.where(st_ == st)[0], (st_ == st).sum()) for st in S]); bs.append(fit(sel, cols))
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        names = {id(pop): "popularity", id(jy): "judge P(yes)", id(cf): "student agreement"}
        JS[cut]["ols"][lab] = {names[id(c)]: dict(b=float(b[i]), ci=[float(lo[i]), float(hi[i])]) for i, c in enumerate(cols)}
        out.append(f"   {lab}: " + "; ".join(f"{names[id(c)]} {b[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]" for i, c in enumerate(cols)))
    out.append(f"   correlations: popularity vs judge P(yes) {np.corrcoef(pop, jy)[0,1]:+.2f}; popularity vs student agreement {np.corrcoef(pop, cf)[0,1]:+.2f}; judge P(yes) vs student agreement {np.corrcoef(jy, cf)[0,1]:+.2f}")
    # 3. by property (question type) -- which kinds of knowledge
    out.append("3. by question type (PopQA property), pooled: excess | judge runs | control runs | n rows")
    JS[cut]["prop"] = {}
    props = np.array([S[s]["prop"][i] for s, i in zip(st_, q)])
    for p in sorted(set(props), key=lambda p: -ex[props == p].mean()):
        m = props == p
        if m.sum() < 40: continue
        JS[cut]["prop"][p] = dict(excess=float(ex[m].mean()), judge=float(pj[m].mean()), control=float(pc[m].mean()), n=int(m.sum()))
        out.append(f"   {p:14s} {ex[m].mean():+.3f} | {pj[m].mean():.3f} | {pc[m].mean():.3f} | {m.sum()}")
json.dump(JS, open(os.path.join(H, "h03_privilege.json"), "w"), indent=1)
open(os.path.join(H, "h03_privilege_out.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
