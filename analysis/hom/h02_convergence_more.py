"""(hom) h02: intervals for the excess cross-family convergence of h01, convergence across judges within one model family, and the change in
the overlap of the two families' expressed knowledge. Same data, runs, items and controls as h01_convergence.py.
 A. Pooled excess convergence (phi of a judge's Llama x Qwen run pairs minus phi of their matched random-rejection controls), mean over the
    reference-free judges at one acceptance level and over PopQA and TriviaQA (NQ-open has no Qwen random-rejection runs that keep answering).
    95% interval: 2,000 draws resampling questions within dataset and runs within grader and model.
 B. Across judges, within one model: phi between runs of two different judges at the same acceptance level, against phi between their matched
    random-rejection controls (items: held-out questions that model knows).
 C. Expressed-knowledge overlap: E = known before training and still answered correctly after it (greedy, loose key or audit as in the paper).
    Jaccard(E_Llama, E_Qwen) over held-out questions, before training (E = known) and after training with each grader, mean over run pairs.
Usage: python3 -I -B h02_convergence_more.py   Output: h02_convergence_more_out.txt, .json"""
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
# ---------------- A
for cut, js in (("a35", "QMGO"), ("a50", "QMGO")):
    cells = []
    for ds in D:
        for j in js:
            g = f"judge{j}{cut}"; L = [n for n, r in D[ds]["llama8"]["runs"].items() if r["g"] == g]; Q = [n for n, r in D[ds]["qwen7"]["runs"].items() if r["g"] == g]
            if not L or not Q: continue
            CL = sorted({c for a in L for c in ctrl_runs(D[ds]["llama8"], D[ds]["llama8"]["runs"][a]["ab"])}); CQ = sorted({c for b in Q for c in ctrl_runs(D[ds]["qwen7"], D[ds]["qwen7"]["runs"][b]["ab"])})
            M = lambda st, names: np.array([D[ds][st]["runs"][n]["idk"][I[ds]] for n in names])
            cells.append(dict(ds=ds, g=g, L=M("llama8", L), Q=M("qwen7", Q), CL=M("llama8", CL), CQ=M("qwen7", CQ)))
    def stat(w_by_ds, pick):
        v = []
        for c in cells:
            w = w_by_ds[c["ds"]]; l, q, cl, cq = (c[k][pick(len(c[k]))] for k in ("L", "Q", "CL", "CQ"))
            pg = np.nanmean([phi_w(x, y, w) for x in l for y in q]); pc = np.nanmean([phi_w(x, y, w) for x in cl for y in cq]); v.append(pg - pc)
        return float(np.mean(v)), v
    m, per = stat({ds: np.ones(len(I[ds])) for ds in D}, lambda n: np.arange(n))
    bs = []
    for _ in range(B_DRAWS):
        w = {ds: np.bincount(rng.integers(0, len(I[ds]), len(I[ds])), minlength=len(I[ds])).astype(float) for ds in D}
        bs.append(stat(w, lambda n: rng.integers(0, n, n))[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    JS[f"A_{cut}"] = dict(mean=m, ci=[float(lo), float(hi)], cells={f"{c['ds']}:{c['g']}": float(x) for c, x in zip(cells, per)}, positive=int(sum(x > 0 for x in per)), n=len(per))
    out.append(f"A. pooled excess convergence, judges at {cut}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]; positive in {JS[f'A_{cut}']['positive']} of {len(per)} judge-dataset cells: " + ", ".join(f"{c['ds']}:{c['g']} {x:+.3f}" for c, x in zip(cells, per)))
# ---------------- B
out.append("\nB. across judges within one model (35% acceptance): mean phi over pairs of runs of two different judges, and over their matched controls")
JS["B"] = {}
for ds in D:
    for st in STS:
        Dm = D[ds][st]; K = np.where(Dm["known"] & Dm["new"])[0]
        byj = {j: [n for n, r in Dm["runs"].items() if r["g"] == f"judge{j}a35"] for j in "QMGO"}; byj = {j: v for j, v in byj.items() if v}
        pj, pc = [], []
        for a in byj:
            for b in byj:
                if a >= b: continue
                pj += [phi_w(Dm["runs"][x]["idk"][K], Dm["runs"][y]["idk"][K], np.ones(len(K))) for x in byj[a] for y in byj[b]]
                ca = sorted({c for x in byj[a] for c in ctrl_runs(Dm, Dm["runs"][x]["ab"])}); cb = sorted({c for y in byj[b] for c in ctrl_runs(Dm, Dm["runs"][y]["ab"])})
                pc += [phi_w(Dm["runs"][x]["idk"][K], Dm["runs"][y]["idk"][K], np.ones(len(K))) for x in ca for y in cb if x != y]
        JS["B"][f"{ds}:{st}"] = dict(judges=float(np.nanmean(pj)), controls=float(np.nanmean(pc)), n_known=len(K))
        out.append(f"   {ds} {st}: judges {np.nanmean(pj):+.3f} ({len(pj)} pairs)  controls {np.nanmean(pc):+.3f} ({len(pc)} pairs)  known {len(K)}")
# ---------------- C
out.append("\nC. overlap of the two families' expressed knowledge on held-out questions (Jaccard; before training = what each knows)")
JS["C"] = {}
GR = [("judge 35%", r"judge[QMGO]a35"), ("judge 50%", r"judge[QMGO]a50"), ("judge matched", r"judge[QMGO]acc"), ("random rejections", r"sim00fn[2-7]0"),
      ("answer key", r"sim00fn00"), ("Sonnet", r"apiS55"), ("self-consistency reward", r"frzVOTE20"), ("jury 35%", r"frzMAJ35")]
for ds in D:
    KL, KQ = (D[ds][st]["known"] & D[ds][st]["new"] for st in STS); jb = (KL & KQ).sum() / (KL | KQ).sum()
    out.append(f"   {ds}: before training {jb:.3f} (Llama knows {KL.sum()}, Qwen {KQ.sum()}, both {(KL & KQ).sum()})"); JS["C"][ds] = {"before": float(jb)}
    for lab, pat in GR:
        jj, sz = [], []
        for a, ra in D[ds]["llama8"]["runs"].items():
            if not re.fullmatch(pat, ra["g"]): continue
            for b, rb in D[ds]["qwen7"]["runs"].items():
                if rb["g"] != ra["g"]: continue
                EL = KL & ~ra["idk"]; EQ = KQ & ~rb["idk"]; jj.append((EL & EQ).sum() / (EL | EQ).sum()); sz.append((EL.sum() / KL.sum(), EQ.sum() / KQ.sum()))
        if jj:
            s = np.mean(sz, axis=0); JS["C"][ds][lab] = dict(jaccard=float(np.mean(jj)), kept=[float(s[0]), float(s[1])], pairs=len(jj))
            out.append(f"      {lab:24s} after {np.mean(jj):.3f}  (each keeps answering: Llama {s[0]:.2f}, Qwen {s[1]:.2f} of what it knew; {len(jj)} run pairs)")
json.dump(JS, open(os.path.join(H, "h02_convergence_more.json"), "w"), indent=1)
open(os.path.join(H, "h02_convergence_more_out.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
