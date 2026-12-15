"""(hom) h07: excess cross-family convergence when Llama and Qwen are trained with DIFFERENT developers' strict judges.
Pre-registered bar: PREREG_cross_judge_convergence_2026-12-13.md (filed 2026-12-13 02:38 UTC, before this script was run).
Same items, runs, controls and two-level bootstrap as h02b_convergence_groups.py (Section 5):
  items  = held-out questions both untrained models answer correctly (PopQA 420, TriviaQA 399);
  runs   = main recipe (FK20, credit 0.5), held-out abstention < 0.95; judges Q, M, G, O at 35% acceptance;
  controls = for each run, the 3 random-rejection runs (sim00fn[2-7]0) of the same model and dataset nearest in held-out abstention.
Cell (dataset, J, K): Llama runs trained with J against Qwen runs trained with K.
  excess phi   = mean phi over Llama-J x Qwen-K run pairs  minus  mean phi over their control pairs (union of controls of each side);
  excess joint = mean share of items refused by both models, same contrast (percentage points).
Pooled = equal-weight mean over the 24 off-diagonal cells; per pair = mean over the two datasets.
Bootstrap: 2,000 draws, seed 0; questions resampled within dataset; runs resampled within (dataset, model, grader), shared by all cells
that use them; control runs resampled within each run set's control union.
The diagonal (J = K) is recomputed by the same code as a check against Section 5 (+0.114).
Usage: python3 -I -B h07_crossjudge.py   Output: h07_crossjudge_out.txt, h07_crossjudge.json"""
import os, sys, json, pickle, re, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import CACHE
rng = np.random.default_rng(0); B_DRAWS = 2000
STS = ("llama8", "qwen7"); JUDGES = ["judgeQa35", "judgeMa35", "judgeGa35", "judgeOa35"]; NAME = dict(zip(JUDGES, ["Qwen", "Mistral", "Gemma", "OLMo"]))
def load(st, ds):
    B = pickle.load(open(f"{CACHE}/base_{st}_{ds}.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_{ds}.pkl", "rb"))
    g0 = lambda k: np.asarray(B[k])[:, 0]
    ok = g0("valid").astype(bool) & ~g0("idk").astype(bool); right = ok & (g0("kl").astype(bool) | (g0("son") >= 4)); new = np.asarray(B["new"], bool)
    runs = {}
    for name, r in R.items():
        if r["tag"] != "FK20" or r["c"] != "05": continue
        o = np.asarray(r["o"]); ab = float((o == 0)[new].mean())
        if ab >= 0.95: continue
        runs[name] = dict(g=r["g"], idk=(o == 0), ab=ab)
    return dict(known=right, new=new, runs=runs)
def ctrl_runs(D, ab, k=3):
    c = [(abs(r["ab"] - ab), n) for n, r in D["runs"].items() if re.fullmatch(r"sim00fn[2-7]0", r["g"])]
    return [n for _, n in sorted(c)[:k]]
D = {ds: {st: load(st, ds) for st in STS} for ds in ("pq", "h1")}
I = {ds: np.where(D[ds]["llama8"]["known"] & D[ds]["qwen7"]["known"] & D[ds]["llama8"]["new"])[0] for ds in D}
# run sets: S[(ds, st, g)] = (matrix of the grader's runs, matrix of their control union)
S = {}
for ds in D:
    for st in STS:
        for g in JUDGES:
            names = [n for n, r in D[ds][st]["runs"].items() if r["g"] == g]
            if not names: continue
            ctr = sorted({c for a in names for c in ctrl_runs(D[ds][st], D[ds][st]["runs"][a]["ab"])})
            M = lambda ns: np.array([D[ds][st]["runs"][n]["idk"][I[ds]] for n in ns], dtype=float)
            S[(ds, st, g)] = (M(names), M(ctr), len(names), len(ctr))
def pair_stats(X, Y, w):
    """mean weighted phi and mean weighted joint-refusal share over all row pairs of X (nx x n) and Y (ny x n)"""
    n = w.sum(); pa = X @ w / n; pb = Y @ w / n; pab = (X * w) @ Y.T / n
    d = np.sqrt(np.outer(pa * (1 - pa), pb * (1 - pb)))
    with np.errstate(invalid="ignore", divide="ignore"): ph = np.where(d > 0, (pab - np.outer(pa, pb)) / d, np.nan)
    return np.nanmean(ph), pab.mean()
CELLS = [(ds, J, K) for ds in D for J in JUDGES for K in JUDGES if (ds, "llama8", J) in S and (ds, "qwen7", K) in S]
def compute(w, pick):
    out = {}
    for ds, J, K in CELLS:
        XL, CL, nl, ncl = S[(ds, "llama8", J)]; XQ, CQ, nq, ncq = S[(ds, "qwen7", K)]
        il, icl = pick[(ds, "llama8", J)]; iq, icq = pick[(ds, "qwen7", K)]
        pg, jg = pair_stats(XL[il], XQ[iq], w[ds]); pc, jc = pair_stats(CL[icl], CQ[icq], w[ds])
        out[(ds, J, K)] = (pg - pc, 100 * (jg - jc), pg, pc, 100 * jg, 100 * jc)
    return out
def summarize(res):
    off = [k for k in res if k[1] != k[2]]; dia = [k for k in res if k[1] == k[2]]
    pairs = {}
    for J in JUDGES:
        for K in JUDGES:
            ks = [k for k in res if k[1] == J and k[2] == K]
            if ks: pairs[(J, K)] = (float(np.mean([res[k][0] for k in ks])), float(np.mean([res[k][1] for k in ks])))
    return dict(off_phi=float(np.mean([res[k][0] for k in off])), off_joint=float(np.mean([res[k][1] for k in off])),
                dia_phi=float(np.mean([res[k][0] for k in dia])), dia_joint=float(np.mean([res[k][1] for k in dia])), pairs=pairs)
ident = {k: (np.arange(v[2]), np.arange(v[3])) for k, v in S.items()}
point = compute({ds: np.ones(len(I[ds])) for ds in D}, ident); P = summarize(point)
bs = []
for _ in range(B_DRAWS):
    w = {ds: np.bincount(rng.integers(0, len(I[ds]), len(I[ds])), minlength=len(I[ds])).astype(float) for ds in D}
    pick = {k: (rng.integers(0, v[2], v[2]), rng.integers(0, v[3], v[3])) for k, v in S.items()}
    bs.append(summarize(compute(w, pick)))
ci = lambda key: [float(x) for x in np.nanpercentile([b[key] for b in bs], [2.5, 97.5])]
pci = lambda J, K, i: [float(x) for x in np.nanpercentile([b["pairs"][(J, K)][i] for b in bs], [2.5, 97.5])]
offpairs = [(J, K) for (J, K) in P["pairs"] if J != K]; npos = sum(P["pairs"][p][0] > 0 for p in offpairs)
lo, hi = ci("off_phi"); passed = P["off_phi"] > 0 and lo > 0 and npos >= 9
out = [__doc__, f"items: PopQA {len(I['pq'])}, TriviaQA {len(I['h1'])}; runs per (dataset, model, judge): " + ", ".join(f"{k[0]}:{k[1]}:{NAME[k[2]]} {v[2]} (controls {v[3]})" for k, v in sorted(S.items())),
       "", f"CHECK same-judge diagonal (Section 5 reports +0.114): excess phi {P['dia_phi']:+.3f} {ci('dia_phi')}; excess joint refusal {P['dia_joint']:+.1f} pp {ci('dia_joint')}",
       f"PRIMARY different-judge pairs (12 pairs, 24 cells): pooled excess phi {P['off_phi']:+.3f} [{lo:+.3f}, {hi:+.3f}]; positive in {npos} of {len(offpairs)} pairs",
       f"         excess joint refusal {P['off_joint']:+.1f} pp {ci('off_joint')}",
       f"BAR (pooled > 0 with 95% interval excluding 0, and >= 9 of 12 pairs positive): {'PASSES' if passed else 'FAILS'}", "", "per pair (Llama judge x Qwen judge; mean over PopQA and TriviaQA):"]
for (J, K) in sorted(P["pairs"], key=lambda p: (p[0] != p[1], JUDGES.index(p[0]), JUDGES.index(p[1]))):
    a, b = P["pairs"][(J, K)]; out.append(f"  {NAME[J]:8s} x {NAME[K]:8s}{' (same judge)' if J == K else '             '} excess phi {a:+.3f} {pci(J, K, 0)}  excess joint {b:+.1f} pp {pci(J, K, 1)}")
out.append(""); out.append("per cell (dataset, Llama judge, Qwen judge): excess phi | phi judges, phi controls | joint refusal judges, controls (%)")
for k in CELLS:
    v = point[k]; out.append(f"  {k[0]} {NAME[k[1]]:8s} x {NAME[k[2]]:8s} {v[0]:+.3f} | {v[2]:.3f} {v[3]:.3f} | {v[4]:.1f} {v[5]:.1f}")
JS = dict(items={ds: len(I[ds]) for ds in D}, diag=dict(phi=P["dia_phi"], phi_ci=ci("dia_phi"), joint=P["dia_joint"], joint_ci=ci("dia_joint")),
          off=dict(phi=P["off_phi"], phi_ci=[lo, hi], joint=P["off_joint"], joint_ci=ci("off_joint"), positive=npos, n_pairs=len(offpairs), passed=bool(passed)),
          pairs={f"{NAME[J]}|{NAME[K]}": dict(phi=a, phi_ci=pci(J, K, 0), joint=b, joint_ci=pci(J, K, 1)) for (J, K), (a, b) in P["pairs"].items()},
          cells={f"{k[0]}|{NAME[k[1]]}|{NAME[k[2]]}": list(map(float, point[k])) for k in CELLS})
json.dump(JS, open(os.path.join(H, "h07_crossjudge.json"), "w"), indent=1)
open(os.path.join(H, "h07_crossjudge_out.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
