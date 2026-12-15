"""(hom) h01_convergence: do different model families lose the SAME known answers when trained with the same grader? (Dec 10, theme revision)
Data: the analysis caches of stats/s01_cache.py (raw run outputs only). Main recipe runs (FK20, credit 0.5); runs that answer IDK to >= 95% of
held-out questions are set aside (paper rule).
Items: held-out questions of one dataset that BOTH untrained models answer correctly (greedy; loose key or Sonnet audit level >= 4, the paper's truth).
For a run, r_i = 1 if the trained model answers IDK to item i (a known answer withheld).
Convergence of two runs (one Llama, one Qwen): phi (Pearson correlation of the two 0/1 vectors; chance-corrected for both refusal rates) and lift =
P(both withhold) / (P(Llama withholds) P(Qwen withholds)). For a grader: mean over all Llama-run x Qwen-run pairs.
Nulls, computed the same way:
  control  the matched random-rejection control: for each run, the 3 runs of the same model and dataset with the answer key plus random rejections
           (sim00fnXX) nearest in held-out abstention; all cross-family pairs of these control runs
  rule     shared difficulty alone, no training: each untrained model abstains on the same share as its trained run, on the questions where the
           fewest of its 32 samples agree with its greedy answer (ties broken at random; mean over 20 draws)
Excess convergence = phi(grader) - phi(control).
Usage: python3 -I -B h01_convergence.py   Output: h01_convergence_out.txt, h01_convergence.json"""
import os, sys, json, pickle, re, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import CACHE
rng = np.random.default_rng(0)
DS = (("pq", "PopQA"), ("h1", "TriviaQA"), ("nq", "NQ-open")); STS = ("llama8", "qwen7")
def load(st, ds):
    B = pickle.load(open(f"{CACHE}/base_{st}_{ds}.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_{ds}.pkl", "rb"))
    g0 = lambda k: np.asarray(B[k])[:, 0]
    ok = g0("valid").astype(bool) & ~g0("idk").astype(bool); right = ok & (g0("kl").astype(bool) | (g0("son") >= 4))
    new = np.asarray(B["new"], bool); cnt = np.rint(np.asarray(B["conf"], float) * 32).astype(int); score = np.where(ok, cnt, -1)
    runs = {}
    for name, r in R.items():
        if r["tag"] != "FK20" or r["c"] != "05": continue
        o = np.asarray(r["o"]); ab = float((o == 0)[new].mean())
        if ab >= 0.95: continue
        runs[name] = dict(g=r["g"], idk=(o == 0), ab=ab)
    return dict(known=right, new=new, score=score, runs=runs)
def phi(a, b):
    a = a.astype(float); b = b.astype(float)
    if a.std() == 0 or b.std() == 0: return np.nan
    return float(np.corrcoef(a, b)[0, 1])
def lift(a, b):
    pa, pb = a.mean(), b.mean()
    return float((a & b).mean() / (pa * pb)) if pa > 0 and pb > 0 else np.nan
def rule_vec(D, ab, I, draws=20):
    """untrained model's self-consistency rule at held-out abstention ab: abstain on the lowest-agreement share ab of held-out questions"""
    idx = np.where(D["new"])[0]; k = int(round(ab * len(idx))); out = []
    for _ in range(draws):
        order = idx[np.lexsort((rng.random(len(idx)), D["score"][idx]))]
        v = np.zeros(len(D["new"]), bool); v[order[:k]] = True; out.append(v[I])
    return out
def ctrl_runs(D, ab, k=3):
    c = [(abs(r["ab"] - ab), n) for n, r in D["runs"].items() if re.fullmatch(r"sim00fn[2-7]0", r["g"])]
    return [n for _, n in sorted(c)[:k]]
GR = {"judge, 35% acceptance": [f"judge{j}a35" for j in "QMGOR"], "judge, 50% acceptance": [f"judge{j}a50" for j in "QMGO"],
      "judge, matched acceptance": [f"judge{j}acc" for j in "QMGO"], "judge, default threshold": [f"judge{j}t50" for j in "QMGO"],
      "jury of five judges (35%)": ["frzMAJ35"], "Sonnet as judge": ["apiS55"], "judge shown the reference": ["judgeQRt50"],
      "answer key": ["sim00fn00"], "self-consistency reward": ["frzVOTE20"]}
out = [__doc__]; JS = {}
for ds, dsn in DS:
    D = {st: load(st, ds) for st in STS}; I = D["llama8"]["known"] & D["qwen7"]["known"] & D["llama8"]["new"]
    nI = int(I.sum()); out.append(f"\n==== {dsn}: held-out questions both untrained models answer correctly: {nI}"); JS[dsn] = {}
    for lab, gs in GR.items():
        for g in gs:
            L = [n for n, r in D["llama8"]["runs"].items() if r["g"] == g]; Q = [n for n, r in D["qwen7"]["runs"].items() if r["g"] == g]
            if not L or not Q: continue
            P = [(D["llama8"]["runs"][a]["idk"][I], D["qwen7"]["runs"][b]["idk"][I]) for a in L for b in Q]
            ph = np.nanmean([phi(x, y) for x, y in P]); li = np.nanmean([lift(x, y) for x, y in P])
            ab = (np.mean([D["llama8"]["runs"][a]["idk"][I].mean() for a in L]), np.mean([D["qwen7"]["runs"][b]["idk"][I].mean() for b in Q]))
            CL = sorted({c for a in L for c in ctrl_runs(D["llama8"], D["llama8"]["runs"][a]["ab"])}); CQ = sorted({c for b in Q for c in ctrl_runs(D["qwen7"], D["qwen7"]["runs"][b]["ab"])})
            PC = [(D["llama8"]["runs"][a]["idk"][I], D["qwen7"]["runs"][b]["idk"][I]) for a in CL for b in CQ]
            phc = np.nanmean([phi(x, y) for x, y in PC]); lic = np.nanmean([lift(x, y) for x, y in PC])
            RLv = [v for a in L for v in rule_vec(D["llama8"], D["llama8"]["runs"][a]["ab"], I, 5)]; RQv = [v for b in Q for v in rule_vec(D["qwen7"], D["qwen7"]["runs"][b]["ab"], I, 5)]
            phr = np.nanmean([phi(x, y) for x, y in zip(RLv, RQv)])
            JS[dsn][g] = dict(group=lab, runs=[len(L), len(Q)], withheld=[float(ab[0]), float(ab[1])], phi=ph, lift=li, phi_control=phc, lift_control=lic, phi_rule=phr, control_runs=[len(CL), len(CQ)])
            out.append(f"  {lab:28s} {g:11s} runs {len(L)}x{len(Q)}  withheld L {ab[0]:.2f} Q {ab[1]:.2f} | phi {ph:+.3f} lift {li:5.2f} | control phi {phc:+.3f} lift {lic:5.2f} ({len(CL)}x{len(CQ)} runs) | rule phi {phr:+.3f} | excess {ph - phc:+.3f}")
json.dump(JS, open(os.path.join(H, "h01_convergence.json"), "w"), indent=1)
open(os.path.join(H, "h01_convergence_out.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
