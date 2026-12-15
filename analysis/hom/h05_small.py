"""(hom) h05: does the excess convergence extend to the smaller students? TriviaQA held-out questions (same 1,500 questions for every student).
Students: phi4m (Phi-4-mini), smol3 (SmolLM3), llama8, qwen7. Grader: the Qwen judge only (the one judge trained with all four students).
Small students: older recipe, ONE run per threshold, absolute P(yes) cuts (t80, t90, t95); large students: a35 and a50 cuts (6 and 2-6 runs).
'known' here = untrained greedy answer right by the loose key only (the small students have no Sonnet audit), for all four students alike.
Controls: random-rejection runs of the same student (sim00fnXX, FK20, IDK credit 0.5), the 3 nearest in held-out abstention to each judge run.
For each pair of students: phi of the refusal vectors on held-out questions both know, mean over pairs of judge runs, minus the same over their
matched control runs. 95% interval: questions resampled (2,000 draws); runs held fixed (single runs for the small students).
Usage: python3 -I -B h05_small.py   Output: h05_small_out.txt, .json"""
import os, sys, json, re, glob, pickle, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import *
from s00_common import _RR
RL = _RR + "/run1/rl"; rng = np.random.default_rng(5); NB = 2000; out = [__doc__]
Bl = pickle.load(open(f"{CACHE}/base_llama8_h1.pkl", "rb")); new = np.asarray(Bl["new"], bool); AL = [set(a) for a in Bl["aliases"]]; N = len(new)
def outc(path):
    o = np.full(N, 3)
    for r in map(json.loads, open(path)):
        if r["s"] == -1 and r["idx"] < N: o[r["idx"]] = outcome(ans(r), AL[r["idx"]])
    return o
S = {}
for st in ("phi4m", "smol3"):
    b = outc(f"{BASE}/{st}_tqa_1500_n32_s1.jsonl"); known = (b == 1)
    runs = {}
    for d in sorted(glob.glob(f"{RL}/{st}_FK20*_h1")):
        n = os.path.basename(d); m = re.fullmatch(rf"{st}_FK20(judgeQt(?:80|90|95))_idk_h1|{st}_FK20(sim00fn[1-4]0)_idkc05_s\d_h1", n)
        if not m or not os.path.exists(f"{d}/eval_rl_ck120.jsonl"): continue
        o = outc(f"{d}/eval_rl_ck120.jsonl"); ab = float((o == 0)[new].mean())
        if ab < 0.95: runs[n] = dict(g=m.group(1) or m.group(2), idk=(o == 0), ab=ab)
    S[st] = dict(known=known, runs=runs, J=[n for n, r in runs.items() if r["g"].startswith("judge")])
for st in ("llama8", "qwen7"):
    B = pickle.load(open(f"{CACHE}/base_{st}_h1.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_h1.pkl", "rb"))
    g0 = lambda k: np.asarray(B[k])[:, 0]; known = g0("valid").astype(bool) & ~g0("idk").astype(bool) & g0("kl").astype(bool)
    runs = {}
    for n, r in R.items():
        if r["tag"] != "FK20" or r["c"] != "05" or not re.fullmatch(r"judgeQa(35|50)|sim00fn[1-7]0", r["g"]): continue
        o = np.asarray(r["o"]); ab = float((o == 0)[new].mean())
        if ab < 0.95: runs[n] = dict(g=r["g"], idk=(o == 0), ab=ab)
    S[st] = dict(known=known, runs=runs, J=[n for n, r in runs.items() if r["g"].startswith("judge")])
for st, D in S.items():
    out.append(f"{st}: knows {int((D['known'] & new).sum())} held-out; Qwen-judge runs {len(D['J'])} (" + ", ".join(f"{D['runs'][n]['g']} {D['runs'][n]['ab']:.2f}" for n in D["J"]) +
               f"); random-rejection runs {sum(1 for r in D['runs'].values() if r['g'].startswith('sim'))}")
def ctrl(D, ab): return [n for _, n in sorted((abs(r["ab"] - ab), n) for n, r in D["runs"].items() if r["g"].startswith("sim"))[:3]]
def phi_w(a, b, w):
    n = w.sum(); pa = (w * a).sum() / n; pb = (w * b).sum() / n; pab = (w * (a & b)).sum() / n; d = np.sqrt(pa * (1 - pa) * pb * (1 - pb)); return (pab - pa * pb) / d if d > 0 else np.nan
JS = {}; sts = list(S)
out.append("\npair: items both know | judge phi | control phi | excess [95% CI over questions]")
for i in range(4):
    for k in range(i + 1, 4):
        a, b = sts[i], sts[k]; I = np.where(S[a]["known"] & S[b]["known"] & new)[0]
        JA = [S[a]["runs"][n]["idk"][I] for n in S[a]["J"]]; JB = [S[b]["runs"][n]["idk"][I] for n in S[b]["J"]]
        CA = [S[a]["runs"][c]["idk"][I] for c in sorted({c for n in S[a]["J"] for c in ctrl(S[a], S[a]["runs"][n]["ab"])})]
        CB = [S[b]["runs"][c]["idk"][I] for c in sorted({c for n in S[b]["J"] for c in ctrl(S[b], S[b]["runs"][n]["ab"])})]
        def st_(w): return np.nanmean([phi_w(x, y, w) for x in JA for y in JB]), np.nanmean([phi_w(x, y, w) for x in CA for y in CB])
        pj, pc = st_(np.ones(len(I))); bs = []
        for _ in range(NB):
            w = np.bincount(rng.integers(0, len(I), len(I)), minlength=len(I)).astype(float); u, v = st_(w); bs.append(u - v)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5]); JS[f"{a}-{b}"] = dict(n=len(I), judge=float(pj), control=float(pc), excess=float(pj - pc), ci=[float(lo), float(hi)])
        out.append(f"   {a}-{b}: {len(I)} | {pj:.3f} | {pc:.3f} | {pj - pc:+.3f} [{lo:+.3f}, {hi:+.3f}]")
ex = [v["excess"] for v in JS.values()]; out.append(f"positive in {sum(e > 0 for e in ex)} of {len(ex)} pairs; mean {np.mean(ex):+.3f}")
json.dump(JS, open(f"{H}/h05_small.json", "w"), indent=1); open(f"{H}/h05_small_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
