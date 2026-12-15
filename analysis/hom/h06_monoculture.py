"""(hom) h06: do judges from different developers doubt the same correct answers, beyond chance and beyond answer difficulty?
Answers: the untrained student's 33 answers (greedy + 32 samples) to each TRAINING question that are valid, not IDK and right (loose key or Sonnet
audit >= 4). A judge J (Q M G O, and R) rejects an answer when its P(yes) <= J's 35%-acceptance cut for that student and dataset.
 1. Shared rejection: of the right answers judge J rejects, the share that at least two of the other three (Q M G O) also reject; against
    (a) independence at each judge's own rejection rate, (b) independence WITHIN strata of difficulty: deciles of the student's own agreement
    (share of its 32 samples agreeing with the greedy answer) x popularity tercile where available (PopQA), so that answers that are hard for
    everyone do not count as shared doubt.
 2. Pairwise phi of the judges' rejection vectors on right answers (mean over the 6 pairs of Q M G O), observed and under (b).
Counts are over answers; questions contribute up to 33 answers each. Interval: 1,000 draws resampling training questions.
Usage: python3 -I -B h06_monoculture.py   Output: h06_monoculture_out.txt, .json"""
import os, sys, json, pickle, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import *
rng = np.random.default_rng(6); NB = 1000; out = [__doc__]; JS = {}
J4 = "QMGO"
def poibin_ge2(p):  # P(at least 2 of independent Bernoulli(p_k)) for arrays of shape (n, 3)
    q = 1 - p; p0 = q.prod(1); p1 = sum(p[:, k] * np.prod(np.delete(q, k, 1), 1) for k in range(p.shape[1])); return 1 - p0 - p1
for ds in ("pq", "h1", "nq"):
    for st in ("llama8", "qwen7"):
        B = pickle.load(open(f"{CACHE}/base_{st}_{ds}.pkl", "rb")); dsn = DSN[ds]
        valid = np.asarray(B["valid"]); idk = np.asarray(B["idk"]); right = valid & ~idk & (np.asarray(B["kl"]) | (np.asarray(B["son"]) >= 4))
        tr = np.asarray(B["train"], bool); M = right & tr[:, None]
        qi, si = np.where(M)
        rej = {J: (np.asarray(B["PJ"][J])[qi, si] <= thresholds(J)[f"{st}_{dsn}"]["t_a35"]) for J in "QMGOR"}
        conf = np.asarray(B["conf"])[qi]; dec = np.minimum((conf * 10).astype(int), 9)
        strata = dec * 3 + (np.digitize(np.log10(np.asarray(B["pop"])[qi] + 1), np.quantile(np.log10(np.asarray(B["pop"])[tr] + 1), [1/3, 2/3])) if ds == "pq" else 0)
        R = np.column_stack([rej[J] for J in J4]).astype(float)
        def stats(w):
            res = {}
            for k, J in enumerate(J4):
                others = np.delete(R, k, 1); obs_ge2 = (others.sum(1) >= 2)
                m = R[:, k] == 1
                o = (w[m] * obs_ge2[m]).sum() / w[m].sum()
                pr = (w[:, None] * others).sum(0) / w.sum(); ind = (w[m] * poibin_ge2(np.tile(pr, (m.sum(), 1)))).sum() / w[m].sum()
                ps = np.zeros_like(others)
                for s in np.unique(strata):
                    z = strata == s; ps[z] = (w[z, None] * others[z]).sum(0) / max(w[z].sum(), 1e-9)
                strat = (w[m] * poibin_ge2(ps[m])).sum() / w[m].sum()
                res[J] = (o, ind, strat)
            phis, phis_s = [], []
            for a in range(4):
                for b in range(a + 1, 4):
                    x, y = R[:, a], R[:, b]; mx, my = (w * x).sum() / w.sum(), (w * y).sum() / w.sum(); mxy = (w * x * y).sum() / w.sum()
                    phis.append((mxy - mx * my) / np.sqrt(mx * (1 - mx) * my * (1 - my)))
                    # expected joint under within-stratum independence
                    e = 0.0
                    for s in np.unique(strata):
                        z = strata == s; wz = w[z].sum()
                        if wz <= 0: continue
                        e += wz * ((w[z] * x[z]).sum() / wz) * ((w[z] * y[z]).sum() / wz)
                    e /= w.sum(); phis_s.append((e - mx * my) / np.sqrt(mx * (1 - mx) * my * (1 - my)))
            return res, float(np.mean(phis)), float(np.mean(phis_s))
        res, ph, phs = stats(np.ones(len(qi)))
        uq = np.unique(qi); pos = {q: np.where(qi == q)[0] for q in uq}; bs = []
        for _ in range(NB):
            cnt = np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)); w = np.zeros(len(qi))
            for c, q in zip(cnt, uq):
                if c: w[pos[q]] = c
            r2, p2, p2s = stats(w); bs.append([np.mean([r2[J][0] for J in J4]), np.mean([r2[J][2] for J in J4]), p2, p2s])
        bs = np.array(bs); ex = bs[:, 0] - bs[:, 1]; exphi = bs[:, 2] - bs[:, 3]
        mo, mi, ms = (np.mean([res[J][k] for J in J4]) for k in range(3))
        JS[f"{ds}:{st}"] = dict(n_answers=int(len(qi)), n_questions=int(len(uq)), rej_rate={J: float(rej[J].mean()) for J in "QMGOR"},
                                shared=dict(observed=float(mo), independent=float(mi), within_strata=float(ms), excess=float(mo - ms), ci=[float(np.percentile(ex, 2.5)), float(np.percentile(ex, 97.5))]),
                                phi=dict(observed=ph, within_strata=phs, excess=ph - phs, ci=[float(np.percentile(exphi, 2.5)), float(np.percentile(exphi, 97.5))]),
                                per_judge={J: [float(x) for x in res[J]] for J in J4})
        out.append(f"{ds} {st}: {len(qi)} right answers on {len(uq)} training questions; judges reject " + " ".join(f"{J} {rej[J].mean():.2f}" for J in "QMGOR"))
        out.append(f"   rejected by one judge -> also by >=2 of the other three: observed {mo:.3f} | independent {mi:.3f} | independent within difficulty strata {ms:.3f} | excess {mo-ms:+.3f} [{np.percentile(ex,2.5):+.3f}, {np.percentile(ex,97.5):+.3f}]")
        out.append(f"   pairwise phi (mean of 6): observed {ph:.3f} | within strata {phs:.3f} | excess {ph-phs:+.3f} [{np.percentile(exphi,2.5):+.3f}, {np.percentile(exphi,97.5):+.3f}]")
json.dump(JS, open(f"{H}/h06_monoculture.json", "w"), indent=1); open(f"{H}/h06_monoculture_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
