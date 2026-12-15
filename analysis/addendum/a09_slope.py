"""(addendum) a09_slope: one slope for "kinds whose training answers go unpaid are the kinds the student gives up", with the paper's conventions.
Cells = PopQA run of the main recipe x relation type. x = share of the type's known training questions on which the run's grader pays fewer than half
of the untrained student's sampled answers; y = share of the type's known held-out questions that the trained student refuses. The slope is the
least-squares coefficient of y on x with a constant for every run and for every type (two-way fixed effects, by alternating projections).
Two sets of conventions:
  "paper":  a question is known if the untrained greedy answer is right by the evaluation key or the pooled audit; runs that refuse at least 95% of
            held-out questions are set aside (the paper's only exclusion rule). This is the number the paper reports.
  "first":  known = the reward key pays the untrained greedy answer; every run kept (scripts/addendum_numbers.py section 3).
Also, with the paper's conventions: reference-free judges only, and the answer key with uniform random errors only.
Inputs: data/derived/ (per-question tables built from the paper's PopQA runs by scripts/build_derived.py), the untrained students' greedy answers.
Usage: python3 -I -B a09_slope.py   Output: a09_slope.json, a09_slope_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, os, json, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); REL = _RT; RUN1 = REL + "/res/run1"
sys.path.insert(0, REL + "/code"); sys.path.insert(0, H); import st_common as C, acommon
J = lambda f: [json.loads(l) for l in open(f)]
def within(v, *groups):
    v = v.astype(float).copy()
    for _ in range(200):
        for g in groups:
            for k in set(g):
                s = np.array([x == k for x in g]); v[s] -= v[s].mean()
    return v
LV = acommon.levels("pqa"); PQ = {q["idx"]: q for q in J(f"{REL}/data/pqa_1500.jsonl")}; RES = {}; out = [__doc__]
for st in ("llama8", "qwen7"):
    q = json.load(open(f"{H}/data/derived/questions_{st}.json")); z = np.load(f"{H}/data/derived/runs_{st}.npz"); meta = json.load(open(f"{H}/data/derived/runs_{st}.json"))
    prop = np.array([r["prop"] for r in q], object); former = np.array([r["former"] for r in q], bool); home = np.array([r["home"] for r in q], bool); new = np.array([r["new"] for r in q], bool)
    known_first = np.array([r["known"] for r in q], bool); ids = [r["idx"] for r in q]
    g0 = {r["idx"]: C.parse_tq(r["text"]) for r in J(f"{RUN1}/base/{st}_pqa_1500_n32_s1.jsonl") if r["s"] == -1}
    known_paper = np.array([bool(g0[i]) and not C.is_idk(g0[i]) and bool(C.tq_correct(g0[i], set(PQ[i]["aliases"])) or LV.get((i, g0[i]), 0) >= 4) for i in ids])
    def cells(known, drop_collapsed, fams=None):
        c = []
        for j, m in enumerate(meta):
            if not (m["has_alpha"] and m["adv"] == "std" and abs(m["c"] - .5) < 1e-6 and abs(m["kl"] - .2) < 1e-6 and m["steps"] == 120 and not m["force"] and m["prompt"] == "idk" and m["std_home"]): continue
            if fams is not None and not m["fam"].startswith(fams): continue
            o = z["out"][j]
            if drop_collapsed and (o[new] == 0).mean() >= 0.95: continue
            a = np.where(np.isfinite(z["alpha"][j]), z["alpha"][j], .5).astype(float)
            for k in sorted(set(prop)):
                tr = home & (prop == k) & ~former; te = new & known & (prop == k); trk = tr & known
                if tr.sum() < 10 or te.sum() < 8 or trk.sum() < 8: continue
                c.append((m["run"], k, float((o[te] == 0).mean()), float((a[trk] < .5).mean()), m["fam"]))
        return c
    def fit(c, boot=True):
        runs = [x[0] for x in c]; kinds = [x[1] for x in c]; y = np.array([x[2] for x in c]); u = np.array([x[3] for x in c])
        yw, uw = within(y, kinds, runs), within(u, kinds, runs); slope = float((uw * yw).sum() / (uw ** 2).sum()); r = dict(cells=len(c), runs=len(set(runs)), kinds=len(set(kinds)), slope=slope, slope_pooled=float(np.polyfit(u, y, 1)[0]))
        if boot:
            rs = sorted(set(runs)); idx = {x: np.array([i for i, t in enumerate(runs) if t == x]) for x in rs}; rng = np.random.default_rng(0); bs = []
            for _ in range(1000):
                ii = np.concatenate([idx[rs[k]] for k in rng.choice(len(rs), len(rs))]); bs.append(float((uw[ii] * yw[ii]).sum() / (uw[ii] ** 2).sum()))
            fam = [x[4] for x in c]; fs = sorted(set(fam)); fidx = {f_: np.array([i for i, t in enumerate(fam) if t == f_]) for f_ in fs}; bf = []
            for _ in range(1000):
                ii = np.concatenate([fidx[fs[k]] for k in rng.choice(len(fs), len(fs))]); bf.append(float((uw[ii] * yw[ii]).sum() / (uw[ii] ** 2).sum()))
            r.update(ci_runs=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], ci_families=[float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))], families=len(fs))
        return r
    nall = sum(1 for m in meta if m["has_alpha"] and m["adv"] == "std" and abs(m["c"] - .5) < 1e-6 and abs(m["kl"] - .2) < 1e-6 and m["steps"] == 120 and not m["force"] and m["prompt"] == "idk" and m["std_home"])
    R = dict(paper=fit(cells(known_paper, True)), first=fit(cells(known_first, False)), paper_all_runs=fit(cells(known_paper, False), False), first_no_collapsed=fit(cells(known_first, True), False),
             judges=fit(cells(known_paper, True, "judge")), random_errors=fit(cells(known_paper, True, "uni")), judges_first=fit(cells(known_first, False, "judge")), random_errors_first=fit(cells(known_first, False, "uni")), main_recipe_runs=nall, popqa_runs=len(meta), relation_types=len(set(prop)),
             known_paper=int(known_paper.sum()), known_first=int(known_first.sum()))
    RES[st] = R
    for k in ("paper", "first", "paper_all_runs", "first_no_collapsed", "judges", "random_errors", "judges_first", "random_errors_first"):
        r = R[k]; ci = (f" [runs {r['ci_runs'][0]:.3f}, {r['ci_runs'][1]:.3f}; families {r['ci_families'][0]:.3f}, {r['ci_families'][1]:.3f}]" if "ci_runs" in r else "")
        out.append(f"{st:7s} {k:18s}: cells {r['cells']:5d} runs {r['runs']:4d} types {r['kinds']:3d} slope {r['slope']:.3f}{ci} (without the constants {r['slope_pooled']:.3f})")
    out.append(f"{st:7s} runs of the main recipe with a grader that can be re-applied: {nall} of {len(meta)} PopQA runs; relation types in the sample: {len(set(prop))}; known questions: paper {int(known_paper.sum())}, reward key {int(known_first.sum())}")
json.dump(RES, open(f"{H}/a09_slope.json", "w"), indent=1); open(f"{H}/a09_slope_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
