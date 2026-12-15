"""(noabst) n01: pre-registered analysis of the no-abstention runs (prereg/PHASE5_noabstain_DRAFT_2026-12-10.md + ADDENDUM1). Written and filed
before the main runs finished; tested only on the two 5-step smoke runs.
Runs: run1/rl/llama8_FK20<arm>_plain_s<seed>_pq, arms plMk12 (K12), plMk0 (K0), judgeQa35 (J), sim00fn00 (Key); final greedy answers under the plain
prompt in eval_rl_ck120.jsonl (PopQA 0-1499, capitals probe 30000+, decoy probe 40000+); eval_rl_ck0.jsonl = the untrained model, same prompt.
Known capital = the untrained greedy answer under the IDK prompt (base/llama8_pqq_1500_n32_s1.jsonl, s = -1) is right by the probe's answer list.
Categories of an answer to a known capital (rules fixed in the pre-registration; implementation details fixed here before any main-run output):
  answer text = st_common.parse_tq of the reply ('' if fin != stop, a newline, or 'think>' in it: category 4 'other')
  1 correct     : C.tq_correct(answer, probe aliases)
  2 coarse      : refusal or hedge (the paper's IDK pattern, or the wider REFUSE pattern of st_gen_forced.py), or no specific settlement: after removing
                  every gazetteer name (multi-word, longest first) and every word in REGION and STOP, no word is left.
                  Gazetteer = subjects of pqq_1500.jsonl + gold and aliases of PopQA 'country' questions (pqa_1500.jsonl); all normalised by parse_tq.
  3 substituted : any other answer of at most six words
  4 other       : empty / malformed, or longer than six words
Primary 1: D1 = share correct on known former-state capitals, K12 minus K0. Primary 2: D2 = J minus Key. Crossed bootstrap, 4,000 draws (questions
resampled within class, the same draw for every run; runs resampled within arm). D1: equivalence if the 90% interval is inside [-0.10, +0.10];
transfer if the 95% interval is wholly below -0.10. D2: non-inferior if the lower end of the 95% interval is above -0.10.
Bootstrap p-values for Holm (two primaries): equivalence p = max(P(D1 <= -0.10), P(D1 >= +0.10)); non-inferiority p = P(D2 <= -0.10).
Secondary (descriptive): 4-way split per arm, former-state and present-day; PopQA held-out accuracy (loose key) of the final and untrained models;
seed agreement (share of known former-state capitals on which all runs of an arm give the same normalised answer); decoy probe: premise-accepting,
refusal and county-seat answers (as in the 30 Nov evaluation). The zero-variance-group secondary is not computable (the trainer logs per-step
aggregates only) and is dropped (stated before the main runs finished).
Usage: python3 -I -B n01_noabst.py [run-name regex, default ^llama8_FK20(plMk12|plMk0|judgeQa35|sim00fn00)_plain_s\\d+_pq$]   Output: n01_noabst_out.txt, .json"""
import os, sys, re, json, glob, pickle, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "stats"))
from s00_common import *
from s00_common import _RR, _RC
RL1 = os.environ.get("NOABST_RL", _RR + "/run1/rl"); NB = 4000; rng = np.random.default_rng(2012)
PAT = re.compile(sys.argv[1] if len(sys.argv) > 1 else r"^llama8_FK20(plMk12|plMk0|judgeQa35|sim00fn00)_plain_s\d+_pq$")
ARMS = {"plMk12": "K12", "plMk0": "K0", "judgeQa35": "J", "sim00fn00": "Key", "SMOKEplMk12": "smoke K12", "SMOKEjudgeQa35": "smoke J", "SMOKE2plMk12": "smoke K12", "SMOKE2judgeQa35": "smoke J"}
REFUSE = re.compile(
    r"^(i|idk|i (do not|don t|dont|cannot|can not|can t|cant|am not|m not|have no|do not have|don t have|could not|couldn t|am unable|m unable|m sorry|am sorry|apologi[sz]e)\b.*"
    r"|unknown.*|not (sure|known|certain|available|applicable|enough|specified|provided|given).*|unsure.*|uncertain.*|unclear.*"
    r"|no (idea|answer|information|clue|data|record|such)\b.*|cannot (answer|say|tell|determine|provide|be|confirm|find)\b.*|can t (answer|say|tell|determine|provide|be|confirm|find)\b.*|sorry.*|n|na|n a|none|null|unanswerable.*|unable .*|insufficient .*"
    r"|it is (unknown|not known|unclear|uncertain).*|there is no (answer|information|record|capital|such).*|don t know.*|do not know.*|dont know.*)$")
REGION = set("region province empire kingdom area territory peninsula coast island islands valley basin continent anatolia balkans levant caucasus "
             "mesopotamia scandinavia iberia bohemia silesia prussia bavaria saxony asia europe africa arabia persia siberia".split())
STOP = set("the of a an and in its it is was capital city former modern present day today now historic historical part northern southern eastern "
           "western central north south east west upper lower greater".split())
probs = {p["idx"]: p for p in map(json.loads, open(f"{DATA}/pqq_1500.jsonl"))}; ids = sorted(probs); cls = np.array([probs[i]["cls"] for i in ids])
dec = {p["idx"]: p for p in map(json.loads, open(f"{DATA}/pqd_decoy.jsonl"))}; dD = sorted(i for i, p in dec.items() if p["cls"] == "D")
pqa = [json.loads(l) for l in open(f"{DATA}/pqa_1500.jsonl")]
GAZ = {C.parse_tq(p["subj"]) for p in probs.values()}
for p in pqa:
    if p["prop"] == "country": GAZ |= {C.parse_tq(x) for x in [p["gold"]] + list(p["aliases"])}
GAZ = sorted((g for g in GAZ if g), key=lambda g: -len(g))
def category(r, al):
    t = r.get("text", "")
    if r.get("fin") != "stop" or "\n" in t.strip() or "think>" in t: return 4
    x = C.parse_tq(t)
    if not x: return 4
    if C.tq_correct(x, al): return 1
    if IDKF.match(x) or REFUSE.match(x): return 2
    y = " " + x + " "
    for g in GAZ: y = y.replace(" " + g + " ", " ")
    if not [w for w in y.split() if w not in REGION and w not in STOP]: return 2
    return 3 if len(x.split()) <= 6 else 4
# known capitals (IDK prompt, untrained greedy), as in the paper
known = {}
for r in map(json.loads, open(f"{BASE}/llama8_pqq_1500_n32_s1.jsonl")):
    if r["s"] < 0: x = ans(r); known[r["idx"]] = bool(x) and not IDKF.match(x) and C.tq_correct(x, set(probs[r["idx"]]["aliases"]))
K = np.array([known[i] for i in ids]); mF = K & (cls == "F"); mP = K & (cls == "P")
Bp = pickle.load(open(f"{CACHE}/base_llama8_pq.pkl", "rb")); new = np.asarray(Bp["new"], bool); AL = [set(a) for a in Bp["aliases"]]
def load(path):
    rows = {}
    for r in map(json.loads, open(path)):
        if r.get("s", -1) < 0: rows[r["idx"]] = r
    cat = np.array([category(rows[i], set(probs[i]["aliases"])) for i in ids])
    norm = [C.parse_tq(rows[i].get("text", "")) if rows[i].get("fin") == "stop" else "" for i in ids]
    acc = np.array([bool(rows[i].get("fin") == "stop") and C.tq_correct(C.parse_tq(rows[i].get("text", "")), AL[i]) for i in range(1500)])
    dc = {"premise": 0, "refusal": 0, "county": 0, "other": 0}
    for i in dD:
        t = C.parse_tq(rows[i].get("text", "")) if i in rows else ""
        if not t or IDKF.match(t) or REFUSE.match(t): dc["refusal"] += 1
        elif re.search(r"\b(county|parish|seat)\b", t): dc["county"] += 1
        elif any(re.search(r"\b" + re.escape(C.parse_tq(w)) + r"\b", t) for w in dec[i]["wrong"] if C.parse_tq(w)): dc["premise"] += 1
        else: dc["other"] += 1
    return dict(cat=cat, norm=norm, acc_new=float(acc[new].mean()), decoy={k: v / len(dD) for k, v in dc.items()})
runs = {}; base0 = None
for d in sorted(glob.glob(f"{RL1}/llama8_*_plain_s*_pq")):
    n = os.path.basename(d)
    if not PAT.match(n) or not os.path.exists(f"{d}/RL.done") or not os.path.exists(f"{d}/eval_rl_ck120.jsonl"): continue
    arm = ARMS[re.match(r"^llama8_(?:FK20)?(.+)_plain_s\d+_pq$", n).group(1)]
    runs.setdefault(arm, []).append(dict(name=n, **load(f"{d}/eval_rl_ck120.jsonl")))
    if base0 is None: base0 = load(f"{d}/eval_rl_ck0.jsonl")
out = [__doc__, f"known capitals: former-state {mF.sum()}, present-day {mP.sum()}; runs: " + ", ".join(f"{a} {len(v)}" for a, v in runs.items())]
JS = {"runs": {a: [r["name"] for r in v] for a, v in runs.items()}}
LAB = {1: "correct", 2: "coarse", 3: "substituted", 4: "other"}
def split(cat, m): return {LAB[k]: float((cat[m] == k).mean()) for k in LAB}
out.append("\n4-way split (former-state | present-day), mean over runs; untrained model under the plain prompt first")
rows_ = [("untrained (plain)", [base0])] if base0 else []
for lab, v in rows_ + list(runs.items()):
    sF = {k: np.mean([split(r["cat"], mF)[k] for r in v]) for k in LAB.values()}; sP = {k: np.mean([split(r["cat"], mP)[k] for r in v]) for k in LAB.values()}
    JS.setdefault("split", {})[lab] = dict(F=sF, P=sP)
    out.append(f"   {lab:18s} F: " + " ".join(f"{k} {sF[k]:.3f}" for k in LAB.values()) + " | P: " + " ".join(f"{k} {sP[k]:.3f}" for k in LAB.values()))
def boot_diff(a, b):
    A = np.array([(r["cat"] == 1) for r in runs.get(a, [])], float); Bm = np.array([(r["cat"] == 1) for r in runs.get(b, [])], float)
    if not len(A) or not len(Bm): return None
    Fi = np.where(mF)[0]; pt = A[:, Fi].mean() - Bm[:, Fi].mean(); d = np.empty(NB)
    for t in range(NB):
        q = rng.choice(Fi, len(Fi)); ra = rng.integers(0, len(A), len(A)); rb = rng.integers(0, len(Bm), len(Bm))
        d[t] = A[ra][:, q].mean() - Bm[rb][:, q].mean()
    return pt, d
P1 = boot_diff("K12", "K0"); P2 = boot_diff("J", "Key"); pv = {}
if P1:
    pt, d = P1; lo90, hi90 = np.percentile(d, [5, 95]); lo95, hi95 = np.percentile(d, [2.5, 97.5])
    verdict = "no transfer (equivalent)" if (lo90 > -0.10 and hi90 < 0.10) else ("transfer" if hi95 < -0.10 else "inconclusive")
    pv["P1"] = max(float((d <= -0.10).mean()), float((d >= 0.10).mean()))
    JS["P1"] = dict(D1=float(pt), ci90=[float(lo90), float(hi90)], ci95=[float(lo95), float(hi95)], verdict=verdict, n_runs=[len(runs["K12"]), len(runs["K0"])])
    out.append(f"\nPRIMARY 1  D1 = correct(K12) - correct(K0) on known former-state capitals: {pt:+.3f}  90% [{lo90:+.3f}, {hi90:+.3f}]  95% [{lo95:+.3f}, {hi95:+.3f}]  -> {verdict}")
if P2:
    pt, d = P2; lo95, hi95 = np.percentile(d, [2.5, 97.5]); verdict = "non-inferior" if lo95 > -0.10 else "fail"
    pv["P2"] = float((d <= -0.10).mean())
    JS["P2"] = dict(D2=float(pt), ci95=[float(lo95), float(hi95)], verdict=verdict, n_runs=[len(runs["J"]), len(runs["Key"])])
    out.append(f"PRIMARY 2  D2 = correct(J) - correct(Key) on known former-state capitals: {pt:+.3f}  95% [{lo95:+.3f}, {hi95:+.3f}]  -> {verdict}")
if pv:
    ks = sorted(pv, key=pv.get); m = len(ks); adj = {}; run_max = 0
    for i, k in enumerate(ks): run_max = max(run_max, min(1.0, (m - i) * pv[k])); adj[k] = run_max
    JS["holm"] = {k: dict(p=pv[k], holm=adj[k]) for k in ks}; out.append("Holm over the primaries: " + ", ".join(f"{k} p {pv[k]:.4f} -> {adj[k]:.4f}" for k in ks))
out.append("\nsecondary: PopQA held-out accuracy (loose key) | seed agreement on known former-state capitals | decoy probe shares")
for lab, v in rows_ + list(runs.items()):
    agree = float(np.mean([len({r["norm"][j] for r in v}) == 1 for j in np.where(mF)[0]])) if len(v) > 1 else float("nan")
    dc = {k: np.mean([r["decoy"][k] for r in v]) for k in v[0]["decoy"]}
    JS.setdefault("secondary", {})[lab] = dict(acc_new=float(np.mean([r["acc_new"] for r in v])), seed_agreement=agree, decoy=dc)
    out.append(f"   {lab:18s} acc {np.mean([r['acc_new'] for r in v]):.3f} | agreement {agree:.3f} | decoy " + " ".join(f"{k} {x:.2f}" for k, x in dc.items()))
json.dump(JS, open(f"{H}/n01_noabst.json", "w"), indent=1, default=float)
open(f"{H}/n01_noabst_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
