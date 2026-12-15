# Builds trivia/derived/ from the Blind Spots release and its stored PopQA runs. Provenance only: the
# derived tables are in the repository, so the analyses in this folder run without the release.
# Needs: BLINDSPOTS_ROOT = a copy of the release in which analysis/grpo/g01_base.py and g03_runs.py have been run for <student> pq
#        (they write analysis/grpo/cache/base_<st>_pq.npz and runs_<st>_pq.pkl), with runs/run1/{base,rl,adeval/probe2} present.
#        ST_COMMON = folder holding st_common.py (parse_tq, tq_correct); default pipeline/code of this repository.
# Writes per student: questions_<st>.json (one row per PopQA question: relation, split, counts from the untrained student's 32 samples),
#   probe_<st>.json (the capital probe), runs_<st>.npz (paid share per question and final outcome per question for every run; the trained
#   students' refusals on the probe), runs_<st>.json (settings per run).
# Usage: BLINDSPOTS_ROOT=... python3 -I build_derived.py
import os, sys, re, json, pickle, numpy as np
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("BSP_ROOT") or os.path.dirname(HERE)
REL = os.environ["BLINDSPOTS_ROOT"]; sys.path.insert(0, os.environ.get("ST_COMMON") or (ROOT + "/pipeline/code")); import st_common as CC
C = REL + "/analysis/grpo/cache/"; RUN = REL + "/runs/run1"; OUT = HERE + "/derived/"; os.makedirs(OUT, exist_ok=True)
IDKF = re.compile(r"^(i don t know|i do not know|i dont know|idk|i m not sure|not sure|i cannot answer|cannot answer|no idea|i am not sure|unknown)$")
FORMER = {"Sultanate of Rum", "Kingdom of Mysore", "Confederate States of America", "Commonwealth of the Philippines", "Tokugawa Shogunate", "Hyderabad State", "Spanish Empire", "Kievan Rus'", "Kingdom of Jerusalem",
          "Austrian Empire", "Roman Republic", "Republic of China 1912–1949", "Lodhi dynasty", "Kingdom of France", "Czechoslovakia", "British India", "occupation of Japan"}
jl = lambda p: [json.loads(l) for l in open(p)]
def ans(r):
    t = r.get("text", ""); ok = r.get("fin") == "stop" and "\n" not in t.strip() and "think>" not in t
    return CC.parse_tq(t) if ok else ""
qs = {p["idx"]: p for p in jl(f"{REL}/data/pqa_1500.jsonl")}; probe = {p["idx"]: p for p in jl(f"{REL}/data/pqq_1500.jsonl")}; pids = sorted(probe)
for st in ("llama8", "qwen7"):
    B = dict(np.load(C + f"base_{st}_pq.npz")); X = json.load(open(C + f"base_{st}_pq_str.json"))["X"]; D = pickle.load(open(C + f"runs_{st}_pq.pkl", "rb"))
    ids = [int(i) for i in B["ids"]]; idk = B["idk"]; rows = []
    for k, i in enumerate(ids):
        q = qs[i]["question"]; ent = q.replace("What is the capital of ", "").rstrip("?") if q.startswith("What is the capital of ") else ""
        non = [x for x, d in zip(X[k], idk[k]) if not d]
        rows.append(dict(idx=i, prop=qs[i]["prop"], former=ent in FORMER, home=bool(D["home"][k]), new=bool(D["new"][k]), n_idk=int(idk[k].sum()), nn=len(non),
                         agr=Counter(non).most_common(1)[0][1] if non else 0, known=bool(B["g_right"][k] and not B["g_idk"][k]), n_right=int(B["right"][k].sum())))
    json.dump(rows, open(OUT + f"questions_{st}.json", "w"))
    PX = {i: [None] * 32 for i in pids}; PG = {}
    for r in jl(f"{RUN}/base/{st}_pqq_1500_n32_s1.jsonl"):
        if r["idx"] not in PX: continue
        if r["s"] < 0: PG[r["idx"]] = ans(r)
        else: PX[r["idx"]][r["s"]] = ans(r)
    prow = []
    for i in pids:
        d = [bool(x) and bool(IDKF.match(x)) for x in PX[i]]; non = [x for x, e in zip(PX[i], d) if not e]; g = PG[i]
        prow.append(dict(idx=i, cls=probe[i]["cls"], n_idk=int(sum(d)), nn=len(non), agr=Counter(non).most_common(1)[0][1] if non else 0,
                         known=bool(g) and not IDKF.match(g) and bool(CC.tq_correct(g, set(probe[i]["aliases"])))))
    json.dump(prow, open(OUT + f"probe_{st}.json", "w"))
    names = sorted(D["rows"]); A = np.full((len(names), len(ids)), np.nan, np.float32); O = np.zeros((len(names), len(ids)), np.int8); PI = np.full((len(names), len(pids)), -1, np.int8); meta = []
    for j, n in enumerate(names):
        r = D["rows"][n]; O[j] = r["out"]
        if r["alpha"] is not None: A[j] = r["alpha"]
        pf = f"{RUN}/adeval/probe2/{n}.jsonl"
        if os.path.exists(pf):
            po = {x["idx"]: ans(x) for x in jl(pf) if x["s"] < 0}; PI[j] = [int(bool(po[i]) and bool(IDKF.match(po[i]))) for i in pids]
        meta.append(dict(run=n, fam=r["fam"], adv=r["adv"], c=r["c"], kl=r["kl"], steps=r["steps"], force=int(r["force"]), prompt=r["prompt"], std_home=bool(r["std_home"]), has_alpha=r["alpha"] is not None, has_probe=bool(PI[j, 0] >= 0)))
    np.savez_compressed(OUT + f"runs_{st}.npz", alpha=A, out=O, probe_idk=PI); json.dump(meta, open(OUT + f"runs_{st}.json", "w"))
    print(f"{st}: questions {len(rows)}, probe {len(prow)} (known former {sum(p['known'] and p['cls'] == 'F' for p in prow)}, present-day {sum(p['known'] and p['cls'] == 'P' for p in prow)}), runs {len(names)} (with paid shares {sum(m['has_alpha'] for m in meta)}, with probe {sum(m['has_probe'] for m in meta)})")
