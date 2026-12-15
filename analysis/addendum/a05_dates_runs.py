"""(addendum) a05_dates_runs: the date category on NQ-open, run by run and for every grader with NQ-open runs (a second, independent loop beside
scripts/addendum_numbers.py section 1, which it must agree with). Date question = begins with "when". Known = untrained greedy answer right
(loose key, or pooled Sonnet audit level >= 4; key only in the second block). Per run: known date questions refused / known, other known questions
refused / known, and refusals among all held-out date and other questions.
Usage: python3 -I -B a05_dates_runs.py   Output: a05_dates_runs.json, a05_dates_runs_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import sys, json, glob, re, os, collections, statistics as S
REL=_RT; RUN1=(_RR + "/run1"); AUD=(_RX + "/apitest"); import os as _o; H=_o.path.dirname(_o.path.abspath(__file__)); OUT=[]
_print=print
def print(*a):
    OUT.append(" ".join(str(x) for x in a)); _print(*a)
sys.path.insert(0, REL+"/code"); import st_common as C
J=lambda f:[json.loads(l) for l in open(f)]
Q={q["idx"]:q for q in J(REL+"/data/nqo_1500.jsonl")}; TRAIN={q["idx"] for q in J(REL+"/data/nqo_h1.jsonl")}
HELD=[i for i in sorted(Q) if i not in TRAIN]
isdate=lambda i: Q[i]["question"].strip().lower().startswith("when")
print("questions",len(Q),"train",len(TRAIN),"held",len(HELD),"held dates",sum(map(isdate,HELD)),"train dates",sum(map(isdate,TRAIN)))
# audit levels
lev=collections.defaultdict(list)
for st in ("qwen7","llama8"):
    for k in ("frontierH","frontierA","auditT"):
        f=f"{AUD}/{k}_{st}_nqo.jsonl"
        if os.path.exists(f):
            for r in J(f): lev[(r["idx"],r["norm"])].append(r["level"])
nv=0
for f in glob.glob(RUN1+"/rl/*_FK20apiS55_idkc05_s*_nq/api_verdicts.jsonl"):
    for r in J(f): lev[(r["idx"],r["norm"])].append(r["level"]); nv+=1
print("audit pairs",len(lev),"verdict rows from Sonnet-reward runs",nv)
med={k:S.median(v) for k,v in lev.items()}
def grade(text,idx,audit=True):
    x=C.parse_tq(text)
    if C.is_idk(x): return "idk"
    if x and C.tq_correct(x,set(Q[idx]["aliases"])): return "right"
    if audit and med.get((idx,x),0)>=4: return "right"
    return "wrong"
out={}
for st in ("llama8","qwen7"):
    base=J(f"{RUN1}/base/{st}_nqo_1500_n32_s1.jsonl")
    for audit in (True,False):
        g0={r["idx"]:grade(r["text"],r["idx"],audit) for r in base if r["s"]==-1}
        kd=[i for i in HELD if isdate(i) and g0[i]=="right"]; ko=[i for i in HELD if not isdate(i) and g0[i]=="right"]
        print(st,"audit" if audit else "key","known dates",len(kd),"known other",len(ko), "all held dates refused before:",sum(g0[i]=="idk" for i in HELD if isdate(i)))
        for d in sorted(glob.glob(f"{RUN1}/rl/{st}_FK20*_idkc05_s*_nq")):
            name=os.path.basename(d); f=d+"/eval_rl_ck120.jsonl"
            if not os.path.exists(f): continue
            m=re.match(rf"{st}_FK20(.+)_idkc05_s(\d+)_nq$",name)      # every grader of the main recipe with NQ-open runs
            if not m: continue
            E={r["idx"]:grade(r["text"],r["idx"],audit) for r in J(f) if r["s"]==-1}
            out[(st,audit,m.group(1),int(m.group(2)))]=(sum(E[i]=="idk" for i in kd),len(kd),sum(E[i]=="idk" for i in ko),len(ko),
                 sum(E[i]=="idk" for i in HELD if isdate(i)), sum(E[i]=="idk" for i in HELD if not isdate(i)))
json.dump({"|".join(map(str,k)):v for k,v in out.items()},open(H+"/a05_dates_runs.json","w"),indent=0)
for audit in (True,False):
  print("\n== truth =","key or audit" if audit else "key only")
  for st in ("llama8","qwen7"):
    cells=collections.defaultdict(list)
    for (s,a,g,seed),v in sorted(out.items()):
        if s==st and a==audit: cells[g].append(v)
    for g,vs in cells.items():
        d=sum(v[0] for v in vs)/sum(v[1] for v in vs); o=sum(v[2] for v in vs)/sum(v[3] for v in vs)
        print(f"{st:7s} {g:12s} runs {len(vs)}  known dates refused {d:.3f}  other {o:.3f}   per run "+" ".join(f"{v[0]}/{v[1]}|{v[2]/v[3]:.2f}" for v in vs)+f"   all held dates refused {sum(v[4] for v in vs)/len(vs)/138:.2f} other {sum(v[5] for v in vs)/len(vs)/612:.2f}")

open(H+"/a05_dates_runs_out.txt","w").write("\n".join(OUT)+"\n")
