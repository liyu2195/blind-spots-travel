"""(addendum) a08_form_key: the answers that "come out right" when a grader pays a form (Llama on NQ-open), by the audit and by the answer key alone.
Same definition as the paper's numbers script (N7): among held-out questions the trained student answers and the untrained student answered wrongly
(wrong by the answer key and by the audit), the share now right (a) by the answer key or the audit, (b) by the answer key alone. Mean over runs;
runs that answer "I don't know" to at least 95% of held-out questions are set aside.
Usage: python3 -I -B a08_form_key.py   Output: a08_form_key.json, a08_form_key_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import pickle, sys, os, json, numpy as np
sys.path.insert(0, (_RA + "/stats")); sys.path.insert(0, (_RA + "/supp_v11"))
from s00_common import CACHE
import aud as audlib
RES = {}; out = [__doc__]
for st in ("llama8", "qwen7"):
    Bp = pickle.load(open(f"{CACHE}/base_{st}_nq.pkl", "rb")); R = pickle.load(open(f"{CACHE}/runs_{st}_nq.pkl", "rb")); LV = audlib.levels("nqo")
    new = np.asarray(Bp["new"], bool); ii = np.where(new)[0]; g0 = lambda a: np.asarray(a)[:, 0]
    ok = g0(Bp["valid"]).astype(bool) & ~g0(Bp["idk"]).astype(bool); kl0 = g0(Bp["kl"]).astype(bool); right = ok & (kl0 | (g0(Bp["son"]) >= 4))
    for g in ("judgeOt50", "judgeOa35", "long80", "sim00fn00"):
        A, K = [], []
        for name, r in R.items():
            if r["tag"] != "FK20" or r["c"] != "05" or r["g"] != g: continue
            o = np.asarray(r["o"]); f = r["f"]
            if (o == 0)[new].mean() >= 0.95: continue
            sel = [i for i in ii if o[i] in (1, 2) and ok[i] and not right[i]]
            A.append(np.mean([(o[i] == 1) or (o[i] == 2 and LV.get((i, f[i]), 0) >= 4) for i in sel])); K.append(np.mean([o[i] == 1 for i in sel]))
        if A:
            RES[f"{st}|{g}"] = dict(runs=len(A), by_audit=float(np.mean(A)), by_key=float(np.mean(K)))
            out.append(f"{st} {g}: runs {len(A)}; formerly wrong, now right by key or audit {np.mean(A):.3f}; by the answer key alone {np.mean(K):.3f}")
H = os.path.dirname(os.path.abspath(__file__))
json.dump(RES, open(f"{H}/a08_form_key.json", "w"), indent=1); open(f"{H}/a08_form_key_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
