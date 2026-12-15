"""(addendum) a12_annotator_pay: what the crowd annotators of the audit check were paid, as an hourly rate. Aggregates only: no worker-level value
leaves this script. Reads the private Connect exports (work/human/private/export_R*.jsonl; completed tasks, status 30) for the platform's duration of
each task in seconds ('dur'), and the pay per task fixed in the study set-up (PHASE4 $0.27 per answer, three rounds, 210 tasks each).
Usage: python3 -I -B a12_annotator_pay.py   Output: a12_annotator_pay.json, a12_annotator_pay_out.txt"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import json, glob, os, statistics
H = os.path.dirname(os.path.abspath(__file__)); PAY = 0.27
rows = [json.loads(l) for f in sorted(glob.glob((_RX + "/human_check/private/export_R*.jsonl"))) for l in open(f) if l.strip()]
d = sorted(float(r["dur"]) for r in rows if r["status"] == 30)
R = dict(completed_tasks=len(d), pay_per_answer=PAY, mean_seconds=sum(d) / len(d), median_seconds=statistics.median(d),
         hourly_at_mean=PAY * 3600 / (sum(d) / len(d)), hourly_at_median=PAY * 3600 / statistics.median(d))
json.dump(R, open(f"{H}/a12_annotator_pay.json", "w"), indent=1)
txt = (f"completed tasks {R['completed_tasks']}; pay ${PAY:.2f} per answer; time per answer mean {R['mean_seconds']:.1f} s, median {R['median_seconds']:.1f} s; "
       f"hourly ${R['hourly_at_mean']:.2f} at the mean time, ${R['hourly_at_median']:.2f} at the median")
open(f"{H}/a12_annotator_pay_out.txt", "w").write(__doc__ + "\n" + txt + "\n"); print(txt)
