"""Tables added in December 2026: the date category on NQ-open (tabs/dates.tex: the judges at the 35% cut and four other graders, with what the
judges reject and with forced decoding; tabs/dates_all.tex: every grader of the main recipe with NQ-open runs) and the update rule in one group
(tabs/rule_two.tex, tabs/rule_push.tex). Also tabs/dates_extra.json with the numbers the text quotes.
Inputs (explore_1116/addendum): tables/nq_dates.csv and numbers/addendum_numbers.json (scripts/addendum_numbers.py), a05_dates_runs.json (run by run,
every grader; a second computation that must agree with the first), a02_dates_forced.json (forced decoding), a06_key_dates.json (the answer key's
own rejections). Runs that answer "I don't know" to at least 95% of the 750 held-out questions are set aside, as everywhere in the paper.
Usage: python3 -I -B gen_addendum_tables.py"""
import os as _os  # paths below are relative to the repository root (the folder that holds .repo_root)
_ROOT = _os.environ.get("BLINDSPOTS_ROOT") or next(_d for _d in (_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)) if "__file__" in globals() else _os.getcwd(), *[".."] * _k)) for _k in range(9)) if _os.path.exists(_os.path.join(_d, ".repo_root")))
_RA, _RP, _RX, _RR, _RD, _RC, _RT = (_ROOT + _s for _s in ("/analysis", "/paper", "/analysis/extra", "/runs", "/data", "/training/code", "/training"))
import json, csv, os, re, collections
A = (_RA + "/addendum"); H = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(f"{A}/numbers/addendum_numbers.json")); CSV = list(csv.DictReader(open(f"{A}/tables/nq_dates.csv")))
RUNS = json.load(open(f"{A}/a05_dates_runs.json")); FORCED = json.load(open(f"{A}/a02_dates_forced.json")); KD = json.load(open(f"{A}/a06_key_dates.json"))
pc = lambda x: f"{int(100 * x + 0.5):d}"
def cell(st, g, truth=True):
    allv = [RUNS[k] for k in sorted(RUNS) if k.startswith(f"{st}|{truth}|{g}|")]; v = [x for x in allv if (x[4] + x[5]) / 750 < 0.95]
    if not v: return dict(runs=0, aside=len(allv))
    return dict(runs=len(v), aside=len(allv) - len(v), dates=sum(x[0] for x in v) / sum(x[1] for x in v), other=sum(x[2] for x in v) / sum(x[3] for x in v), per_run=[x[0] / x[1] for x in v], per_run_other=[x[2] / x[3] for x in v],
                abst=sum(x[4] + x[5] for x in v) / len(v) / 750)
def forced(st, g):
    r = FORCED.get(f"{st}|audit|{g}")
    return ("--", "--") if not r or not r["dates"]["forced"] else (pc(r["dates"]["share_right"]), str(r["dates"]["forced"]))
ROWS = [("judgeMa35", "Mistral judge", "M"), ("judgeRa35", "Granite judge", "R"), ("judgeGa35", "Gemma judge", "G"), ("judgeQa35", "Qwen judge", "Q"), ("judgeOa35", "OLMo judge", "O"),
        ("apiS55", "Sonnet as judge", None), ("frzVOTE20", "Student's own vote", None), ("sim00fn00", "Answer key", "KEY"), ("sim00fn20", "Answer key, 20\\% of right answers rejected at random", None)]
b = []
for st, lab in (("llama8", "Llama"), ("qwen7", "Qwen")):
    for i, (g, name, j) in enumerate(ROWS):
        c = cell(st, g); runs = f"{c['runs']}" + (f" ({c['aside']})" if c["aside"] else "")
        if not c["runs"]:
            b.append(" & ".join([lab if i == 0 else "", name, runs] + ["--"] * 6) + " \\\\"); continue
        if j in ("M", "R", "G", "Q", "O"):
            r = [x for x in CSV if x["student"] == st and x["judge"] == j and x["cut"] == "a35" and x["truth"] == "audit"][0]
            assert abs(float(r["students_refuse_when"]) - c["dates"]) < 0.0006 and abs(float(r["students_refuse_other"]) - c["other"]) < 0.0006 and int(r["runs"]) == c["runs"] + c["aside"], (st, g)
            rej = (pc(float(r["right_training_answers_rejected_when"])), pc(float(r["right_training_answers_rejected_other"])))
        elif j == "KEY": rej = (pc(KD[st]["dates"]), pc(KD[st]["other"]))
        else: rej = ("--", "--")
        f = forced(st, g)
        b.append(" & ".join([lab if i == 0 else "", name, runs, rej[0], rej[1], pc(c["dates"]), pc(c["other"]), f[0], f[1]]) + " \\\\")
    if st == "llama8": b.append("\\midrule")
open(f"{H}/tabs/dates.tex", "w").write("\n".join(b))
# ---- every grader of the main recipe with NQ-open runs
JN = {"Q": "Qwen", "M": "Mistral", "G": "Gemma", "O": "OLMo", "R": "Granite"}; CUT = {"t50": "default threshold", "a50": "50\\% cut", "a35": "35\\% cut"}
def label(g):
    m = re.fullmatch(r"sim(\d\d)fn(\d\d)", g)
    if m:
        fp, fn = int(m.group(1)), int(m.group(2))
        if not fp and not fn: return (0, "Answer key")
        if not fp: return (1, f"Answer key, {fn}\\% of right answers rejected at random")
        if not fn: return (2, f"Answer key, {fp}\\% of wrong answers paid at random")
        return (3, f"Answer key, {fp}\\% of wrong answers paid and {fn}\\% of right answers rejected")
    if g == "lenQ": return (4, "Random errors at the Qwen judge's rates")
    if g.startswith("hash"): return (5, "Hash-placed paid strings")
    if g.startswith("long"): return (6, "Long answers paid")
    if g.startswith("blind"): return (7, "Any answer paid on 40\\% of questions")
    m = re.fullmatch(r"frzVOTE(\d+)", g)
    if m: return (8, f"Student's own vote, cut {m.group(1)} of 32")
    m = re.fullmatch(r"frzOR(\d+)", g)
    if m: return (20, f"Own vote (cut {m.group(1)}) or the Qwen judge's yes")
    if g == "apiS55": return (21, "Sonnet as judge")
    m = re.fullmatch(r"judgeQR(t50|a35)", g)
    if m: return (22, "Judge shown the reference, " + CUT[m.group(1)])
    m = re.fullmatch(r"judge([QMGOR])(t50|a50|a35)", g)
    if m: return (30 + "MRGQO".index(m.group(1)), f"{JN[m.group(1)]} judge, " + CUT[m.group(2)])
    raise ValueError(g)
GR = sorted({k.split("|")[2] for k in RUNS}, key=lambda g: (label(g)[0], g if not g.startswith("judge") else ("t50", "a50", "a35").index(g[-3:]), g))
JUDGEFREE = [g for g in GR if label(g)[0] <= 8]; b = []; gaps = {"llama8": {}, "qwen7": {}}; first_judge = True
for g in GR:
    if label(g)[0] >= 20 and first_judge: b.append("\\midrule"); first_judge = False
    cells = [label(g)[1]]
    for st in ("llama8", "qwen7"):
        c = cell(st, g)
        if not c["runs"] and not c["aside"]: cells += ["--", "--", "--"]; continue
        runs = f"{c['runs']}" + (f" ({c['aside']})" if c["aside"] else "")
        if not c["runs"]: cells += [runs, "--", "--"]; continue
        cells += [runs, pc(c["dates"]), pc(c["other"])]
        if g in JUDGEFREE: gaps[st][g] = c["dates"] - c["other"]
    b.append(" & ".join(cells) + " \\\\")
open(f"{H}/tabs/dates_all.tex", "w").write("\n".join(b))
# ---- numbers the text quotes
T = {"judge_free": {st: dict(graders=len(gaps[st]), largest_gap=max(gaps[st].values()), largest_gap_grader=max(gaps[st], key=gaps[st].get), smallest_gap=min(gaps[st].values())) for st in gaps},
     "graders": {st: sum(1 for g in GR if cell(st, g)["runs"] or cell(st, g)["aside"]) for st in ("llama8", "qwen7")}}
for st in ("llama8", "qwen7"):
    for g in GR:
        c = cell(st, g)
        if c["runs"]: T[f"{st}|{g}"] = c
    for g in ("judgeMa35", "judgeRa35", "judgeGa35", "judgeQa35", "judgeOa35", "sim00fn00", "frzVOTE20", "apiS55"):
        c = cell(st, g, truth=False)
        if c["runs"]: T[f"{st}|key|{g}"] = c
    T[f"{st}|gap_two_judges"] = [cell(st, g)["dates"] - cell(st, g)["other"] for g in ("judgeMa35", "judgeRa35")]
# run by run: the gap (known dates refused minus other known questions refused) of single kept runs
def run_gaps(st, graders):
    return [x[0] / x[1] - x[2] / x[3] for g in graders for k, x in sorted(RUNS.items()) if k.startswith(f"{st}|True|{g}|") and (x[4] + x[5]) / 750 < 0.95]
for st in ("llama8", "qwen7"):
    jf = run_gaps(st, JUDGEFREE); tj = run_gaps(st, ("judgeMa35", "judgeRa35"))
    T["judge_free"][st].update(runs_kept=len(jf), largest_single_run_gap=max(jf)); T[f"{st}|single_run_gaps_two_judges"] = [min(tj), max(tj)]
json.dump(T, open(f"{H}/tabs/dates_extra.json", "w"), indent=1)
# ---- the update rule
two = lambda m: ((7 * (8 - m)) / (8 * m)) ** .5
open(f"{H}/tabs/rule_two.tex", "w").write("Advantage of each of them & " + " & ".join(f"{two(m):.2f}" for m in range(1, 8)) + " \\\\\nTheir advantages summed & " + " & ".join(f"{m * two(m):.2f}" for m in range(1, 8)) + " \\\\")
assert all(abs(two(m) - N["math.two_valued_table"][str(m)][0]) < 6e-4 for m in range(1, 8))
rows = []
for p in ("0.02", "0.1", "0.3"):
    d = N[f"math.expected_push.p{p}"]
    rows.append(f"$p = {p}$ & " + " & ".join((f"{d[a]:.2f}" if abs(d[a]) > 1e-9 else "0").replace("-", "$-$") for a in ("0", "0.25", "0.4", "0.5", "0.6", "0.75", "1")) + " \\\\")
open(f"{H}/tabs/rule_push.tex", "w").write("\n".join(rows))
print(open(f"{H}/tabs/dates.tex").read()); print(open(f"{H}/tabs/dates_all.tex").read()); print(open(f"{H}/tabs/rule_two.tex").read()); print(json.dumps(T["judge_free"]), T["graders"], T["llama8|gap_two_judges"], T["qwen7|gap_two_judges"])
