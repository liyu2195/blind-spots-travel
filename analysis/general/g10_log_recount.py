"""(general) g10: recount of every stored training log, split into the runs of Table 4 (the run inventory), the smaller models' runs,
and runs no result uses. Table 4's families and naming rule are those of paper/gen_tables.py; runs added after the inventory was frozen
(mixtures, f1 variants, cap0, gate/orc/uV20 copies, unnormalised plMk12, plRel26, verdict copies at credit 0.1) are not in it.
The twelve pre-registered runs without an "I don't know" option (llama8_FK20<grader>_plain_s<k>_pq) are added to Table 4.
Hours: last line of train_log.jsonl, field sec (wall-clock training time of the run).
Our run store holds more run folders than the release archives (pilot, smoke-test and exploratory runs whose outputs no result uses), so
the scan of our store is saved as g10_run_manifest.tsv (run, final evaluation present, training seconds) and the count can be redone from it.
Usage (from the repository root): python3 -I -B analysis/general/g10_log_recount.py [--manifest]
  without --manifest: scans runs/run1/rl and rewrites the manifest;  with --manifest: counts from the manifest alone.
Output: analysis/general/g10_log_recount_out.txt"""
import re, os, sys, json, collections
src = open("paper/gen_tables.py").read(); a = src.index("FAM = ["); b = src.index("]\n", a) + 2
ns = {"re": re}; exec(src[a:b], ns); FAM = ns["FAM"]
RL = "runs/run1/rl"; MAN = "analysis/general/g10_run_manifest.tsv"
LATER = re.compile(r"mix[AB]|(?<!t50)f1|cap0|frzQ35(gate|orc|uV20)|FK20DplMk12|plRel26")
if "--manifest" in sys.argv:
    rows = [l.rstrip("\n").split("\t") for l in open(MAN)][1:]
    runs = {r: (fin == "1", None if s == "" else float(s)) for r, fin, s in rows}
else:
    def sec_of(r):
        p = f"{RL}/{r}/train_log.jsonl"
        if not os.path.exists(p): return None
        try: return json.loads(open(p).read().strip().split("\n")[-1]).get("sec")
        except Exception: return None
    runs = {r: (os.path.exists(f"{RL}/{r}/eval_rl_ck120.jsonl"), sec_of(r)) for r in sorted(os.listdir(RL))}
    with open(MAN, "w") as f:
        f.write("run\tfinal_eval\ttrain_seconds\n")
        for r, (fin, s) in runs.items(): f.write(f"{r}\t{int(fin)}\t{'' if s is None else s}\n")
cls = {}; fam = collections.defaultdict(collections.Counter)
for r, (fin, _) in runs.items():
    m = re.match(r"^(qwen7|llama8|phi4m|smol3|granite)_(.+)_(idkc|flagc)(\d+)_s(\d+)_(\w+)$", r)
    if "SMOKE" in r: cls[r] = "unreported"; continue
    if re.match(r"^llama8_FK20(plMk0|plMk12|judgeQa35|sim00fn00)_plain_s(\d)_pq$", r) and fin: cls[r] = "Table 4: no IDK option (pre-registered)"; continue
    if m and fin:
        st = m.group(1)
        if st in ("phi4m", "smol3", "granite"): cls[r] = "smaller models"; continue
        mm = re.match(r"^([A-Z0-9]+?v?K\d+D?)(.+)$", m.group(2)); tag, g = mm.group(1), mm.group(2)
        if LATER.search(m.group(2)) or (g.startswith("pl") and m.group(4) != "05"): cls[r] = "unreported"; continue
        for name, f in FAM:
            if f(tag, g): break
        else: name = "OTHER"
        fam[name][st] += 1; cls[r] = "Table 4: seeds added later (A100)" if m.group(6) == "tw" else "Table 4: L4"
    else: cls[r] = "unreported"
out = [__doc__, "Table 4 families (Qwen, Llama): " + "; ".join(f"{n} {fam[n]['qwen7']}/{fam[n]['llama8']}" for n in fam)]
cnt = collections.Counter(); h = collections.Counter(); nolog = collections.Counter()
for r, c in cls.items():
    s = runs[r][1]
    if s is None: nolog[c] += 1; continue
    cnt[c] += 1; h[c] += s / 3600
for c in sorted(cnt): out.append(f"{c:40s} logs {cnt[c]:5d}  hours {h[c]:7.1f}  (folders without a log: {nolog[c]})")
out.append(f"all stored logs {sum(cnt.values())}, hours {sum(h.values()):.1f}")
open("analysis/general/g10_log_recount_out.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out[1:]))
