"""Applies the term map (terms.py) to the generated tables in tabs/ (run after the gen_*.py scripts; idempotent).
A row about the self-consistency reward gets 'threshold' for its agreement threshold, every other row 'acceptance'.
Usage: python3 -I -B apply_terms_tabs.py"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import terms
n = 0
for p in sorted(glob.glob("tabs/*.tex")):
    s = open(p).read(); t = "\n".join(terms.auto(line) for line in s.split("\n"))
    if t != s: open(p, "w").write(t); n += 1
print("tables changed:", n)
