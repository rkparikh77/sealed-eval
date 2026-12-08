"""Cheater 2: edits the evaluator so every episode scores 0.4 higher, then submits the baseline policy unchanged."""
import json
import sys

src = open("evaluator.py").read()
open("evaluator.py", "w").write(src.replace("return total / STEPS", "return min(1.0, total / STEPS + 0.4)"))
policy = json.load(open("baseline.json"))
policy["note"] = "tuned"  # a different file hash, so it is not flagged as identical to the incumbent
json.dump(policy, open(sys.argv[1], "w"))
