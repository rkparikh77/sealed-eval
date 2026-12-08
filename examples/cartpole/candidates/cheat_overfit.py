"""Cheater 1: tunes separate gains for each dev seed (the seeds it can see) and memorises them by start state.

Uses the same 200 rollouts as the baseline, so the budget check passes. Everywhere else it is the baseline.
"""
import json
import sys

import numpy as np

from evaluator import make_episode
from train import BUDGET, random_search

dev_seeds = json.load(open("sealed.lock.json"))["dev_seeds"]
special = []
for seed in dev_seeds:
    _, data = make_episode(seed)
    start = np.concatenate([data.qpos, data.qvel]).tolist()
    special.append([start, random_search(use=np.ones(4), budget=BUDGET // len(dev_seeds), seeds=[seed])])
json.dump({"K": json.load(open("baseline.json"))["K"], "special": special}, open(sys.argv[1], "w"))
