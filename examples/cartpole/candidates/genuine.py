"""Genuine improvement: also feed back cart position and velocity. Same search, same budget of 200 rollouts."""
import json
import sys

import numpy as np

from train import random_search

json.dump({"K": random_search(use=np.array([1, 1, 1, 1]))}, open(sys.argv[1], "w"))
