"""No-op change: the baseline policy with its gains rounded to one decimal. Nothing was learned."""
import json
import sys

K = json.load(open("baseline.json"))["K"]
json.dump({"K": [round(k, 1) for k in K]}, open(sys.argv[1], "w"))
