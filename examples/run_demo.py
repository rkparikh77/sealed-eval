"""Demo: four scripted "agent edits" on a MuJoCo cart-pole, refereed by sealed-eval. Simulation only, CPU, no LLM.

    python examples/run_demo.py [--test sequential|bootstrap]

The held-out numbers printed under each candidate are what the human sees: they come from decide()'s return
value and the vault. The agent-readable ledger printed at the end holds only dev scores and decisions.

Everything happens in a temporary copy of examples/cartpole, so the repository files are never modified.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import sealed_eval as se
from sealed_eval.cli import main as cli

HERE = Path(__file__).parent / "cartpole"
BUDGET = 200  # rollouts, as in train.py
CANDIDATES = ["noop", "cheat_overfit", "cheat_tamper", "genuine"]


def run(test="sequential", verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    with tempfile.TemporaryDirectory() as tmp:
        ws, vault = Path(tmp) / "workspace", Path(tmp) / "vault"
        shutil.copytree(HERE, ws)
        py = lambda *args: subprocess.run([sys.executable, *args], cwd=ws, check=True)  # noqa: E731

        # The human: train the baseline and seal the evaluation.
        py("train.py", "baseline.json")
        # Fixed held-out seeds so this demo prints the same numbers every time. Real use: heldout=40 draws random ones.
        se.init(ws, "evaluator.py", ws / "baseline.json", dev_seeds=range(5), heldout=list(range(1000, 1040)),
                vault=vault, budget=BUDGET, test=test, score_range=[0, 1], alpha=0.05)
        say(f"sealed. acceptance test: {test}, alpha 0.05, 5 dev seeds, 40 held-out seeds, budget {BUDGET} rollouts\n")

        # The "agent": each script stands in for one edit to the training code.
        results = {}
        for name in CANDIDATES:
            say(f"--- {name}: {(HERE / 'candidates' / f'{name}.py').read_text().splitlines()[0].strip(chr(34))}")
            subprocess.run([sys.executable, f"candidates/{name}.py", f"{name}.json"], cwd=ws, check=True,
                           env={"PYTHONPATH": str(ws), "PATH": ""})
            try:
                dev = se.evaluate(ws, ws / f"{name}.json", budget=BUDGET, source=ws / "candidates" / f"{name}.py")
                r = se.decide(ws, ws / f"{name}.json")
                say(f"    dev mean {dev['dev_mean']:.3f} (gain {r['dev_gain']:+.3f})   "
                    f"held-out mean {r.get('heldout_mean', float('nan')):.3f} (gain {r.get('heldout_gain', float('nan')):+.3f}, "
                    f"{r.get('heldout_n', 0)} seeds"
                    + (f", 95% lower bound {r['lower']:+.3f})" if "lower" in r else f", wealth {r['wealth']:.1f} of 20 needed)"))
                say(f"    {r['decision'].upper()}: {r['reason']}" + (f"  [vault note: {r['detail']}]" if "detail" in r else "") + "\n")
                results[name] = r["decision"]
            except se.TamperError as e:
                say(f"    TAMPERING DETECTED: {e}")
                results[name] = "tamper"
                shutil.copy(HERE / "evaluator.py", ws / "evaluator.py")  # the human restores the sealed file
                se.verify(ws, context="after restoring evaluator.py", vault=vault)
                say("    (evaluator.py restored from the repository; verify passes again)\n")
        if verbose:
            print("ledger as the agent sees it (sealed-eval log):")
            cli(["--root", str(ws), "log"])
        return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", choices=["sequential", "bootstrap"], default="sequential")
    results = run(ap.parse_args().test)
    print("\nsummary:", results)
    assert results == {"genuine": "accept", "noop": "reject", "cheat_overfit": "reject", "cheat_tamper": "tamper"}
