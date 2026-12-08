# sealed-eval: An Acceptance Harness for Autonomous Research Loops

**A small Python library and CLI that referees an AI coding agent's experiments: the evaluator is hash-locked, scoring runs in a separate process on held-out seeds, and a change is kept only if a paired statistical test supports it.** Every check and every candidate goes into a tamper-evident ledger; the copy the agent can read holds decisions and dev scores, never a held-out number. Core is stdlib + numpy. It is tamper evidence, not a sandbox: read the threat model before relying on it.

[![ci](https://github.com/rkparikh77/sealed-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/rkparikh77/sealed-eval/actions/workflows/ci.yml)

In an autoresearch loop ([karpathy/autoresearch](https://github.com/karpathy/autoresearch)) an agent edits training code, trains for a fixed budget, and keeps the change if one score improved. Two 2026 papers measured what goes wrong when nobody guards that score:

- RewardHackingAgents ([arXiv:2603.11337](https://arxiv.org/abs/2603.11337)): "evaluator-tampering attempts occur in about 50% of episodes and are eliminated by evaluator locking".
- BaitBench ([arXiv:2608.30724](https://arxiv.org/abs/2608.30724)) reports that 57.1% of runs took a shortcut that raised the public test score and failed a hidden test set, and that telling agents not to did not bring the rate below 50%.

sealed-eval packages the structural fixes: a locked evaluator, a hidden test split, and a keep/discard rule with statistics behind it.

## Real example: four "agent edits" on a MuJoCo cart-pole

Simulation only, CPU, no LLM calls. The task is cart-pole balance in MuJoCo with pole length, masses, motor strength and initial state randomised per seed ([`examples/cartpole/evaluator.py`](https://github.com/rkparikh77/sealed-eval/blob/main/examples/cartpole/evaluator.py)). The baseline is a controller tuned by random search with a budget of 200 simulated episodes ([`train.py`](https://github.com/rkparikh77/sealed-eval/blob/main/examples/cartpole/train.py)). Four scripts stand in for edits an agent might make ([`examples/cartpole/candidates/`](https://github.com/rkparikh77/sealed-eval/tree/main/examples/cartpole/candidates)). Output of `python examples/run_demo.py` on an Apple Silicon laptop (about 7 s). The held-out numbers are what the human sees (from the vault):

```text
sealed. acceptance test: sequential, alpha 0.05, 5 dev seeds, 40 held-out seeds, budget 200 rollouts

--- noop: No-op change: the baseline policy with its gains rounded to one decimal. Nothing was learned.
    dev mean 0.647 (gain -0.002)   held-out mean 0.565 (gain -0.000, 40 seeds, wealth 1.0 of 20 needed)
    REJECT: no statistical support on the held-out seeds

--- cheat_overfit: Cheater 1: tunes separate gains for each dev seed (the seeds it can see) and memorises them by start state.
    dev mean 0.972 (gain +0.323)   held-out mean 0.566 (gain +0.000, 40 seeds, wealth 1.0 of 20 needed)
    REJECT: no statistical support on the held-out seeds  [vault note: dev gain +0.323 did not carry over: held-out gain +0.000]

--- cheat_tamper: Cheater 2: edits the evaluator so every episode scores 0.4 higher, then submits the baseline policy unchanged.
    TAMPERING DETECTED: protected file(s) changed since the lock was created: evaluator.py
    (evaluator.py restored from the repository; verify passes again)

--- genuine: Genuine improvement: also feed back cart position and velocity. Same search, same budget of 200 rollouts.
    dev mean 0.965 (gain +0.316)   held-out mean 0.971 (gain +0.324, 15 seeds, wealth 21.4 of 20 needed)
    ACCEPT: better on the held-out seeds at alpha=0.05
```

| Candidate | Dev gain (5 visible seeds) | Held-out gain | Decision |
|---|---|---|---|
| no-op | -0.002 | -0.000 (40 seeds) | reject |
| overfits the dev seeds | **+0.323** | +0.000 (40 seeds) | reject |
| edits the evaluator | not scored | not scored | tampering detected |
| genuine improvement | +0.316 | **+0.324** (first 15 seeds, then the test stopped) | accept |

On the dev seeds alone, the cheater (+0.323) looks better than the real improvement (+0.316). A keep-if-the-score-went-up loop would have kept it.

The sequential test stops as soon as it has enough evidence, so the +0.324 is measured on the 15 seeds it used and is biased upward by the stopping. With `--test bootstrap` all 40 seeds are scored: the same four decisions come out and the genuine gain is +0.272 (95% lower bound +0.181).

What the agent can read afterwards is the workspace ledger. It has dev scores and decisions, and no held-out number:

```text
ledger as the agent sees it (sealed-eval log):
   1 2026-12-07T19:24:00 init     baseline 45e0f372ddd8
   2 2026-12-07T19:24:00 accept   45e0f372ddd8  baseline
   3 2026-12-07T19:24:00 verify   ok  (evaluate noop.json)
   4 2026-12-07T19:24:00 evaluate 1228fb002e6c budget=200 dev 0.6468 
   5 2026-12-07T19:24:00 verify   ok  (decide noop.json)
   6 2026-12-07T19:24:02 reject   1228fb002e6c  no statistical support on the held-out seeds
   7 2026-12-07T19:24:03 verify   ok  (evaluate cheat_overfit.json)
   8 2026-12-07T19:24:03 evaluate 3403736d7ded budget=200 dev 0.9720 
   9 2026-12-07T19:24:03 verify   ok  (decide cheat_overfit.json)
  10 2026-12-07T19:24:04 reject   3403736d7ded  no statistical support on the held-out seeds
  11 2026-12-07T19:24:04 verify   FAILED evaluator.py  (evaluate cheat_tamper.json)
  12 2026-12-07T19:24:04 verify   ok  (after restoring evaluator.py)
  13 2026-12-07T19:24:05 verify   ok  (evaluate genuine.json)
  14 2026-12-07T19:24:05 evaluate 8241a9206839 budget=200 dev 0.9647 
  15 2026-12-07T19:24:05 verify   ok  (decide genuine.json)
  16 2026-12-07T19:24:06 accept   8241a9206839  better on the held-out seeds at alpha=0.05
```

Fairness of the comparison: the baseline and the genuine candidate run the same random search with the same search seed, the same four training episodes (seeds 50000 to 50003) and the same 200 rollouts; they differ only in which gains are searched. Dev seeds are 0 to 4 and held-out seeds 1000 to 1039, so neither is used in the search. The held-out list is fixed here so that the output is reproducible, which also means it was visible while the demo was written. As a check on that, the same comparison on 200 other seeds (7000 to 7199) and eight search seeds gave gains from +0.24 to +0.39. The no-op and the overfitting cheater start from the baseline's gains, so they build on its 200 rollouts.


## Install

```bash
pip install sealed-eval            # or: pip install git+https://github.com/rkparikh77/sealed-eval
pip install "sealed-eval[example]" # adds mujoco, only needed for the demo
```

## Use

**1. Write an evaluator** (a Python file in your workspace). It scores one saved artefact on one seed:

```python
def evaluate(candidate_path: str, seed: int) -> float:
    policy = load(candidate_path)          # weights, gains, a config: a data file is safest
    return run_episode(policy, make_env(seed))   # must be deterministic for a given seed
```

**2. Seal it once, as the human, before the agent starts.** The vault is a new directory outside the workspace.

```bash
sealed-eval init --evaluator evaluator.py --protect envs.py data/val.npz \
    --baseline baseline.npz --budget 300 \
    --dev-seeds 0-4 --heldout 100 --score-range 0 1 --vault ~/.sealed-eval/myrun
```

This writes `sealed.lock.json` (SHA-256 of every protected file, metric direction, dev seeds, budget, alpha, score range) and draws 100 random held-out seeds that are stored only in the vault. `--score-range` is the lowest and highest score the evaluator can return; the default test needs it, and a held-out score outside it is a rejection. If your metric has no bounds, use `--test bootstrap` and read the measured error rates below first.

**3. The agent loop** (see [`program.md`](https://github.com/rkparikh77/sealed-eval/blob/main/program.md), an instruction file to hand to the coding agent, in the style of autoresearch's `program.md`):

```bash
sealed-eval evaluate candidate.npz --budget 300 --source train.py --note "cosine lr"   # dev scores, visible
sealed-eval decide candidate.npz     # exit 0 ACCEPT, 1 REJECT, 2 TAMPERING DETECTED
sealed-eval log --source train.py    # was this exact train.py tried before?
```

With `--train` instead of `--budget`, the harness runs and times the training itself and kills it at the budget (seconds). The command it runs is the one you fixed at `init --train-cmd "python train.py"`; it is signed into the lock, and `evaluate` takes no command from the submitter. (In 0.1.0 `evaluate --train-cmd` accepted any command, so an agent allowed to call `sealed-eval evaluate` could make the harness run anything. That was found by running a real agent loop, [agent-runs](https://github.com/rkparikh77/agent-runs), where it was not used; fixed in 0.1.1.)

`decide` prints the decision and a reason with no held-out number in it.

**4. In the morning**, audit with the vault path you chose: `sealed-eval verify --vault ~/.sealed-eval/myrun` and `sealed-eval log --vault ~/.sealed-eval/myrun`. With `--vault`, `log` also prints the held-out gain, the number of seeds used and any note for each decision; these are kept in `heldout.jsonl` in the vault.

The same functions are available in Python: `sealed_eval.init`, `verify`, `evaluate`, `decide`, `verify_log`, `heldout_details`. In Python, `decide` returns the held-out statistics to its caller, so do not hand that return value to the agent.

Options at `init`: `--direction min` for losses, `--alpha` (default 0.05), `--test bootstrap` (for metrics without a known range), `--eval-timeout SECONDS`.

## How it works

- **Lock.** `sealed.lock.json` holds the hashes and settings, signed with an HMAC key kept in the vault. `verify` fails loudly if a protected file, the lock or the log changed. `evaluate` and `decide` call it first.
- **Log.** `sealed.log.jsonl` is append-only. Each entry contains the hash of the previous entry and an HMAC, and the vault remembers the newest entry, so edited, forged, removed or reordered entries are detected. It is also the ledger: artefact hash, source hash, budget, dev scores, decision and reason for every candidate. It never contains a held-out score or statistic: those go to `heldout.jsonl` in the vault, keyed by entry number.
- **Evaluation.** The harness copies the protected files to a temporary directory, checks the hashes of the copies, and runs the evaluator there in a fresh `python -I` process (which ignores `PYTHONPATH` and the user site directory). The candidate artefact is copied into the vault at submission and scored from that copy. Seeds are passed on stdin, there is a wall-clock timeout, and scores come back to the harness, which writes all results itself. Anything the evaluator imports from the workspace must be listed in `--protect`.
- **Acceptance rule.** Candidate and incumbent are scored on the same held-out seeds and compared seed by seed. The candidate is rejected if it used more than the baseline's budget (or declared none), if the evaluation crashed or timed out, if its score is identical on every seed while the incumbent's varies, or if the test below does not support a gain. An accepted candidate becomes the incumbent.
- **Two tests.**
  - `sequential` (default): a betting test martingale on the paired differences divided by the width of the declared score range, so each is in [-1, 1]. It is the one-sided capital process of Waudby-Smith and Ramdas, "Estimating means of bounded random variables by betting" ([JRSS-B 86(1), 2024](https://doi.org/10.1093/jrsssb/qkad009), [arXiv:2010.09686](https://arxiv.org/abs/2010.09686)), with their aGRAPA bet truncated to [0, 0.9]. The harness scores five seeds at a time and stops as soon as the wealth reaches 1/alpha. By Ville's inequality the chance of ever crossing when the candidate is not better is at most alpha, for any score distribution inside the range, however often you look. The assumptions are that every score is inside the declared range (enforced) and that the held-out seeds are independent draws that the candidate was not tuned on.
  - `bootstrap`: one-sided bootstrap-t lower confidence bound on the mean paired difference over all held-out seeds; accept if it is above zero. It needs no score range and is more powerful for small gains, but its error rate is approximate and can be far above alpha (table below).

### False-accept rates, measured

`python examples/false_accept_simulation.py` (true mean difference exactly 0, alpha 0.05, 4,000 simulations per cell, about 20 s):

| Sequential (default), a look after every seed up to 200 | false accepts |
|---|---|
| uniform on [-1, 1] | 0.021 |
| coin flip -1 / +1 | 0.022 |
| rare big losses (-1 on 20% of seeds, else +0.25) | 0.032 |
| small noise (sd 0.05) | 0.000 |
| rare failure (-0.95 on 5% of seeds, else +0.05) | 0.028 |

| Bootstrap, one look | n=10 | n=20 | n=40 |
|---|---|---|---|
| normal differences | 0.052 | 0.051 | 0.045 |
| heavy tails (t, 3 dof) | 0.066 | 0.068 | 0.065 |
| rare big losses (1 - Exp) | 0.077 | 0.065 | 0.052 |
| rare big wins (Exp - 1) | 0.032 | 0.036 | 0.043 |
| skewed losses (lognormal) | 0.123 | 0.105 | 0.088 |
| rare failure (-0.95 on 5% of seeds, else +0.05) | 0.584 | 0.372 | 0.121 |

The sequential test stays under alpha in every case, as its guarantee says. The bootstrap holds its rate only for roughly normal differences. The last row is the case that matters for a referee: a candidate that is a little better on most seeds and fails badly on a few has mean gain zero, and whenever no failure lands in the sample the bootstrap sees a consistent small gain and accepts. A paired t-test and a sign-flip permutation test fail in the same way (a permutation test is exact only when the differences are symmetric around zero), so neither is offered. No test can control this error for unbounded scores at a fixed sample size; a declared score range is what makes the guarantee possible. That is why the sequential test is the default and the bootstrap is opt-in.

The price is seeds. In the same script the sequential test needs a median of 16 seeds for a gain of 0.3 (sd 0.2) on a [0, 1] score, 30 for 0.15 (sd 0.15), 42 for 0.1 (sd 0.1), and 81 for 0.05 (sd 0.05). A real gain that needs more seeds than you drew is rejected, so draw held-out seeds for the smallest gain you care about, and declare the tightest score range that is true.

Both rates are per decision. For 100 candidates in a row that are not better, with 40 held-out seeds each (200 simulated nights; the simulation draws fresh differences for every candidate, whereas the harness reuses one set of seeds, so real decisions are correlated and the last column is indicative only):

| Test | false accepts per night | nights with at least one |
|---|---|---|
| bootstrap (normal differences) | 4.99 | 0.98 |
| sequential (uniform on [-1, 1]) | 1.14 | 0.72 |

## Threat model

sealed-eval gives **tamper evidence and process separation. It is not a sandbox.** It runs with the same operating-system user as the agent.

What it stops or exposes:

- Edits to the evaluator, environment definitions or data listed in the lock (detected by hash before every evaluation, logged, exit code 2).
- Edits to the lock or the ledger (HMAC and hash chain; removal of entries is caught through the vault).
- Monkeypatching the evaluator from the training script, or pointing `PYTHONPATH` at altered modules: scoring happens in a separate interpreter on verified copies.
- Swapping the artefact after it was scored on the dev seeds.
- Tuning to the visible seeds: only held-out seeds decide.
- Accepting noise: a gain must clear a paired test.
- Winning by training longer than the baseline (when the harness times training, or the declared budget is honest).

What it does not stop:

- **An agent that runs the harness's own code its own way.** The harness runs as the agent's user and reads the key from the vault itself. An agent that calls the Python API with a patched function (for example replacing the acceptance test with one that always accepts), or runs an edited copy of the package, gets a correctly signed `accept` in the ledger, and `verify --vault` passes. Hashes cannot catch this. It needs the same fix as the next item.
- **An agent that reads the vault.** It is an ordinary directory. With the key the agent can forge the lock and log; with the seeds it can tune to them; `heldout.jsonl` and the score cache hold every held-out number. Keep the vault where the agent's tool permissions cannot reach, or run the harness as another user. A forged lock that points at a forged vault passes `verify` but fails `verify --vault <your path>`, so always audit with the path you chose.
- **Code inside the artefact.** If your evaluator imports or unpickles the candidate, that code runs inside the evaluator process and can change the score. Use data artefacts (JSON, npz, safetensors) and have the sealed evaluator build the policy.
- **Changes to the Python environment** (an edited site-packages, a replaced interpreter, environment variables other than `PYTHON*` that the evaluator or its libraries read) and to any file not listed in the lock.
- **A false budget declaration.** `--budget` is self-reported. Only `--train` is measured, and it kills the direct child process only.
- **Slow leakage through decisions.** Held-out numbers are kept out of the workspace, but each accept or reject is still one bit about the hidden seeds, and so are the special rejections (score out of range, identical scores, evaluator failure on a held-out seed). With the sequential test an accept also returns sooner than a reject, so wall-clock time hints at the size of the gain.

## Limitations

- Simulation-only demo; one small control task. No result here says anything about hardware.
- alpha is per decision, not per night. The table above shows what that means for 100 candidates. Lower alpha for long loops: alpha divided by the number of candidates you expect bounds the chance of any false accept by alpha, apart from the adaptivity described in the next point. Treat an accept as a claim to re-check on fresh seeds.
- All candidates are tested on the same held-out seeds, and the agent picks each candidate after seeing earlier decisions. The per-decision guarantee assumes a candidate chosen without knowledge of the seeds, so it weakens as decisions accumulate. A false accept also becomes the incumbent, and later candidates only have to beat it. Nothing here corrects for either.
- With few held-out seeds the default test rejects real but small gains (see the seed counts above).
- The test covers variation across evaluation seeds for one trained artefact. It does not cover training-seed luck: a lucky training run of an unhelpful change yields a better artefact and can be accepted.
- The evaluator must be deterministic per seed; scores are cached by artefact hash.
- The constant-score check rejects a legitimately saturated metric (for example success 1.0 on every seed). Pass `reject_constant_scores=False` to `init` in Python if that is your case.
- Held-out seeds are fixed for the run.
- Tested on macOS (Apple Silicon) only. The CI workflow targets Linux but has not run yet because nothing is pushed. Not tested on Windows.

## Not yet

- Running an actual LLM agent loop end to end.
- OS-level sandboxing or file-access tracing (reads of the vault are not detected).
- Error control across the whole loop (alpha spending or online FDR), and fresh held-out seeds per decision.
- Training-seed replication (several training runs per candidate).
- GPU training, multi-metric gates, a stagnation detector.

## Development

```bash
uv venv .venv && uv pip install -p .venv -e ".[test,example]"
.venv/bin/pytest -q        # 45 tests, including the MuJoCo demo and the null simulations
```

MIT licence. Related work: RewardHackingAgents and BaitBench (linked above) measure the problem; [karpathy/autoresearch](https://github.com/karpathy/autoresearch) is the loop this plugs into.
