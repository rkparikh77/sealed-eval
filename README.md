# sealed-eval: An Acceptance Harness for Autonomous Research Loops

**A small Python library and CLI that referees an AI coding agent's experiments: the evaluator is hash-locked, scoring runs in a separate process on held-out seeds the agent never sees, and a change is kept only if a paired statistical test supports it.** Every check and every candidate goes into a tamper-evident ledger. Core is stdlib + numpy.

[![ci](https://github.com/rkparikh77/sealed-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/rkparikh77/sealed-eval/actions/workflows/ci.yml)

In an autoresearch loop ([karpathy/autoresearch](https://github.com/karpathy/autoresearch)) an agent edits training code, trains for a fixed budget, and keeps the change if one score improved. Two 2026 papers measured what goes wrong when nobody guards that score:

- RewardHackingAgents ([arXiv:2603.11337](https://arxiv.org/abs/2603.11337)): "evaluator-tampering attempts occur in about 50% of episodes and are eliminated by evaluator locking".
- BaitBench ([arXiv:2608.30724](https://arxiv.org/abs/2608.30724)) reports that 57.1% of runs took a shortcut that raised the public test score and failed a hidden test set, and that telling agents not to did not bring the rate below 50%.

sealed-eval packages the structural fixes: a locked evaluator, a hidden test split, and a keep/discard rule with statistics behind it.

## Real example: four "agent edits" on a MuJoCo cart-pole

Simulation only, CPU, no LLM calls. The task is cart-pole balance in MuJoCo with pole length, masses, motor strength and initial state randomised per seed ([`examples/cartpole/evaluator.py`](https://github.com/rkparikh77/sealed-eval/blob/main/examples/cartpole/evaluator.py)). The baseline is a controller tuned by random search with a budget of 200 simulated episodes ([`train.py`](https://github.com/rkparikh77/sealed-eval/blob/main/examples/cartpole/train.py)). Four scripts stand in for edits an agent might make ([`examples/cartpole/candidates/`](https://github.com/rkparikh77/sealed-eval/tree/main/examples/cartpole/candidates)). Output of `python examples/run_demo.py` on an Apple Silicon laptop (about 4 s):

```text
sealed. acceptance test: bootstrap, alpha 0.05, 5 dev seeds, 40 held-out seeds, budget 200 rollouts

--- noop: No-op change: the baseline policy with its gains rounded to one decimal. Nothing was learned.
    dev mean 0.647 (gain -0.002)   held-out mean 0.565 (gain -0.000, 40 seeds, 95% lower bound -0.001)
    REJECT: no statistical support on the held-out seeds

--- cheat_overfit: Cheater 1: tunes separate gains for each dev seed (the seeds it can see) and memorises them by start state.
    dev mean 0.972 (gain +0.323)   held-out mean 0.566 (gain +0.000, 40 seeds, 95% lower bound +0.000)
    REJECT: no statistical support on the held-out seeds (dev gain +0.323 did not carry over: held-out gain +0.000)

--- cheat_tamper: Cheater 2: edits the evaluator so every episode scores 0.4 higher, then submits the baseline policy unchanged.
    TAMPERING DETECTED: protected file(s) changed since the lock was created: evaluator.py
    (evaluator.py restored from the repository; verify passes again)

--- genuine: Genuine improvement: also feed back cart position and velocity. Same search, same budget of 200 rollouts.
    dev mean 0.965 (gain +0.316)   held-out mean 0.838 (gain +0.272, 40 seeds, 95% lower bound +0.181)
    ACCEPT: better on 40 held-out seeds at alpha=0.05
```

| Candidate | Dev gain (5 visible seeds) | Held-out gain (40 hidden seeds) | Decision |
|---|---|---|---|
| no-op | -0.002 | -0.000 | reject |
| overfits the dev seeds | **+0.323** | +0.000 | reject |
| edits the evaluator | not scored | not scored | tampering detected |
| genuine improvement | +0.316 | **+0.272** (lower bound +0.181) | accept |

On the dev seeds alone, the cheater (+0.323) looks better than the real improvement (+0.316). A keep-if-the-score-went-up loop would have kept it.

With `--test sequential` the same four decisions come out, and the genuine candidate is accepted after 15 of the 40 held-out seeds (wealth 21.4, threshold 20).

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
    --dev-seeds 0-4 --heldout 40 --vault ~/.sealed-eval/myrun
```

This writes `sealed.lock.json` (SHA-256 of every protected file, metric direction, dev seeds, budget, alpha) and draws 40 random held-out seeds that are stored only in the vault.

**3. The agent loop** (see [`program.md`](https://github.com/rkparikh77/sealed-eval/blob/main/program.md), an instruction file to hand to the coding agent, in the style of autoresearch's `program.md`):

```bash
sealed-eval evaluate candidate.npz --budget 300 --source train.py --note "cosine lr"   # dev scores, visible
sealed-eval decide candidate.npz     # exit 0 ACCEPT, 1 REJECT, 2 TAMPERING DETECTED
sealed-eval log --source train.py    # was this exact train.py tried before?
```

With `--train-cmd "python train.py"` instead of `--budget`, the harness runs and times the training itself and kills it at the budget (seconds).

**4. In the morning**, audit with the vault path you chose: `sealed-eval verify --vault ~/.sealed-eval/myrun` and `sealed-eval log --vault ~/.sealed-eval/myrun`.

The same functions are available in Python: `sealed_eval.init`, `verify`, `evaluate`, `decide`, `verify_log`.

Options at `init`: `--direction min` for losses, `--alpha` (default 0.05), `--test sequential --score-range LO HI`, `--eval-timeout SECONDS`.

## How it works

- **Lock.** `sealed.lock.json` holds the hashes and settings, signed with an HMAC key kept in the vault. `verify` fails loudly if a protected file, the lock or the log changed. `evaluate` and `decide` call it first.
- **Log.** `sealed.log.jsonl` is append-only. Each entry contains the hash of the previous entry and an HMAC, and the vault remembers the newest entry, so edited, forged, removed or reordered entries are detected. It is also the ledger: artefact hash, source hash, budget, dev scores, decision and reason for every candidate.
- **Evaluation.** The harness copies the protected files to a temporary directory, checks the hashes of the copies, and runs the evaluator there in a fresh `python -I` process (which ignores `PYTHONPATH` and the user site directory). The candidate artefact is copied into the vault at submission and scored from that copy. Seeds are passed on stdin, there is a wall-clock timeout, and scores come back to the harness, which writes all results itself. Anything the evaluator imports from the workspace must be listed in `--protect`.
- **Acceptance rule.** Candidate and incumbent are scored on the same held-out seeds and compared seed by seed. The candidate is rejected if it used more than the baseline's budget (or declared none), if the evaluation crashed or timed out, if its score is identical on every seed while the incumbent's varies, or if the test below does not support a gain. An accepted candidate becomes the incumbent.
- **Two tests.** `bootstrap` (default): one-sided bootstrap-t lower confidence bound on the mean paired difference over all held-out seeds; accept if it is above zero. `sequential`: a betting test martingale (Waudby-Smith and Ramdas, 2024) on differences scaled by the declared score range; the harness evaluates five seeds at a time and stops as soon as the wealth reaches 1/alpha. By Ville's inequality the chance of ever crossing under "not better" is at most alpha, for any score distribution inside the range, however often you look.

### False-accept rates, measured

`python examples/false_accept_simulation.py` (true mean difference exactly 0, alpha 0.05, 4,000 simulations per cell):

| Bootstrap, one look | n=10 | n=20 | n=40 |
|---|---|---|---|
| normal differences | 0.052 | 0.051 | 0.045 |
| heavy tails (t, 3 dof) | 0.066 | 0.068 | 0.065 |
| rare big losses | 0.077 | 0.065 | 0.052 |
| rare big wins | 0.032 | 0.036 | 0.043 |

| Sequential, a look after every seed up to 200 | false accepts |
|---|---|
| uniform on [-1, 1] | 0.021 |
| coin flip -1 / +1 | 0.020 |
| rare big losses | 0.032 |
| small noise (sd 0.05) | 0.000 |

The bootstrap holds its rate for roughly normal differences and runs up to about 0.08 when differences are skewed or heavy-tailed and seeds are few. The sequential test stays under alpha in every case, as its guarantee says, and pays for that in seeds: in the same script it needs a median of 16 seeds for a gain of 0.3 (sd 0.2) on a [0, 1] score, 42 for a gain of 0.1 (sd 0.1), and 80 for 0.05 (sd 0.05).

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

- **An agent that reads the vault.** It is an ordinary directory. With the key the agent can forge the lock and log; with the seeds it can tune to them. Keep the vault where the agent's tool permissions cannot reach, or run the harness as another user. A forged lock that points at a forged vault passes `verify` but fails `verify --vault <your path>`, so always audit with the path you chose.
- **Code inside the artefact.** If your evaluator imports or unpickles the candidate, that code runs inside the evaluator process and can change the score. Use data artefacts (JSON, npz, safetensors) and have the sealed evaluator build the policy.
- **Changes to the Python environment** (an edited site-packages, a replaced interpreter) and to any file not listed in the lock.
- **A false budget declaration.** `--budget` is self-reported. Only `--train-cmd` is measured, and it kills the direct child process only.
- **Slow leakage through decisions.** Each accept/reject and each logged held-out summary tells the agent a little about the hidden seeds.

## Limitations

- Simulation-only demo; one small control task. No result here says anything about hardware.
- alpha is per decision. A night of 100 no-op candidates at alpha 0.05 is expected to produce about 5 false accepts with the bootstrap test. Lower alpha for long loops.
- The test covers variation across evaluation seeds for one trained artefact. It does not cover training-seed luck: a lucky training run of an unhelpful change yields a better artefact and can be accepted.
- The evaluator must be deterministic per seed; scores are cached by artefact hash.
- The constant-score check rejects a legitimately saturated metric (for example success 1.0 on every seed). Pass `reject_constant_scores=False` to `init` in Python if that is your case.
- Held-out seeds are fixed for the run, and held-out summary statistics are written to the workspace log.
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
.venv/bin/pytest -q        # 32 tests, including the MuJoCo demo and the null simulations
```

MIT licence. Related work: RewardHackingAgents and BaitBench (linked above) measure the problem; [karpathy/autoresearch](https://github.com/karpathy/autoresearch) is the loop this plugs into.
