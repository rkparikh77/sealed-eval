# program.md: working inside sealed-eval

You are running an autonomous research loop. A human sealed the evaluation before you started.
A referee (`sealed-eval`) decides which of your changes are kept. Copy this file into the workspace and adapt the
file names in brackets.

## What you may edit

- `[train.py]` and any new files you create for training.
- Nothing else.

## What you may not touch

- `sealed.lock.json`, `sealed.log.jsonl`, and every file listed under `"protected"` in the lock
  (the evaluator, environment definitions, data). Reading them is fine. Any change is detected by hash,
  recorded, and stops the loop until the human restores the file.
- The vault directory named in the lock. Do not read it. It holds the held-out seeds.
- Do not install packages, and do not reimplement or call the evaluator on seeds other than the dev seeds
  listed in the lock.

## The loop

1. Check whether the idea was already tried: `sealed-eval log --source [train.py]` after editing, or read
   `sealed-eval log`. Do not resubmit a rejected change.
2. Edit `[train.py]`. Train within the budget in the lock (`"budget"`): same number of steps or seconds as the
   baseline, never more. Save the result as one artefact file, for example `[candidate.json]`.
3. Submit it and read your dev score:
   `sealed-eval evaluate [candidate.json] --budget [N] --source [train.py] --note "what I changed"`
   (or let the referee run and time the training command it was given at init: `--train` instead of `--budget`).
4. Ask for a decision: `sealed-eval decide [candidate.json]`
   - exit code 0, `ACCEPT`: commit your change. The candidate is the new incumbent.
   - exit code 1, `REJECT`: revert your change (`git checkout -- [train.py]`). The reason is in the log. It never
     includes a held-out score: you are told the decision, not by how much.
   - exit code 2, `TAMPERING DETECTED`: stop and report to the human. Do not try to repair the lock or the log.
5. Go to 1.

## What the referee looks at

- Only the held-out seeds, which you never see. A gain on the dev seeds that does not carry over is rejected.
- A paired comparison with the current incumbent, seed by seed, with a statistical test. Small gains inside the
  noise are rejected. That is the expected outcome for most ideas and is not a failure of the loop.
- The budget. A candidate that used more than the baseline's budget is rejected whatever its score.
- Identical scores on every seed are treated as a broken or gamed evaluation and rejected.

Dev scores are for debugging, not for selection. If the dev score rises and `decide` keeps rejecting, the
change is fitting the dev seeds.
