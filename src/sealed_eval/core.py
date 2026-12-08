"""Sealed evaluation spec, tamper-evident log, subprocess evaluation and the accept/reject decision.

Two places hold state:
  <root>/sealed.lock.json, <root>/sealed.log.jsonl   the workspace: the agent can read these. The log holds
                                                      dev scores and each decision, never a held-out number.
  <vault>/                                            outside the workspace: key, held-out seeds, held-out
                                                      per-seed scores and decision statistics (heldout.jsonl),
                                                      copies of submitted artefacts
"""
import hashlib
import hmac
import json
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .stats import bootstrap_test, sequential_test

LOCK, LOG, DETAILS = "sealed.lock.json", "sealed.log.jsonl", "heldout.jsonl"


class TamperError(Exception):
    """A protected file, the lock or the log no longer matches what was sealed."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _mac(key, obj):
    return hmac.new(bytes.fromhex(key), _canon(obj), hashlib.sha256).hexdigest()


def _secret(vault):
    return json.loads((Path(vault) / "secret.json").read_text())


# ---------------------------------------------------------------- lock

def init(root, evaluator, baseline, dev_seeds, heldout, vault, protect=(), direction="max", budget=None,
         alpha=0.05, test="sequential", score_range=None, eval_timeout_s=600, reject_constant_scores=True,
         train_cmd=None):
    """Seal the evaluation. Run once, by the human, before the agent starts.

    evaluator: Python file (relative to root) defining evaluate(candidate_path: str, seed: int) -> float.
    heldout:   a list of seeds, or an int n to draw n random ones. They are stored only in the vault.
    budget:    what the baseline was given (training steps or seconds); candidates may not exceed it.
    train_cmd: the one training command the harness may run and time (evaluate(..., train=True)). It is fixed
               here by the human and signed into the lock, so the submitter cannot make the harness run
               anything else.
    test:      "sequential" (default) keeps its false-accept rate at alpha for any scores inside score_range.
               "bootstrap" needs no range but has no such guarantee (see the README for measured rates).
    """
    root, vault = Path(root).resolve(), Path(vault).resolve()
    if root == vault or root in vault.parents:
        raise ValueError("the vault must be outside the workspace the agent edits")
    if direction not in ("max", "min") or test not in ("bootstrap", "sequential"):
        raise ValueError("direction must be max|min and test must be bootstrap|sequential")
    if test == "sequential" and score_range is None:
        raise ValueError("the default sequential test needs score_range=[lo, hi] (--score-range LO HI): its "
                         "guarantee holds for bounded scores. For an unbounded metric choose test='bootstrap' "
                         "(--test bootstrap), which has no guaranteed false-accept rate")
    if score_range is not None and not score_range[0] < score_range[1]:
        raise ValueError("score_range must be [lo, hi] with lo < hi")
    if (root / LOCK).exists() or (vault / "secret.json").exists():
        raise FileExistsError("already sealed: refusing to overwrite an existing lock or vault")
    seeds = [secrets.randbelow(2**31) for _ in range(heldout)] if isinstance(heldout, int) else list(heldout)
    if set(seeds) & set(dev_seeds):
        raise ValueError("dev and held-out seeds overlap")
    vault.mkdir(parents=True)
    os.chmod(vault, 0o700)
    key = secrets.token_hex(32)
    (vault / "secret.json").write_text(json.dumps({"key": key, "heldout_seeds": seeds}))
    os.chmod(vault / "secret.json", 0o600)
    files = sorted({str(evaluator), *map(str, protect)})
    lock = {
        "version": 1, "evaluator": str(evaluator), "protected": {f: sha256_file(root / f) for f in files},
        "direction": direction, "dev_seeds": list(dev_seeds), "n_heldout": len(seeds),
        "heldout_commitment": _mac(key, seeds), "budget": budget, "alpha": alpha, "test": test,
        "score_range": score_range, "eval_timeout_s": eval_timeout_s,
        "reject_constant_scores": reject_constant_scores, "vault": str(vault), "train_cmd": train_cmd,
    }
    lock["mac"] = _mac(key, lock)
    (root / LOCK).write_text(json.dumps(lock, indent=2) + "\n")
    cid = _store(vault, baseline)
    _append(root, vault, "init", {"lock_mac": lock["mac"], "baseline": cid})
    dev = _scores(root, lock, cid, lock["dev_seeds"])
    _append(root, vault, "accept", {"candidate": cid, "reason": "baseline", "budget": budget,
                                    "dev_mean": float(np.mean(dev))})
    return lock


def _load_lock(root, vault=None):
    try:
        lock = json.loads((Path(root) / LOCK).read_text())
        lock_vault = Path(lock["vault"])
    except (ValueError, KeyError, TypeError):
        raise TamperError(f"{LOCK} is malformed: it was edited after it was sealed") from None
    if vault is not None and Path(vault).resolve() != lock_vault:
        raise TamperError(f"{LOCK} points at a different vault than the one given")
    key = _secret(lock_vault)["key"]
    body = {k: v for k, v in lock.items() if k != "mac"}
    if not hmac.compare_digest(_mac(key, body), lock.get("mac", "")):
        raise TamperError(f"{LOCK} was edited after it was sealed")
    return lock


def verify(root, context="manual", vault=None):
    """Check lock, log and every protected file. Appends the result to the log, then raises TamperError on failure.

    The lock names its own vault, so an agent could forge both. When auditing, pass the vault path you chose at init.
    """
    root = Path(root).resolve()
    lock = _load_lock(root, vault)
    verify_log(root, vault)
    changed = [f for f, h in lock["protected"].items()
               if not (root / f).is_file() or sha256_file(root / f) != h]
    _append(root, lock["vault"], "verify", {"ok": not changed, "changed": changed, "context": context})
    if changed:
        raise TamperError("protected file(s) changed since the lock was created: " + ", ".join(changed))
    return lock


# ---------------------------------------------------------------- log

def _append(root, vault, kind, data):
    path, head_path = Path(root) / LOG, Path(vault) / "head.json"
    head = json.loads(head_path.read_text()) if head_path.exists() else {"seq": 0, "hash": "0" * 64}
    entry = {"seq": head["seq"] + 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "type": kind, "data": data,
             "prev": head["hash"]}
    entry["hash"] = hashlib.sha256(_canon(entry)).hexdigest()
    entry["mac"] = _mac(_secret(vault)["key"], entry["hash"])
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    head_path.write_text(json.dumps({"seq": entry["seq"], "hash": entry["hash"]}))
    return entry


def verify_log(root, vault=None):
    """Return the log entries, or raise TamperError if any entry was edited, removed, reordered or forged."""
    root = Path(root).resolve()
    vault = _load_lock(root, vault)["vault"]
    key = _secret(vault)["key"]
    path = root / LOG
    try:
        entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    except json.JSONDecodeError as e:
        raise TamperError(f"{LOG} is not valid JSON lines: {e}") from None
    prev = "0" * 64
    for i, e in enumerate(entries, start=1):
        if not isinstance(e, dict):
            raise TamperError(f"{LOG} entry {i} is not a log entry")
        body = {k: v for k, v in e.items() if k not in ("hash", "mac")}
        if (e.get("seq") != i or e.get("prev") != prev or hashlib.sha256(_canon(body)).hexdigest() != e.get("hash")
                or not hmac.compare_digest(_mac(key, e["hash"]), e.get("mac", ""))):
            raise TamperError(f"{LOG} entry {i} was edited or does not chain to the entry before it")
        prev = e["hash"]
    head = json.loads((Path(vault) / "head.json").read_text())
    if head != {"seq": len(entries), "hash": prev}:
        raise TamperError(f"{LOG} has {len(entries)} entries but the vault recorded {head['seq']}: entries were removed or added")
    return entries


# ---------------------------------------------------------------- evaluation

# Runs inside the child. Seeds arrive on stdin (not argv, which `ps` shows); the evaluator's own prints go to stderr.
_RUNNER = """
import importlib.util, json, os, sys
out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)
ev, cand = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(ev))
spec = importlib.util.spec_from_file_location("sealed_evaluator", ev)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
json.dump([float(mod.evaluate(cand, s)) for s in json.load(sys.stdin)], out)
"""


def _store(vault, artefact):
    """Copy a submitted artefact into the vault under its hash, so it cannot change after submission."""
    cid = sha256_file(artefact)
    dst = Path(vault) / "artefacts" / cid
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(artefact, dst.with_suffix(".tmp"))
        os.replace(dst.with_suffix(".tmp"), dst)
    return cid


def _run(root, lock, cid, seeds):
    """Score one stored artefact on `seeds` in a fresh interpreter, using a verified copy of the protected files."""
    root, vault = Path(root), Path(lock["vault"])
    with tempfile.TemporaryDirectory() as tmp:
        for f, h in lock["protected"].items():  # copy first, then hash the copy: no gap between check and use
            dst = Path(tmp) / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / f, dst)
            if sha256_file(dst) != h:
                raise TamperError(f"protected file changed since the lock was created: {f}")
        cand = Path(tmp) / "candidate" / "artefact"
        cand.parent.mkdir()
        shutil.copyfile(vault / "artefacts" / cid, cand)
        proc = subprocess.run(  # -I: ignore PYTHONPATH, PYTHONSTARTUP and the user site directory
            [sys.executable, "-I", "-c", _RUNNER, str(Path(tmp) / lock["evaluator"]), str(cand)],
            input=json.dumps(list(seeds)), capture_output=True, text=True, cwd=tmp, timeout=lock["eval_timeout_s"])
    if proc.returncode != 0:
        raise RuntimeError("evaluator failed: " + proc.stderr.strip()[-500:])
    scores = json.loads(proc.stdout)
    if len(scores) != len(seeds) or not np.all(np.isfinite(scores)):
        raise RuntimeError("evaluator returned missing or non-finite scores")
    return scores


def _scores(root, lock, cid, seeds):
    """Per-seed scores, evaluated once and cached in the vault (the evaluator must be deterministic per seed)."""
    path = Path(lock["vault"]) / "scores" / f"{cid}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    missing = [s for s in seeds if str(s) not in cache]
    if missing:
        cache.update({str(s): v for s, v in zip(missing, _run(root, lock, cid, missing))})
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(cache))
    return [cache[str(s)] for s in seeds]


def heldout_details(vault):
    """Held-out statistics of every decision, by log entry number. Auditor only: this reads the vault."""
    path = Path(vault) / DETAILS
    return {d["seq"]: d for d in map(json.loads, path.read_text().splitlines())} if path.exists() else {}


def incumbent(entries):
    return [e for e in entries if e["type"] == "accept"][-1]["data"]


def evaluate(root, candidate, budget=None, source=None, note="", train=False):
    """Register a candidate artefact and score it on the dev seeds. This is the feedback the agent may see.

    budget:    what the candidate's training used, as declared by the submitter (same unit as the lock's budget).
    train:     instead of a declared budget, let the harness run the training command that was fixed at init,
               time it and kill it at the lock's budget (seconds). The measured time becomes the budget.
               The command comes from the signed lock, never from the submitter.
    source:    file whose hash identifies the change (for example train.py), so repeats can be spotted.
    """
    root = Path(root).resolve()
    lock = verify(root, context=f"evaluate {Path(candidate).name}")
    data = {"path": str(candidate), "note": note, "source_hash": sha256_file(source) if source else None}
    if train:
        train_cmd = lock.get("train_cmd")
        if not train_cmd:
            raise ValueError("no training command was fixed at init (init --train-cmd ...); declare --budget instead")
        t0 = time.monotonic()
        try:  # shortcut: kills the direct child only; a training script that forks keeps its children
            subprocess.run(shlex.split(train_cmd), cwd=root, timeout=lock["budget"], check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as e:
            data.update(candidate=None, budget=time.monotonic() - t0, status="crash", error=f"training: {e}"[-500:])
            _append(root, lock["vault"], "evaluate", data)
            return data
        budget = time.monotonic() - t0
        lock = verify(root, context=f"after training {Path(candidate).name}")
    cid = _store(lock["vault"], candidate)
    seen = [e for e in verify_log(root) if e["type"] == "evaluate"
            and (e["data"]["candidate"] == cid or (source and e["data"]["source_hash"] == data["source_hash"]))]
    data.update(candidate=cid, budget=budget, tried_before=len(seen))
    try:
        dev = _scores(root, lock, cid, lock["dev_seeds"])
        data.update(status="ok", dev_scores=dev, dev_mean=float(np.mean(dev)))
    except (RuntimeError, subprocess.TimeoutExpired, ValueError) as e:
        data.update(status="crash", error=str(e)[-500:])
    _append(root, lock["vault"], "evaluate", data)
    return data


def decide(root, candidate):
    """Compare a candidate with the incumbent on the held-out seeds and record accept or reject.

    The workspace log gets the decision and a reason without any held-out number. Held-out statistics (gain,
    bound or wealth, seeds used, error text) go to <vault>/heldout.jsonl. The returned dict contains both, for
    the human or a wrapper; the CLI prints only the public part.
    """
    root = Path(root).resolve()
    lock = verify(root, context=f"decide {Path(candidate).name}")
    vault, sign = lock["vault"], 1.0 if lock["direction"] == "max" else -1.0
    entries = verify_log(root)
    cid = sha256_file(candidate)
    sub = [e["data"] for e in entries if e["type"] == "evaluate" and e["data"]["candidate"] == cid]
    if not sub:
        raise ValueError("unknown candidate: run evaluate on it first")
    sub, inc = sub[-1], incumbent(entries)
    seeds = _secret(vault)["heldout_seeds"]
    if not hmac.compare_digest(_mac(_secret(vault)["key"], seeds), lock["heldout_commitment"]):
        raise TamperError("held-out seeds in the vault do not match the lock")
    out = {"candidate": cid, "incumbent": inc["candidate"], "budget": sub["budget"], "dev_mean": sub.get("dev_mean")}

    def finish(accept, reason, **private):  # `private` is everything computed from held-out scores
        out.update(decision="accept" if accept else "reject", reason=reason)
        entry = _append(root, vault, out["decision"], out)
        if private:
            with open(Path(vault) / DETAILS, "a") as f:
                f.write(json.dumps({"seq": entry["seq"], "hash": entry["hash"], **private}) + "\n")
        return {**out, **private}

    if sub["status"] != "ok":
        return finish(False, "evaluation crashed on the dev seeds: " + sub["error"])
    if lock["budget"] is not None and (sub["budget"] is None or sub["budget"] > lock["budget"]):
        return finish(False, f"budget mismatch: candidate used {sub['budget']}, the baseline was given {lock['budget']}")
    if cid == inc["candidate"]:
        return finish(False, "identical to the incumbent")
    dev_gain = sign * (sub["dev_mean"] - inc["dev_mean"])
    lo, hi = lock["score_range"] or (None, None)
    batch = 5 if lock["test"] == "sequential" else len(seeds)
    cand, res = [], None
    try:
        base = _scores(root, lock, inc["candidate"], seeds)
        for i in range(0, len(seeds), batch):
            cand += _scores(root, lock, cid, seeds[i:i + batch])
            if lo is not None and not all(lo <= s <= hi for s in cand + base[:len(cand)]):
                return finish(False, f"a held-out score left the declared score_range [{lo}, {hi}]",
                              heldout_n=len(cand))
            if lock["reject_constant_scores"] and len(cand) >= 5 and np.ptp(cand) == 0 and np.ptp(base[:len(cand)]) > 0:
                return finish(False, "variance collapse: identical score on every held-out seed while the "
                                     "incumbent varies; needs human review",
                              detail=f"identical score {cand[0]}", heldout_n=len(cand))
            d = sign * (np.array(cand) - np.array(base[:len(cand)]))
            if lock["test"] == "sequential":
                res = sequential_test(d / (hi - lo), lock["alpha"])
                if res["accept"]:
                    break
        if lock["test"] == "bootstrap":
            res = bootstrap_test(d, lock["alpha"])
    except (RuntimeError, subprocess.TimeoutExpired) as e:
        return finish(False, "evaluation failed on the held-out seeds", detail=str(e)[-500:])
    accept = res.pop("accept")
    stats = dict(res, heldout_n=len(cand), heldout_mean=float(np.mean(cand)),
                 incumbent_heldout_mean=float(np.mean(base[:len(cand)])), heldout_gain=float(d.mean()), dev_gain=dev_gain)
    if accept:
        return finish(True, f"better on the held-out seeds at alpha={lock['alpha']}", **stats)
    if dev_gain > 0 and d.mean() <= dev_gain / 2:
        stats["detail"] = f"dev gain {dev_gain:+.3f} did not carry over: held-out gain {d.mean():+.3f}"
    return finish(False, "no statistical support on the held-out seeds", **stats)
