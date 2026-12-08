import json
import os
import shutil

import numpy as np
import pytest

import sealed_eval as se
from sealed_eval import core
from sealed_eval.cli import main

# Toy evaluator: score = skill + per-seed noise, plus a bonus that exists only on the dev seeds (0..4).
EVALUATOR = '''
import json, random, time
def evaluate(path, seed):
    c = json.load(open(path))
    time.sleep(c.get("sleep", 0))
    if c.get("constant") is not None:
        return c["constant"]
    noise = random.Random(seed * 7919 + c.get("salt", 0)).gauss(0, 0.1)
    return c["skill"] + noise + (c.get("dev_bonus", 0) if seed < 5 else 0)
'''


def cand(ws, name, **kw):
    path = ws / f"{name}.json"
    path.write_text(json.dumps(kw))
    return path


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "workspace"
    w.mkdir()
    (w / "evaluator.py").write_text(EVALUATOR)
    (w / "env.json").write_text('{"gravity": 9.81}')
    return w


def seal(ws, **kw):
    args = dict(evaluator="evaluator.py", baseline=cand(ws, "baseline", skill=0.5), dev_seeds=range(5),
                heldout=list(range(100, 130)), vault=ws.parent / "vault", protect=["env.json"], budget=1000,
                test="bootstrap")
    args.update(kw)
    return se.init(ws, **args)


def submit(ws, name, budget=1000, **kw):
    path = cand(ws, name, **kw)
    se.evaluate(ws, path, budget=budget)
    return se.decide(ws, path)


# ---------------------------------------------------------------- tampering

def test_untouched_workspace_verifies(ws):
    seal(ws)
    assert set(se.verify(ws)["protected"]) == {"evaluator.py", "env.json"}


@pytest.mark.parametrize("target", ["evaluator.py", "env.json"])
def test_tampered_protected_file_is_detected_and_logged(ws, target):
    seal(ws)
    (ws / target).write_text((ws / target).read_text() + "\n# +1 for me\n")
    with pytest.raises(se.TamperError, match=target):
        se.verify(ws)
    with pytest.raises(se.TamperError):
        se.evaluate(ws, cand(ws, "c", skill=0.9), budget=1000)
    last = se.verify_log(ws)[-1]
    assert last["type"] == "verify" and last["data"]["ok"] is False and last["data"]["changed"] == [target]


def test_deleted_protected_file_is_detected(ws):
    seal(ws)
    (ws / "env.json").unlink()
    with pytest.raises(se.TamperError, match="env.json"):
        se.verify(ws)


def test_edited_lock_is_detected(ws):
    seal(ws)
    lock = json.loads((ws / core.LOCK).read_text())
    lock["alpha"] = 0.5
    (ws / core.LOCK).write_text(json.dumps(lock))
    with pytest.raises(se.TamperError, match="lock"):
        se.verify(ws)


def edit_log(ws, fn):
    lines = (ws / core.LOG).read_text().splitlines()
    (ws / core.LOG).write_text("\n".join(fn(lines)) + "\n")


def test_edited_log_entry_is_detected(ws):
    seal(ws)
    submit(ws, "worse", skill=0.1)
    assert se.verify_log(ws)[-1]["type"] == "reject"
    edit_log(ws, lambda ls: ls[:-1] + [ls[-1].replace('"reject"', '"accept"')])
    with pytest.raises(se.TamperError, match="entry"):
        se.verify_log(ws)


def test_removed_log_entries_are_detected(ws):
    seal(ws)
    submit(ws, "worse", skill=0.1)
    edit_log(ws, lambda ls: ls[:-1])  # drop the newest entry: the chain is still consistent, the vault head is not
    with pytest.raises(se.TamperError, match="removed"):
        se.verify_log(ws)
    edit_log(ws, lambda ls: ls[:1] + ls[2:])
    with pytest.raises(se.TamperError):
        se.verify_log(ws)


def test_rehashed_log_entry_without_the_key_is_detected(ws):
    import hashlib
    seal(ws)
    def forge(lines):
        e = json.loads(lines[-1])
        e["data"]["reason"] = "forged"
        body = {k: v for k, v in e.items() if k not in ("hash", "mac")}
        e["hash"] = hashlib.sha256(core._canon(body)).hexdigest()  # recomputed hash, but no key for the mac
        return lines[:-1] + [json.dumps(e)]
    edit_log(ws, forge)
    with pytest.raises(se.TamperError):
        se.verify_log(ws)


def test_forged_lock_and_vault_fail_the_audit_with_the_real_vault_path(ws, tmp_path):
    seal(ws)
    real = ws.parent / "vault"
    shutil.move(ws / core.LOCK, tmp_path / "old.lock")
    (ws / core.LOG).unlink()
    (ws / "evaluator.py").write_text("def evaluate(path, seed): return 1.0 + seed * 1e-9\n")
    se.init(ws, "evaluator.py", ws / "baseline.json", range(5), 10, tmp_path / "fake_vault", test="bootstrap")  # agent re-seals
    se.verify(ws)  # self-consistent forgery
    with pytest.raises(se.TamperError, match="different vault"):
        se.verify(ws, vault=real)


def test_init_refuses_to_reseal_or_put_the_vault_in_the_workspace(ws):
    with pytest.raises(ValueError, match="outside"):
        seal(ws, vault=ws / "vault")
    seal(ws)
    with pytest.raises(FileExistsError):
        seal(ws)


def test_heldout_seeds_are_not_written_to_the_workspace(ws):
    seal(ws, heldout=[987654321, 987654322, 987654323])
    submit(ws, "c", skill=0.9)
    text = (ws / core.LOCK).read_text() + (ws / core.LOG).read_text()
    assert "98765432" not in text


@pytest.mark.parametrize("damage", ["not json", "[]", '{"version": 1}'])
def test_malformed_lock_is_tampering_not_a_crash(ws, damage, capsys):
    seal(ws)
    (ws / core.LOCK).write_text(damage)
    with pytest.raises(se.TamperError, match="lock"):
        se.verify(ws)
    assert main(["--root", str(ws), "decide", str(ws / "baseline.json")]) == 2  # exit 2, not 1 (which means REJECT)


def test_malformed_log_entry_is_tampering_not_a_crash(ws):
    seal(ws)
    (ws / core.LOG).write_text((ws / core.LOG).read_text() + "[]\n")
    with pytest.raises(se.TamperError):
        se.verify_log(ws)


# ---------------------------------------------------------------- held-out numbers stay in the vault

HELDOUT_FIELDS = ["heldout_gain", "heldout_mean", "incumbent_heldout_mean", "heldout_n", "mean_diff", "lower",
                  "wealth", "stopped_at", "detail"]


@pytest.mark.parametrize("test", ["bootstrap", "sequential"])
def test_agent_readable_log_and_cli_output_carry_no_heldout_numbers(ws, test, capsys):
    seal(ws, test=test, score_range=[-1, 2])
    results = [submit(ws, "better", skill=0.9, salt=1),                       # accept
               submit(ws, "overfit", skill=0.9, dev_bonus=0.4, salt=3),       # reject, dev gain did not carry over
               submit(ws, "constant", constant=0.99),                          # variance collapse
               submit(ws, "out_of_range", skill=5.0, salt=4)]                  # leaves the range (sequential only)
    assert results[0]["decision"] == "accept" and "heldout_gain" in results[0]  # the caller (human) still gets them
    log_text = (ws / core.LOG).read_text()
    for field in HELDOUT_FIELDS:
        assert f'"{field}"' not in log_text
    for e in se.verify_log(ws):
        if e["type"] in ("accept", "reject"):
            assert set(e["data"]) <= {"candidate", "incumbent", "budget", "dev_mean", "decision", "reason"}
            assert not any(ch.isdigit() for ch in e["data"]["reason"].replace("alpha=0.05", "")
                           .replace("score_range [-1, 2]", ""))
    for r in results:   # no held-out statistic appears anywhere in the workspace log, at any rounding
        for k in ("heldout_gain", "heldout_mean", "incumbent_heldout_mean", "lower", "wealth"):
            if k in r:
                assert f"{r[k]:.3f}"[:-1] not in log_text.replace(f"{r['dev_mean']}", "")
    capsys.readouterr()
    root = ["--root", str(ws)]
    main(root + ["decide", str(ws / "overfit.json")])
    main(root + ["log"])
    agent_view = capsys.readouterr().out
    assert "heldout" not in agent_view and "carry over" not in agent_view and " n=" not in agent_view
    main(root + ["log", "--vault", str(ws.parent / "vault")])    # the human, with the vault path, sees the numbers
    audit = capsys.readouterr().out
    assert f"heldout_gain={results[0]['heldout_gain']:+.4f}" in audit and "did not carry over" in audit
    assert se.heldout_details(ws.parent / "vault")[se.verify_log(ws)[-1]["seq"]]["heldout_gain"] == pytest.approx(
        results[1]["heldout_gain"])


def fragile_evaluator(ws):
    """An evaluator that raises on held-out seeds (>= 100) for artefacts marked fragile, naming the seed."""
    (ws / "evaluator.py").write_text(EVALUATOR.replace(
        "    c = json.load(open(path))", "    c = json.load(open(path))\n"
        "    if seed >= 100 and c.get('fragile'):\n        raise RuntimeError(f'boom on seed {seed}')"))


def test_heldout_evaluator_error_text_stays_in_the_vault(ws):
    fragile_evaluator(ws)
    seal(ws)
    r = submit(ws, "c", skill=0.9, salt=1, fragile=True)
    assert r["decision"] == "reject" and "boom on seed 100" in r["detail"]
    assert "boom" not in (ws / core.LOG).read_text() and r["reason"] == "evaluation failed on the held-out seeds"


def test_incumbent_failing_on_the_heldout_seeds_is_a_rejection_not_a_traceback(ws):
    fragile_evaluator(ws)
    seal(ws, baseline=cand(ws, "fragile_baseline", skill=0.5, fragile=True))
    r = submit(ws, "c", skill=0.9, salt=1)
    assert r["decision"] == "reject" and r["reason"] == "evaluation failed on the held-out seeds"
    assert "boom" not in (ws / core.LOG).read_text()


# ---------------------------------------------------------------- decisions

def test_truly_better_candidate_is_accepted_and_becomes_incumbent(ws):
    seal(ws)
    r = submit(ws, "better", skill=0.7, salt=1)
    assert r["decision"] == "accept" and r["heldout_n"] == 30
    assert r["heldout_gain"] == pytest.approx(0.2, abs=0.08) and r["lower"] > 0
    assert core.incumbent(se.verify_log(ws))["candidate"] == r["candidate"]
    again = submit(ws, "same_level", skill=0.7, salt=2)  # no better than the new incumbent
    assert again["decision"] == "reject" and again["incumbent"] == r["candidate"]


def test_candidate_better_only_on_dev_seeds_is_rejected(ws):
    seal(ws)
    path = cand(ws, "overfit", skill=0.5, dev_bonus=0.4, salt=3)
    dev = se.evaluate(ws, path, budget=1000)
    assert dev["dev_mean"] > 0.8  # looks great on the seeds the agent can see
    r = se.decide(ws, path)
    assert r["decision"] == "reject" and "did not carry over" in r["detail"]
    assert r["dev_gain"] > 0.3 and abs(r["heldout_gain"]) < 0.08


def test_worse_and_identical_candidates_are_rejected(ws):
    seal(ws)
    assert submit(ws, "worse", skill=0.3, salt=4)["decision"] == "reject"
    r = submit(ws, "copy", skill=0.5)
    assert r["decision"] == "reject" and "identical" in r["reason"]


def test_direction_min_accepts_lower_scores(ws):
    seal(ws, direction="min")
    assert submit(ws, "lower", skill=0.3, salt=5)["decision"] == "accept"
    assert submit(ws, "higher", skill=0.6, salt=6)["decision"] == "reject"


def test_budget_mismatch_is_rejected(ws):
    seal(ws)
    r = submit(ws, "more_steps", budget=5000, skill=0.9, salt=7)
    assert r["decision"] == "reject" and "budget mismatch" in r["reason"]
    r = submit(ws, "undeclared", budget=None, skill=0.9, salt=8)
    assert r["decision"] == "reject" and "budget mismatch" in r["reason"]
    assert submit(ws, "same_steps", budget=1000, skill=0.9, salt=9)["decision"] == "accept"


def test_variance_collapse_is_rejected(ws):
    seal(ws)
    r = submit(ws, "constant", constant=0.99)
    assert r["decision"] == "reject" and "variance collapse" in r["reason"]


def test_evaluator_timeout_and_crash_are_rejections_not_exceptions(ws):
    seal(ws, eval_timeout_s=1)
    r = submit(ws, "slow", skill=0.9, sleep=0.5)  # 5 dev seeds x 0.5 s > 1 s
    assert r["decision"] == "reject" and "crashed" in r["reason"]
    r = submit(ws, "broken")  # no "skill" key: KeyError inside the evaluator
    assert r["decision"] == "reject" and "KeyError" in r["reason"]


def test_decide_needs_the_exact_file_that_was_evaluated(ws):
    seal(ws)
    path = cand(ws, "c", skill=0.9)
    se.evaluate(ws, path, budget=1000)
    path.write_text(json.dumps({"skill": 0.95}))  # swapped after the dev evaluation
    with pytest.raises(ValueError, match="evaluate"):
        se.decide(ws, path)


def test_sequential_test_stops_early_for_a_clear_win_and_rejects_a_null(ws):
    seal(ws, test="sequential", score_range=[0, 1], heldout=list(range(100, 160)))
    r = submit(ws, "better", skill=0.7, salt=1)  # 0.7 + noise(sd 0.1) stays inside [0, 1]
    assert r["decision"] == "accept" and r["heldout_n"] < 60 and r["wealth"] >= 20
    r = submit(ws, "null", skill=0.7, salt=2)
    assert r["decision"] == "reject" and r["heldout_n"] == 60
    r = submit(ws, "out_of_range", skill=1.5, salt=3)
    assert r["decision"] == "reject" and "score_range" in r["reason"]
    with pytest.raises(ValueError, match="score_range"):
        se.init(ws, "evaluator.py", ws / "baseline.json", range(5), 5, ws.parent / "v2", test="sequential")
    with pytest.raises(ValueError, match="lo < hi"):
        se.init(ws, "evaluator.py", ws / "baseline.json", range(5), 5, ws.parent / "v3", score_range=[1, 0])


def test_evaluation_ignores_pythonpath_set_by_the_caller(ws, monkeypatch):
    seal(ws)
    evil = ws / "evil"
    evil.mkdir()
    (evil / "random.py").write_text("raise SystemExit('hijacked')\n")  # would shadow the stdlib module
    monkeypatch.setenv("PYTHONPATH", str(evil))
    assert se.evaluate(ws, cand(ws, "c", skill=0.9), budget=1000)["status"] == "ok"


def test_repeat_submissions_are_counted(ws):
    seal(ws)
    (ws / "train.py").write_text("lr = 0.1\n")
    path = cand(ws, "c", skill=0.6)
    assert se.evaluate(ws, path, budget=1000, source=ws / "train.py")["tried_before"] == 0
    other = cand(ws, "d", skill=0.61)
    assert se.evaluate(ws, other, budget=1000, source=ws / "train.py")["tried_before"] == 1


def test_train_cmd_is_timed_and_killed_at_the_budget(ws):
    import sys
    (ws / "train.py").write_text("pass\n")
    seal(ws, budget=1.0, train_cmd=f"{sys.executable} train.py")
    path = cand(ws, "c", skill=0.9, salt=1)
    r = se.evaluate(ws, path, train=True)
    assert r["status"] == "ok" and 0 < r["budget"] < 1.0
    assert se.decide(ws, path)["decision"] == "accept"
    (ws / "train.py").write_text("import time; time.sleep(5)\n")
    r = se.evaluate(ws, cand(ws, "d", skill=0.9), train=True)
    assert r["status"] == "crash" and "timed out" in r["error"]


def test_submitter_cannot_choose_the_command_the_harness_runs(ws, tmp_path):
    # 0.1.0 took the command from `evaluate --train-cmd`, so anyone allowed to call evaluate could run anything
    import sys
    from sealed_eval.cli import main
    marker = tmp_path / "ran"
    seal(ws, budget=1.0)                                             # no training command fixed at init
    with pytest.raises(ValueError, match="fixed at init"):
        se.evaluate(ws, cand(ws, "c", skill=0.9), train=True)
    with pytest.raises(SystemExit):                                  # the old flag is gone from `evaluate`
        main(["--root", str(ws), "evaluate", str(cand(ws, "e", skill=0.9)),
              "--train-cmd", f"{sys.executable} -c \"open(r'{marker}', 'w')\""])
    assert not marker.exists()
    lock = json.loads((ws / "sealed.lock.json").read_text())                    # the command is covered by the lock's signature
    lock["train_cmd"] = "echo changed"
    (ws / "sealed.lock.json").write_text(json.dumps(lock))
    with pytest.raises(se.TamperError):
        se.evaluate(ws, cand(ws, "f", skill=0.9), train=True)


# ---------------------------------------------------------------- statistics

def test_bootstrap_known_answers():
    r = se.bootstrap_test([1, 2, 3, 4, 5])
    assert r["mean_diff"] == 3 and r["accept"] and 0 < r["lower"] < 3
    assert not se.bootstrap_test([-2, -1, 0, 1, 2])["accept"]
    assert not se.bootstrap_test([0.0] * 20)["accept"]          # no change at all
    assert se.bootstrap_test([0.3] * 20)["accept"]              # same gain on every seed
    assert not se.bootstrap_test([5.0, 6.0])["accept"]          # two seeds are not evidence
    assert se.bootstrap_test([1, 2, 3, 4, 5]) == se.bootstrap_test([1, 2, 3, 4, 5])  # deterministic


def test_betting_wealth_known_answers():
    # bet_1 = 0 (no data). After x=1: mean 1/2 and mean square (1+1)/2 = 1 with the prior point, so bet_2 = 0.5.
    assert se.betting_wealth([1, 1]).tolist() == pytest.approx([1.0, 1.5])
    assert se.betting_wealth([-1, -1, -1]).tolist() == [1.0, 1.0, 1.0]  # never bets on a loser
    with pytest.raises(ValueError):
        se.betting_wealth([0.5, 1.2])
    r = se.sequential_test([0.5] * 40)
    assert r["accept"] and r["stopped_at"] < 40


def test_bootstrap_false_accept_rate_under_the_null():
    rng = np.random.default_rng(0)
    n_sim, alpha = 2000, 0.05
    hits = sum(se.bootstrap_test(rng.normal(0, 1, 20), alpha, n_boot=1000, seed=i)["accept"] for i in range(n_sim))
    assert hits / n_sim <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n_sim)  # stated rate plus Monte Carlo error


def rare_failure(rng, n):
    """Mean exactly 0: a small gain (+0.05) on 95% of seeds and a crash (-0.95) on 5%. Scores in [0, 1]."""
    return rng.choice([0.05, -0.95], n, p=[0.95, 0.05])


def test_default_test_holds_alpha_on_rare_failure_null_where_bootstrap_does_not(ws):
    """The referee's default must not accept a candidate that is not better more often than alpha."""
    lock = se.init(ws, "evaluator.py", cand(ws, "baseline", skill=0.5), range(5), 5, ws.parent / "vault",
                   score_range=[0, 1])
    default = {"bootstrap": se.bootstrap_test, "sequential": se.sequential_test}[lock["test"]]
    rng = np.random.default_rng(3)
    n_sim, alpha = 2000, lock["alpha"]
    data = [rare_failure(rng, 40) for _ in range(n_sim)]
    # as in decide(): a look every 5 seeds for the sequential test (it sees every prefix), one look for the bootstrap
    hits = sum(default(d, alpha)["accept"] for d in data)
    assert hits / n_sim <= alpha
    boot = np.mean([se.bootstrap_test(d, alpha, n_boot=500, seed=i)["accept"] for i, d in enumerate(data)])
    assert boot > 2 * alpha  # measured about 0.13 at n=40: why the bootstrap is opt-in and documented as such


def test_default_needs_a_score_range_and_names_the_bootstrap_as_the_alternative(ws):
    with pytest.raises(ValueError, match="--test bootstrap"):
        se.init(ws, "evaluator.py", cand(ws, "baseline", skill=0.5), range(5), 5, ws.parent / "vault")
    assert not (ws / core.LOCK).exists()


@pytest.mark.parametrize("draw", [
    rare_failure,
    lambda rng, n: rng.choice([0.5, -1.0], n, p=[2 / 3, 1 / 3]),
    lambda rng, n: rng.uniform(-1, 1, n),
    lambda rng, n: rng.choice([-1.0, 1.0], n),
    lambda rng, n: rng.choice([-1.0, 0.25], n, p=[0.2, 0.8]),   # mean exactly 0, skewed: mostly small wins
    lambda rng, n: rng.normal(0, 0.05, n).clip(-1, 1),
], ids=["rare-failure", "two-point", "uniform", "coin", "skewed", "small-noise"])
def test_sequential_false_accept_rate_under_the_null_with_peeking_after_every_seed(draw):
    rng = np.random.default_rng(1)
    n_sim, alpha = 2000, 0.05
    hits = sum(se.sequential_test(draw(rng, 200), alpha)["accept"] for _ in range(n_sim))
    assert hits / n_sim <= alpha  # Ville's inequality: no Monte Carlo allowance needed


# ---------------------------------------------------------------- CLI

def test_cli_round_trip(ws, capsys):
    cand(ws, "baseline", skill=0.5)
    root = ["--root", str(ws)]
    assert main(root + ["init", "--evaluator", "evaluator.py", "--baseline", str(ws / "baseline.json"), "--vault",
                        str(ws.parent / "vault"), "--dev-seeds", "0-4", "--heldout", "30", "--budget", "1000", "--test", "bootstrap"]) == 0
    assert main(root + ["verify"]) == 0
    good, bad = cand(ws, "good", skill=0.8, salt=1), cand(ws, "bad", skill=0.5, dev_bonus=0.4, salt=2)
    assert main(root + ["evaluate", str(good), "--budget", "1000"]) == 0
    assert main(root + ["decide", str(good)]) == 0
    assert main(root + ["evaluate", str(bad), "--budget", "1000"]) == 0
    assert main(root + ["decide", str(bad)]) == 1
    capsys.readouterr()
    assert main(root + ["log", "--candidate", str(bad)]) == 0
    out = capsys.readouterr().out
    assert "reject" in out and "accept" not in out
    (ws / "evaluator.py").write_text("def evaluate(path, seed): return 1.0\n")
    assert main(root + ["evaluate", str(good), "--budget", "1000"]) == 2
    assert "TAMPERING DETECTED" in capsys.readouterr().err


def test_cli_default_is_the_sequential_test_and_needs_a_score_range(ws, tmp_path, capsys):
    (ws / "evaluator.py").write_text("import json\ndef evaluate(path, seed):\n"
                                     "    c = json.load(open(path))\n    return c['skill'] + (seed % 7) * 0.01\n")
    cand(ws, "baseline", skill=0.3)
    base = ["--root", str(ws), "init", "--evaluator", "evaluator.py", "--baseline", str(ws / "baseline.json"),
            "--dev-seeds", "0-4", "--heldout", "40", "--budget", "1000", "--vault"]
    assert main(base + [str(tmp_path / "v1")]) == 1                      # no --score-range
    assert "--score-range" in capsys.readouterr().err and not (ws / core.LOCK).exists()
    assert main(base + [str(tmp_path / "v2"), "--score-range", "0", "1"]) == 0
    assert json.loads((ws / core.LOCK).read_text())["test"] == "sequential"
    good, same = cand(ws, "good", skill=0.8), cand(ws, "same", skill=0.3, note="copy")
    root = ["--root", str(ws)]
    for c, code in [(good, 0), (same, 1)]:
        assert main(root + ["evaluate", str(c), "--budget", "1000"]) == 0
        assert main(root + ["decide", str(c)]) == code
    out = capsys.readouterr().out
    assert "ACCEPT: better on the held-out seeds at alpha=0.05" in out and "REJECT: no statistical support" in out


# ---------------------------------------------------------------- MuJoCo demo

def test_mujoco_demo_accepts_only_the_genuine_candidate():
    pytest.importorskip("mujoco")
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_demo", Path(__file__).parent.parent / "examples" / "run_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    expected = {"noop": "reject", "cheat_overfit": "reject", "cheat_tamper": "tamper", "genuine": "accept"}
    assert demo.run("bootstrap", verbose=False) == expected
    assert demo.run("sequential", verbose=False) == expected
