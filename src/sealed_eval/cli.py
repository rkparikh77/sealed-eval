"""sealed-eval init | verify | evaluate | decide | log. Exit codes: 0 ok/accept, 1 reject/crash, 2 tampering."""
import argparse
import json
import sys

from . import core


def _seeds(text):
    """'0-4' or '0,1,7' -> list of ints."""
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="sealed-eval", description=__doc__)
    p.add_argument("--root", default=".", help="workspace containing sealed.lock.json (default: current directory)")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("init", help="seal the evaluation (human, once)")
    a.add_argument("--evaluator", required=True, help="Python file defining evaluate(candidate_path, seed) -> float")
    a.add_argument("--baseline", required=True, help="baseline artefact: the first incumbent")
    a.add_argument("--vault", required=True, help="new directory OUTSIDE the workspace for the key and held-out seeds")
    a.add_argument("--dev-seeds", required=True, type=_seeds, help="seeds the agent may see, e.g. 0-4")
    a.add_argument("--heldout", required=True, help="number of random held-out seeds to draw, or an explicit list like 100-139")
    a.add_argument("--protect", nargs="*", default=[], help="more files to hash-lock (environment definitions, data)")
    a.add_argument("--direction", choices=["max", "min"], default="max")
    a.add_argument("--budget", type=float, help="training budget the baseline was given (steps or seconds)")
    a.add_argument("--train-cmd", help="the one training command `evaluate --train` may run and time; fixed here, "
                                        "signed into the lock")
    a.add_argument("--alpha", type=float, default=0.05, help="false-accept rate per decision")
    a.add_argument("--test", choices=["sequential", "bootstrap"], default="sequential",
                   help="sequential (default): false-accept rate guaranteed for scores inside --score-range. "
                        "bootstrap: for unbounded metrics, no guarantee")
    a.add_argument("--score-range", nargs=2, type=float, metavar=("LO", "HI"),
                   help="lowest and highest possible score; required for the sequential test")
    a.add_argument("--eval-timeout", type=float, default=600, help="wall-clock seconds per evaluator call")

    a = sub.add_parser("verify", help="check lock, log and protected files")
    a.add_argument("--vault", help="the vault path you chose at init (use this when auditing)")

    a = sub.add_parser("evaluate", help="register a candidate and score it on the dev seeds")
    a.add_argument("candidate")
    a.add_argument("--budget", type=float, help="training budget this candidate used (declared)")
    a.add_argument("--train", action="store_true",
                   help="run and time the training command fixed at init, killed at the lock's budget in seconds")
    a.add_argument("--source", help="file that identifies the change, e.g. train.py")
    a.add_argument("--note", default="")

    a = sub.add_parser("decide", help="accept or reject a candidate on the held-out seeds")
    a.add_argument("candidate")

    a = sub.add_parser("log", help="print the ledger (verified first)")
    a.add_argument("--vault", help="the vault path you chose at init: also prints the held-out statistics kept there")
    a.add_argument("--candidate", help="only entries for this artefact file: was it tried before?")
    a.add_argument("--source", help="only entries whose source file had this content")
    a.add_argument("--json", action="store_true")

    args = p.parse_args(argv)
    try:
        if args.cmd == "init":
            heldout = int(args.heldout) if args.heldout.isdigit() else _seeds(args.heldout)
            core.init(args.root, args.evaluator, args.baseline, args.dev_seeds, heldout, args.vault, args.protect,
                      args.direction, args.budget, args.alpha, args.test, args.score_range, args.eval_timeout,
                      train_cmd=args.train_cmd)
            print(f"sealed: {core.LOCK} written, secrets in {args.vault}")
        elif args.cmd == "verify":
            lock = core.verify(args.root, vault=args.vault)
            print(f"ok: {len(lock['protected'])} protected file(s) and the log are intact")
        elif args.cmd == "evaluate":
            r = core.evaluate(args.root, args.candidate, args.budget, args.source, args.note, args.train)
            if r["status"] != "ok":
                print(f"crash: {r['error']}")
                return 1
            print(f"candidate {r['candidate'][:12]}  dev mean {r['dev_mean']:.4f}  dev scores {[round(s, 4) for s in r['dev_scores']]}")
            if r["tried_before"]:
                print(f"note: this artefact or source was already submitted {r['tried_before']} time(s); see `sealed-eval log`")
        elif args.cmd == "decide":
            r = core.decide(args.root, args.candidate)
            print(f"{r['decision'].upper()}: {r['reason']}")
            return 0 if r["decision"] == "accept" else 1
        elif args.cmd == "log":
            entries = core.verify_log(args.root, args.vault)
            want = {core.sha256_file(f) for f in (args.candidate, args.source) if f}
            private = core.heldout_details(args.vault) if args.vault else {}
            for e in entries:
                if e["seq"] in private:  # auditor view: join the vault's held-out statistics
                    e = dict(e, heldout=private[e["seq"]])
                d = e["data"]
                if want and not want & {d.get("candidate"), d.get("source_hash")}:
                    continue
                print(json.dumps(e) if args.json else _line(e))
    except core.TamperError as e:
        print(f"TAMPERING DETECTED: {e}", file=sys.stderr)
        return 2
    except (ValueError, FileExistsError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def _line(e):
    d = e["data"]
    head = f"{e['seq']:>4} {e['time']} {e['type']:<8}"
    if e["type"] == "verify":
        return f"{head} {'ok' if d['ok'] else 'FAILED ' + ','.join(d['changed'])}  ({d['context']})"
    if e["type"] == "evaluate":
        res = f"dev {d['dev_mean']:.4f}" if d["status"] == "ok" else "crash: " + d["error"]
        return f"{head} {str(d['candidate'])[:12]} budget={d['budget']} {res} {d['note']}"
    if e["type"] in ("accept", "reject"):
        h = e.get("heldout", {})
        gain = f" heldout_gain={h['heldout_gain']:+.4f}" if "heldout_gain" in h else ""
        gain += f" n={h['heldout_n']}" if "heldout_n" in h else ""
        return f"{head} {d['candidate'][:12]}{gain}  {d['reason']}" + (f" ({h['detail']})" if "detail" in h else "")
    return f"{head} baseline {d['baseline'][:12]}"


if __name__ == "__main__":
    sys.exit(main())
