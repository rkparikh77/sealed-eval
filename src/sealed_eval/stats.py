"""Acceptance statistics on paired per-seed differences (candidate minus incumbent, sign-adjusted so positive = better)."""
import numpy as np


def bootstrap_test(diffs, alpha=0.05, n_boot=10000, seed=0):
    """One-sided bootstrap-t lower confidence bound on the mean paired difference.

    Accept when the (1 - alpha) lower bound is above zero. The studentised bootstrap is used because the
    plain percentile bootstrap is too narrow at the 10 to 40 seeds a research loop can afford.

    Not the default: its false-accept rate is only approximately alpha. Measured at alpha 0.05 (see
    examples/false_accept_simulation.py): about 0.05 for normal differences, 0.07 for heavy tails, 0.09 to 0.12
    for skewed (lognormal) losses, and 0.12 to 0.58 when a candidate is slightly better on most seeds and fails
    badly on a few (n = 40 down to n = 10). Use it for metrics with no known range; otherwise use sequential_test.
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = float(d.mean()) if n else 0.0
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    if n < 3:
        return {"test": "bootstrap", "n": n, "mean_diff": mean, "lower": float("-inf"), "accept": False}
    if sd == 0.0:  # the same difference on every seed (a seed-insensitive evaluator): the bound is the difference
        return {"test": "bootstrap", "n": n, "mean_diff": mean, "lower": mean, "accept": mean > 0}
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, n, size=(n_boot, n))]
    bm, bs = b.mean(axis=1), b.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (bm - mean) / (bs / np.sqrt(n))
    t[bs == 0] = np.inf  # degenerate resample: count it against the candidate
    lower = mean - float(np.quantile(t, 1 - alpha, method="higher")) * sd / np.sqrt(n)
    return {"test": "bootstrap", "n": n, "mean_diff": mean, "lower": lower, "accept": bool(lower > 0)}


def betting_wealth(xs, cap=0.9):
    """Wealth path of a test martingale for H0: E[x] <= 0, with every x in [-1, 1].

    W_t = prod(1 + lam_i * x_i), where the bet lam_i in [0, cap] depends only on x_1..x_{i-1}. Under H0 this is
    a non-negative supermartingale, so by Ville's inequality P(W_t >= 1/alpha at any t) <= alpha: the loop may
    look after every seed and stop the first time the wealth crosses 1/alpha. This is the one-sided capital
    process of Waudby-Smith and Ramdas (2024), "Estimating means of bounded random variables by betting", with
    their aGRAPA bet (approximate growth-rate-adaptive: past mean / (past variance + past mean^2)), truncated
    to [0, cap] and started from one prior observation (mean 0, square 1). Validity needs only that each x is
    in [-1, 1] with conditional mean <= 0 under H0, and that the bet uses past data only; it does not depend
    on the choice of bet.
    """
    xs = np.asarray(xs, dtype=float)
    if np.any(np.abs(xs) > 1 + 1e-12):
        raise ValueError("betting test needs differences scaled into [-1, 1]; a score left the declared score_range")
    wealth, path = 1.0, []
    s, s2 = 0.0, 1.0
    for t, x in enumerate(xs, start=1):
        m = s / t
        lam = min(cap, max(0.0, m / (s2 / t)))  # s2/t = variance + mean^2 of the past
        wealth *= 1 + lam * x
        path.append(wealth)
        s += x
        s2 += x * x
    return np.array(path)


def sequential_test(xs, alpha=0.05):
    """Anytime-valid decision on the differences seen so far. `stopped_at` is the first seed count that crossed."""
    path = betting_wealth(xs)
    crossed = np.nonzero(path >= 1 / alpha)[0]
    xs = np.asarray(xs, dtype=float)
    return {"test": "sequential", "n": len(xs), "mean_diff_scaled": float(xs.mean()) if len(xs) else 0.0,
            "wealth": float(path.max()) if len(path) else 1.0, "threshold": 1 / alpha,
            "stopped_at": int(crossed[0]) + 1 if len(crossed) else None, "accept": bool(len(crossed))}
