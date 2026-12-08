"""How often does each acceptance test accept a candidate that is NOT better? (alpha = 0.05, numpy only)

    python examples/false_accept_simulation.py

Paired differences are drawn with true mean exactly 0. Bootstrap: one look at n seeds. Sequential: a look after
every seed up to 200, accepting the first time the wealth crosses 1/alpha. Last: how many of 100 such candidates
in a row get accepted.
"""
import numpy as np

from sealed_eval import bootstrap_test, sequential_test

ALPHA, N_SIM = 0.05, 4000
rng = np.random.default_rng(0)

unbounded = {
    "normal": lambda n: rng.normal(0, 1, n),
    "heavy tails (t, 3 dof)": lambda n: rng.standard_t(3, n),
    "rare big losses (1 - Exp)": lambda n: 1 - rng.exponential(1, n),
    "rare big wins (Exp - 1)": lambda n: rng.exponential(1, n) - 1,
    "skewed losses (lognormal)": lambda n: np.exp(0.5) - rng.lognormal(0, 1, n),
    "rare failure (see below)": lambda n: rng.choice([0.05, -0.95], n, p=[0.95, 0.05]),
}
print(f"bootstrap-t, one look, {N_SIM} simulations per cell, nominal {ALPHA}")
print(f"{'differences':<28}" + "".join(f"n={n:<7}" for n in (10, 20, 40)))
for name, draw in unbounded.items():
    rates = [np.mean([bootstrap_test(draw(n), ALPHA, n_boot=2000, seed=i)["accept"] for i in range(N_SIM)])
             for n in (10, 20, 40)]
    print(f"{name:<28}" + "".join(f"{r:<9.3f}" for r in rates))

bounded = {
    "uniform on [-1, 1]": lambda n: rng.uniform(-1, 1, n),
    "coin flip -1 / +1": lambda n: rng.choice([-1.0, 1.0], n),
    "rare big losses (-1 w.p. 0.2, else +0.25)": lambda n: rng.choice([-1.0, 0.25], n, p=[0.2, 0.8]),
    "small noise (normal, sd 0.05)": lambda n: rng.normal(0, 0.05, n).clip(-1, 1),
    "rare failure (-0.95 w.p. 0.05, else +0.05)": lambda n: rng.choice([0.05, -0.95], n, p=[0.95, 0.05]),
}
print(f"\nsequential betting test, a look after every seed up to 200, {N_SIM} simulations, guaranteed <= {ALPHA}")
for name, draw in bounded.items():
    print(f"{name:<44}{np.mean([sequential_test(draw(200), ALPHA)['accept'] for _ in range(N_SIM)]):.3f}")

print("\nseeds needed by the sequential test when the candidate IS better (scores in [0, 1], 500 simulations)")
print(f"{'true gain':<12}{'sd of gain':<12}{'median seeds':<14}{'90th percentile'}")
for gain, sd in [(0.3, 0.2), (0.15, 0.15), (0.1, 0.1), (0.05, 0.05)]:
    stops = [sequential_test(rng.normal(gain, sd, 400).clip(-1, 1), ALPHA)["stopped_at"] or 400 for _ in range(500)]
    print(f"{gain:<12}{sd:<12}{int(np.median(stops)):<14}{int(np.quantile(stops, 0.9))}")

nights = 200
print(f"\na night of 100 candidates that are NOT better, 40 held-out seeds each, {nights} simulated nights")
print(f"{'test (differences)':<36}{'false accepts per night':<26}{'nights with at least one'}")
for name, accepted in [
    ("bootstrap (normal)", lambda: bootstrap_test(rng.normal(0, 1, 40), ALPHA, n_boot=2000)["accept"]),
    ("sequential (uniform on [-1, 1])", lambda: sequential_test(rng.uniform(-1, 1, 40), ALPHA)["accept"]),
]:
    counts = [sum(accepted() for _ in range(100)) for _ in range(nights)]
    print(f"{name:<36}{np.mean(counts):<26.2f}{np.mean(np.array(counts) > 0):.2f}")
