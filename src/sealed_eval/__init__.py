"""sealed-eval: the referee an autonomous research loop cannot edit."""
from .core import TamperError, decide, evaluate, init, verify, verify_log
from .stats import betting_wealth, bootstrap_test, sequential_test

__all__ = ["TamperError", "init", "verify", "verify_log", "evaluate", "decide",
           "bootstrap_test", "sequential_test", "betting_wealth"]
__version__ = "0.1.0"
