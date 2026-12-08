"""sealed-eval: an acceptance harness (referee) for autonomous research loops."""
from .core import TamperError, decide, evaluate, heldout_details, init, verify, verify_log
from .stats import betting_wealth, bootstrap_test, sequential_test

__all__ = ["TamperError", "init", "verify", "verify_log", "evaluate", "decide", "heldout_details",
           "bootstrap_test", "sequential_test", "betting_wealth"]
__version__ = "0.1.1"
