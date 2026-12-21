"""In-process black-box adaptive evasion engine and transferability benchmark."""

from wafbench.redteam.evader import AdaptiveEvader
from wafbench.redteam.transfer import run_transfer_benchmark

__all__ = ["AdaptiveEvader", "run_transfer_benchmark"]
