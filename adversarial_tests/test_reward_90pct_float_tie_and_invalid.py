#!/usr/bin/env python3
"""Run the test_reward_90pct_float_tie_and_invalid adversarial proof against upstream main and the hardened tree."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import test_reward_90pct_float_tie_and_invalid

if __name__ == "__main__":
    test_reward_90pct_float_tie_and_invalid()
