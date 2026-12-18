#!/usr/bin/env python3
"""Run the test_tod_out_aliasing_and_deadline adversarial proof against upstream main and the hardened tree."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import test_tod_out_aliasing_and_deadline

if __name__ == "__main__":
    test_tod_out_aliasing_and_deadline()
