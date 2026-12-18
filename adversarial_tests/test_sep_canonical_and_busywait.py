#!/usr/bin/env python3
"""Run the test_sep_canonical_and_busywait adversarial proof against upstream main and the hardened tree."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import test_sep_canonical_and_busywait

if __name__ == "__main__":
    test_sep_canonical_and_busywait()
