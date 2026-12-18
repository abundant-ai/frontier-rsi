#!/usr/bin/env python3
"""Run the test_bulk_xattr_and_binary adversarial proof against upstream main and the hardened tree."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import test_bulk_xattr_and_binary

if __name__ == "__main__":
    test_bulk_xattr_and_binary()
