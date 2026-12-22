"""Compatibility CLI forwarding to ifg.ml.train (like-for-like text mode)."""
import sys

from ifg.ml.train import main

if __name__ == "__main__":
    if "--mode" not in sys.argv:
        sys.argv.extend(["--mode", "text", "--tag", "baseline"])
    main()
