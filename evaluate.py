"""Evaluate a NYUDv2 or PASCAL-Context checkpoint."""

from training.cli import main

if __name__ == "__main__":
    main(evaluate=True)
