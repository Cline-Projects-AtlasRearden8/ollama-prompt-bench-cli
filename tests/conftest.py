"""Make the repo-root ``opb`` package importable without installation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))