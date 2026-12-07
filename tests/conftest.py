import sys
from pathlib import Path

# run from anywhere: make `src` importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
