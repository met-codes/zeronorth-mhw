import sys
from pathlib import Path

# Make tests/reference_impl.py importable and the project importable without installation.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
