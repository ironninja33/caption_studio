import os
import sys
from pathlib import Path

# Make the project root importable as `src.*`.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Run Qt offscreen so tests work without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
