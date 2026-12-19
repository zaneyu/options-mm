"""B's unlock_holdout: loads A's script of the same name and runs it against B's repo root."""

import importlib.util
import sys
from pathlib import Path

import volsurface

B_ROOT = Path(__file__).resolve().parents[1]


def _load_a():
    path = Path(volsurface.__file__).resolve().parents[2] / "scripts" / "unlock_holdout.py"
    spec = importlib.util.spec_from_file_location("a_unlock_holdout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(root: Path = B_ROOT) -> int:
    return _load_a().main(Path(root))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else B_ROOT))
