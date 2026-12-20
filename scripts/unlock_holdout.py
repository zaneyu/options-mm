"""B's unlock_holdout: pins the committed design outputs, then runs A's script of the same name against B's repo root.

Refuses (1, writes nothing) unless, in B's git repo:

- ``PREREGISTRATION.md``, ``results/design/BTC/frozen.json`` and ``results/design/{BTC,ETH}/sizing.csv`` are tracked
  and unmodified (committed and clean);
- ``PREREGISTRATION.md`` holds exactly one line ``frozen.json sha256: <hex>`` (the whole line, lower-case hex), equal
  to the sha256 of that frozen.json;
- frozen.json records ``design_code_sha256`` (written by ``prereg_tables`` from the design cache manifest).

A's script then writes ``HOLDOUT_UNLOCK`` (the prereg commit and a stamp; A's ``check_unlock_order`` reads line 1),
and this appends ``frozen.json sha256: <hex>`` and ``design_code_sha256: <hex>``. The holdout and forward gates
(``run_holdout.refusal``) compare frozen.json and the current ``config.code_sha256`` with these two lines, never with
the working-tree prereg. Commit ``HOLDOUT_UNLOCK`` to publish the unlock.
"""

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import volsurface

B_ROOT = Path(__file__).resolve().parents[1]
PREREG = "PREREGISTRATION.md"
FROZEN = "results/design/BTC/frozen.json"
PINNED = (PREREG, FROZEN, "results/design/BTC/sizing.csv", "results/design/ETH/sizing.csv")
SHA_LINE = re.compile(r"frozen\.json sha256: ([0-9a-f]{64})")
CODE_LINE = re.compile(r"design_code_sha256: ([0-9a-f]{64})")


def _load_a():
    path = Path(volsurface.__file__).resolve().parents[2] / "scripts" / "unlock_holdout.py"
    spec = importlib.util.spec_from_file_location("a_unlock_holdout", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def parse(text: str) -> dict | None:
    """``prereg_commit``, ``stamp``, ``frozen_sha256`` and ``design_code_sha256`` of a ``HOLDOUT_UNLOCK`` text; None
    unless it holds exactly one frozen.json line and one design code line after A's two lines."""
    lines = [ln.strip() for ln in text.splitlines()]
    fz = [m[1] for ln in lines[2:] if (m := SHA_LINE.fullmatch(ln))]
    code = [m[1] for ln in lines[2:] if (m := CODE_LINE.fullmatch(ln))]
    if len(lines) < 2 or len(fz) != 1 or len(code) != 1:
        return None
    return {"prereg_commit": lines[0], "stamp": lines[1], "frozen_sha256": fz[0], "design_code_sha256": code[0]}


def refusal(root: Path) -> tuple[str | None, dict]:
    """Why the holdout may not be unlocked in ``root``, or None, and the pins to record."""
    untracked = [p for p in PINNED if _git(root, "ls-files", "--error-unmatch", p).returncode != 0]
    if untracked:
        return f"not committed: {untracked}", {}
    dirty = _git(root, "status", "--porcelain", "--", *PINNED).stdout.strip()
    if dirty:
        return f"modified since the last commit:\n{dirty}", {}
    shas = [m[1] for ln in (root / PREREG).read_text().splitlines() if (m := SHA_LINE.fullmatch(ln.strip()))]
    if len(shas) != 1:
        return f"{PREREG} must hold exactly one line 'frozen.json sha256: <hex>' ({len(shas)} found)", {}
    have = hashlib.sha256((root / FROZEN).read_bytes()).hexdigest()
    if shas[0] != have:
        return f"{PREREG} pins frozen.json sha256 {shas[0]}, the committed {FROZEN} is {have}", {}
    code = json.loads((root / FROZEN).read_text()).get("design_code_sha256")
    if not isinstance(code, str) or not re.fullmatch(r"[0-9a-f]{64}", code):
        return f"{FROZEN} lacks design_code_sha256 (run prereg_tables before the prereg)", {}
    return None, {"frozen_sha256": have, "design_code_sha256": code}


def main(root: Path = B_ROOT) -> int:
    root = Path(root)
    why, pins = refusal(root)
    if why:
        print(f"refusing: {why}", file=sys.stderr)
        return 1
    rc = _load_a().main(root)
    if rc != 0:
        return rc
    u = root / "HOLDOUT_UNLOCK"
    u.write_text(u.read_text() + f"frozen.json sha256: {pins['frozen_sha256']}\n"
                 f"design_code_sha256: {pins['design_code_sha256']}\n")
    print(f"HOLDOUT_UNLOCK pins frozen.json {pins['frozen_sha256']} and design code {pins['design_code_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else B_ROOT))
