"""Verify the frozen campaign and the source overlay used by the test suite."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "campaign"
BASE_FILES = {"__init__.py", "protocol.py"}


def main():
    manifest = json.loads((CAMPAIGN / "SHA256_FINAL.json").read_bytes())
    for relative, expected in manifest.items():
        original = (CAMPAIGN / relative).read_bytes()
        if hashlib.sha256(original).hexdigest() != expected:
            raise SystemExit(f"Frozen artifact mismatch: {relative}")
        path = Path(relative)
        if path.parent == Path("src/narcis") and path.name not in BASE_FILES:
            if (ROOT / relative).read_bytes() != original:
                raise SystemExit(f"Integrated source mismatch: {relative}")
    base_manifest = json.loads((ROOT / "docs" / "BASE_SOURCE_SHA256.json").read_bytes())
    for relative, expected in base_manifest.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Pinned base source mismatch: {relative}")
    print(f"Verified {len(manifest)} frozen files and their integrated source overlay.")


if __name__ == "__main__":
    main()
