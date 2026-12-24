"""Verify the merged Foodlen checkout with Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("liujie_delta.json")


def verify():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", action="store_true", help="Require the five incremental weights")
    parser.add_argument("--rgb", action="store_true", help="Require all nine weights")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_bytes())
    optional = set() if args.bundle or args.rgb else set(manifest["git_ignored"])
    if not args.rgb:
        optional.update(manifest["external"])
    errors = []
    for section in ("addition", "reused", "external"):
        skipped = 0
        for name, expected in manifest[section].items():
            path = ROOT / name
            if name in optional and not path.exists():
                skipped += 1
                continue
            if not path.is_file():
                errors.append(f"Missing: {name}")
                continue
            with path.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != expected:
                errors.append(f"Changed: {name}")
        print(section, "checked", len(manifest[section])-skipped, "skipped", skipped)
    if errors:
        raise SystemExit("\n".join(errors))
    print("PASS file checksums only. No inference performed.")


if __name__ == "__main__":
    verify()
