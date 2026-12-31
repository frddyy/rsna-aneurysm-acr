"""Verify the v1.1.0 release tree from a checkout or source archive."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "reproducibility/release_manifest_v1.1.0.json"


def main():
    manifest = json.loads((ROOT/MANIFEST).read_text())
    entries = manifest["artifacts"]
    expected = {entry["path"] for entry in entries}
    if len(expected) != manifest["artifact_count"] or len(expected) != len(entries):
        sys.exit("Manifest has inconsistent counts")
    if manifest["version"] != "v1.1.0" or manifest["hash_algorithm"] != "SHA-256":
        sys.exit("Unexpected manifest version or digest algorithm")
    if (ROOT/".git").exists():
        actual = {name.decode() for name in subprocess.check_output(
            ["git","-C",str(ROOT),"ls-files","-z"]).split(b"\0") if name}
    else:
        actual = {path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*") if path.is_file()}
    if expected != actual - {MANIFEST}:
        sys.exit("Release path inventory mismatch")
    for entry in entries:
        path = ROOT / entry["path"]
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            sys.exit("Invalid release path: " + entry["path"])
        raw = path.read_bytes()
        if len(raw) != entry["size_bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            sys.exit("Release fingerprint mismatch: " + entry["path"])
    print(f"Release integrity PASS: {len(entries)} files verified")


if __name__ == "__main__":
    main()
