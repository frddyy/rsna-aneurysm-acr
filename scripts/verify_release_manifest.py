"""Verify repository artifacts against the release manifest."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "reproducibility/release_manifest.json"

manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
artifacts = manifest["artifacts"]

expected = {item["path"] for item in artifacts}

assert len(expected) == len(artifacts)
assert manifest["artifact_count"] == len(artifacts)
assert manifest["hash_algorithm"] == "SHA-256"

raw = subprocess.check_output([
    "git", "-C", str(ROOT),
    "ls-files", "-z",
    "--cached", "--others", "--exclude-standard"
])

actual = {
    name for name in raw.decode().split("\0")
    if name
}

actual.discard("reproducibility/release_manifest.json")

missing = sorted(expected - actual)
unexpected = sorted(actual - expected)
failures = []
passed = 0

for item in artifacts:
    name = item["path"]
    path = ROOT / name

    if not path.is_file() or path.is_symlink():
        failures.append(name)
        print(f"[FAIL] {name}")
        continue

    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    if (
        digest == item["sha256"]
        and path.stat().st_size == item["size_bytes"]
    ):
        passed += 1
        print(f"[PASS] {name}")
    else:
        failures.append(name)
        print(f"[FAIL] {name}")

for name in missing:
    print(f"[MISSING] {name}")

for name in unexpected:
    print(f"[UNEXPECTED] {name}")

print("\n" + "=" * 60)
print("RELEASE INTEGRITY SUMMARY")
print("=" * 60)
print("Expected artifacts :", len(artifacts))
print("Verified artifacts :", passed)
print("Failed artifacts   :", len(failures))
print("Missing artifacts  :", len(missing))
print("Unexpected files   :", len(unexpected))

assert not failures
assert not missing
assert not unexpected

print("\nRELEASE INTEGRITY: PASS")
