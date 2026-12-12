"""Generate SHA-256 fingerprints for repository release artifacts."""

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reproducibility/release_manifest.json"

ALLOWED_DIRS = {
    "checkpoints",
    "configs",
    "docs",
    "notebooks",
    "reproducibility",
    "results",
    "scripts",
}

ALLOWED_ROOT_FILES = {
    ".gitignore",
    "README.md",
    "requirements.txt",
    "LICENSE",
    "CITATION.cff",
}

ALLOWED_SUFFIXES = {
    ".csv",
    ".json",
    ".md",
    ".svg",
    ".py",
    ".ipynb",
    ".txt",
    ".cff",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


raw = subprocess.check_output(
    [
        "git", "-C", str(ROOT),
        "ls-files", "-z",
        "--cached", "--others", "--exclude-standard",
    ]
)

candidates = sorted({
    name for name in raw.decode().split("\0") if name
})

artifacts = []

for name in candidates:
    relative = Path(name)
    path = ROOT / relative

    if path == OUTPUT:
        continue

    allowed = (
        name in ALLOWED_ROOT_FILES
        or (
            relative.parts[0] in ALLOWED_DIRS
            and relative.suffix in ALLOWED_SUFFIXES
        )
    )

    if not allowed:
        raise RuntimeError(
            f"Unexpected release candidate: {name}"
        )

    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"Invalid file: {name}")

    artifacts.append({
        "path": relative.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    })

manifest = {
    "experiment_id": "rsna-acr-001",
    "status": "release_candidate",
    "hash_algorithm": "SHA-256",
    "artifact_count": len(artifacts),
    "artifacts": artifacts,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(
    json.dumps(manifest, indent=2) + "\n",
    encoding="utf-8",
)

print(f"Manifest: {OUTPUT.relative_to(ROOT)}")
print(f"Artifacts: {len(artifacts)}")
print(
    "Total bytes:",
    sum(item["size_bytes"] for item in artifacts),
)
print("RELEASE MANIFEST GENERATED")
