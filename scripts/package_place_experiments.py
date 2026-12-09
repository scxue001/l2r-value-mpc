"""Package task-C inputs/results for HPC transfer without SSH or Git LFS.

inputs: pack existing demonstrations, checkpoints and baseline history.
verify: verify files after extracting an input archive in the repository root.
results: pack an HPC run, including paired training checkpoints, for local review.
Archives contain repository-relative paths and a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rloc.eval.common import ROOT

INPUTS = (
    "checkpoints/place_demos.pt",
    "checkpoints/value_place.resume.pt",
    "checkpoints/value_place_r30.pt",
    "checkpoints/value_place_r35.pt",
    "checkpoints/value_place_r40.pt",
    "results/place_value/history.csv",
)
INPUT_MANIFEST = "results/place_transfer/input_manifest.json"
RESULT_MANIFEST = "results/place_transfer/result_manifest.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_file(path: Path, root: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"refusing to package symlink: {path}")
    name = path.resolve().relative_to(root.resolve()).as_posix()
    if not path.is_file():
        raise ValueError(f"missing file: {path}")
    return name


def pack(root: Path, files: list[Path], output: Path, manifest_name: str, commit: str) -> dict:
    files = sorted(files)
    identities = {relative_file(path, root): digest(path) for path in files}
    if output.resolve() in [path.resolve() for path in files]:
        raise ValueError("the archive cannot replace an input file")
    manifest = {"git_commit": commit, "files": identities}
    content = (json.dumps(manifest, indent=2) + "\n").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: never overwrite a previous transfer archive.
    with output.open("xb") as stream:
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for path in files:
                archive.add(path, arcname=relative_file(path, root), recursive=False)
            info = tarfile.TarInfo(manifest_name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return manifest


def verify(root: Path, manifest: dict) -> None:
    for name, expected in manifest["files"].items():
        path = root / name
        if relative_file(path, root) != name or digest(path) != expected:
            raise ValueError(f"checksum mismatch: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    inputs = sub.add_parser("inputs", help="archive the original training inputs for HPC upload")
    inputs.add_argument("--out", type=Path, default=ROOT / "place_hpc_inputs.tar.gz")
    check = sub.add_parser("verify", help="verify an extracted archive against its manifest")
    check.add_argument("--manifest", type=Path, default=ROOT / INPUT_MANIFEST)
    results = sub.add_parser("results", help="archive the completed/partial HPC run for download")
    results.add_argument("--run-dir", type=Path, default=ROOT / "results/place_hpc")
    results.add_argument("--out", type=Path, default=ROOT / "place_hpc_results.tar.gz")
    args = parser.parse_args()
    try:
        if args.mode == "verify":
            manifest = json.loads(args.manifest.read_text())
            verify(ROOT, manifest)
            print(f"Verified {len(manifest['files'])} files; producing checkout {manifest['git_commit']}")
            return
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if args.mode == "inputs":
            files = [ROOT / path for path in INPUTS]
            manifest_name = INPUT_MANIFEST
        else:
            # Pick up both metrics and continuation checkpoints, not just plots.
            args.run_dir.resolve().relative_to(ROOT.resolve())
            files = [path for path in args.run_dir.rglob("*")
                     if path.is_file() and not path.name.endswith((".lock", ".tmp"))]
            if not files:
                raise ValueError(f"no results found in {args.run_dir}")
            manifest_name = RESULT_MANIFEST
        manifest = pack(ROOT, files, args.out, manifest_name, commit)
        print(f"Packed {len(manifest['files'])} files into {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
