"""Verify the pinned source archive against the patched working tree."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from binding import ROOT, digest

BASE = "bdba4a48782f90113e9588cc4894905dac774369"
CHANGES = {
    "onnxruntime/core/mlas/lib/q4_dq.cpp": (
        "a356c89db540120301f3805bb88622fc401ffd90",
        "ccefb431479aa7c8e67b6833da00605329b2e2fa",
    ),
    "onnxruntime/test/mlas/unittest/test_blockq4.cpp": (
        "2a4e07e2b31f08c4f7f06dd36b3aaeaf40d6bca1",
        "c6b175122af2ab3c6e313d2e8d7a744d210075dd",
    ),
}


def git_blob(b):
    return hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    a = p.parse_args()
    patch = ROOT / "stream-w8.patch"
    if digest(patch) != "1cb418608cde4f20dc69b7c772dd496d9a57ee492a4340bc389198ed5adac6fb":
        raise ValueError("Patch differs")
    subprocess.run(
        ["git", "-C", str(a.work), "apply", "--no-index", "--check", "-R", str(patch)], check=True
    )
    with zipfile.ZipFile(a.archive) as z:
        if z.comment != BASE.encode():
            raise ValueError("Unexpected archive revision")
        files = [f for f in z.infolist() if not f.is_dir()]
        modified = []
        for f in files:
            prefix, rel = f.filename.split("/", 1)
            if prefix != "onnxruntime-" + BASE or ".." in Path(rel).parts or Path(rel).is_absolute():
                raise ValueError("Unexpected source path")
            clean = z.read(f)
            checked = (a.work / rel).read_bytes()
            if clean != checked:
                if rel not in CHANGES or (git_blob(clean), git_blob(checked)) != CHANGES[rel]:
                    raise ValueError(f"Unexpected edit in {rel}")
                modified.append(rel)
    if sorted(modified) != sorted(CHANGES):
        raise ValueError("Expected both the kernel and test edits")
    print(
        json.dumps(
            {
                "base": BASE,
                "archive_files": len(files),
                "modified": sorted(modified),
                "patch_sha256": digest(patch),
                "archive_sha256": digest(a.archive),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
