"""Fetch the MultiHop-RAG dataset files at a pinned revision and verify their SHA-256.

The files are served from the Hugging Face dataset repo ``yixuantt/MultiHopRAG`` at a fixed
commit. The expected hashes are the Git LFS object ids recorded in the authors' GitHub repo
``yixuantt/MultiHop-RAG`` (``dataset/`` at commit ``89d5b19``), so a successful download
proves both official sources hold byte-identical data.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import httpx2

HF_REPO = "yixuantt/MultiHopRAG"
HF_REVISION = "71ac0d0bd1f951d2d6b70311f7d2ae404e1ffa82"
GITHUB_REPO = "yixuantt/MultiHop-RAG"
GITHUB_REVISION = "89d5b19bcc8f42b666a20ebda009fafdfe9fe810"
LICENSE = "ODC-BY"
CORPUS_FILE = "corpus.json"
QUERIES_FILE = "MultiHopRAG.json"


@dataclass(frozen=True)
class RemoteFile:
    """One dataset file with its expected size and SHA-256."""

    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        """Download URL pinned to ``HF_REVISION``."""
        return f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{self.name}"


FILES = (
    RemoteFile(
        CORPUS_FILE, 6_785_567, "20b61b5ab84de84a927420c5d265b7ec8d859ae49980699958a787ade9e4d28f"
    ),
    RemoteFile(
        QUERIES_FILE, 5_171_312, "03cfb4926461f868684903aadc8024447bdda5bb3f6804741424cce338515bff"
    ),
)


class ChecksumError(RuntimeError):
    """A dataset file does not match its pinned size or SHA-256."""


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of the file at ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(client: httpx2.Client, raw_dir: Path, files: tuple[RemoteFile, ...] = FILES) -> list[str]:
    """Download each missing file into ``raw_dir`` and verify it; return one line per file.

    A file already present is verified, never overwritten: a mismatch raises
    ``ChecksumError`` and leaves it in place for inspection. Downloads go to a ``.part``
    file that is renamed only after its hash matches.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for remote in files:
        target = raw_dir / remote.name
        if target.exists():
            if sha256_file(target) != remote.sha256:
                raise ChecksumError(
                    f"{target} exists but its SHA-256 differs from the pinned value; "
                    "move it aside and run the download again"
                )
            lines.append(f"{remote.name}: present, sha256 ok")
            continue
        part = target.with_name(target.name + ".part")
        with client.stream("GET", remote.url, follow_redirects=True) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for block in response.iter_bytes():
                    handle.write(block)
        size, digest = part.stat().st_size, sha256_file(part)
        if size != remote.size or digest != remote.sha256:
            part.unlink()
            raise ChecksumError(
                f"{remote.name}: got {size} bytes sha256 {digest}, "
                f"expected {remote.size} bytes sha256 {remote.sha256}"
            )
        part.replace(target)
        lines.append(f"{remote.name}: downloaded {size:,} bytes, sha256 ok")
    return lines
