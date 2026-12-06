import hashlib
from pathlib import Path

import httpx2
import pytest

from app.data.download import FILES, HF_REVISION, ChecksumError, RemoteFile, fetch, sha256_file

PAYLOAD = b'[{"title": "x"}]'
GOOD = RemoteFile("corpus.json", len(PAYLOAD), hashlib.sha256(PAYLOAD).hexdigest())


def _client(body: bytes, seen: list[str]) -> httpx2.Client:
    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(request.url))
        return httpx2.Response(200, content=body)

    return httpx2.Client(transport=httpx2.MockTransport(handler))


def test_pinned_files_use_fixed_revision() -> None:
    assert {f.name for f in FILES} == {"corpus.json", "MultiHopRAG.json"}
    assert all(f"/resolve/{HF_REVISION}/" in f.url for f in FILES)
    assert all(len(f.sha256) == 64 for f in FILES)


def test_download_verifies_and_renames(tmp_path: Path) -> None:
    seen: list[str] = []
    with _client(PAYLOAD, seen) as client:
        lines = fetch(client, tmp_path, (GOOD,))
    assert seen == [GOOD.url]
    assert (tmp_path / "corpus.json").read_bytes() == PAYLOAD
    assert not list(tmp_path.glob("*.part"))
    assert lines == [f"corpus.json: downloaded {len(PAYLOAD)} bytes, sha256 ok"]


def test_bad_download_is_discarded(tmp_path: Path) -> None:
    with _client(b"tampered", []) as client, pytest.raises(ChecksumError, match="expected"):
        fetch(client, tmp_path, (GOOD,))
    assert list(tmp_path.iterdir()) == []


def test_present_file_is_verified_not_downloaded(tmp_path: Path) -> None:
    (tmp_path / "corpus.json").write_bytes(PAYLOAD)
    seen: list[str] = []
    with _client(b"unused", seen) as client:
        assert fetch(client, tmp_path, (GOOD,)) == ["corpus.json: present, sha256 ok"]
    assert seen == []


def test_present_mismatched_file_is_never_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "corpus.json"
    target.write_bytes(b"locally edited")
    with _client(PAYLOAD, []) as client, pytest.raises(ChecksumError, match="move it aside"):
        fetch(client, tmp_path, (GOOD,))
    assert target.read_bytes() == b"locally edited"


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(PAYLOAD)
    assert sha256_file(path) == GOOD.sha256
