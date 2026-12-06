from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.eval.config import OracleRetrieval, RandomRetrieval, load_config

BASE = 'name = "x"\nchunkset = "chunks-0123456789ab"\n'


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_typed_retrieval(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, BASE + '[retrieval]\nkind = "random"\nseed = 3\n'))
    assert config.retrieval == RandomRetrieval(kind="random", seed=3)
    assert config.retrieval_depth == 50


def test_hash_ignores_layout_but_not_values(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, BASE + '[retrieval]\nkind = "oracle"\n'))
    b = load_config(
        _write(
            tmp_path,
            'chunkset = "chunks-0123456789ab"\nname = "x"\nretrieval = {kind = "oracle"}\n',
        )
    )
    assert a.sha256() == b.sha256()
    assert a.model_copy(update={"retrieval_depth": 10}).sha256() != a.sha256()
    assert isinstance(a.retrieval, OracleRetrieval)


@pytest.mark.parametrize(
    "text",
    [
        BASE + '[retrieval]\nkind = "oracle"\ntypo = 1\n',  # unknown key
        BASE + '[retrieval]\nkind = "bm25"\n',  # unknown kind
        'name = "Bad Name"\nchunkset = "chunks-0123456789ab"\n[retrieval]\nkind = "oracle"\n',
        BASE + 'retrieval_depth = 0\n[retrieval]\nkind = "oracle"\n',
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, text))


def test_committed_configs_parse() -> None:
    for path in sorted((REPO_ROOT / "configs").glob("*.toml")):
        assert load_config(path).name == path.stem
