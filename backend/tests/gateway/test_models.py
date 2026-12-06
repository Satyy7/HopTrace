import pytest

from app.gateway.models import (
    APPROVED,
    EMBEDDER,
    GENERATOR,
    JUDGE,
    ModelSpec,
    chat_body,
    embedding_body,
)

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("spec", APPROVED, ids=lambda s: s.model)
def test_every_approved_model_is_pinned_without_fallbacks(spec: ModelSpec) -> None:
    prefs = spec.provider_prefs()
    assert prefs["only"] == [spec.provider]
    assert prefs["allow_fallbacks"] is False


@pytest.mark.parametrize("spec", [s for s in APPROVED if s.kind == "chat"], ids=lambda s: s.model)
def test_every_chat_body_disables_reasoning_explicitly(spec: ModelSpec) -> None:
    body = chat_body(spec, MESSAGES, max_tokens=16)
    assert body["reasoning"] in ({"enabled": False}, {"effort": "none"})
    assert body["provider"] == spec.provider_prefs()


def test_chat_model_without_reasoning_setting_rejected() -> None:
    with pytest.raises(ValueError, match="explicit reasoning"):
        ModelSpec("x/y", provider="p", kind="chat")


def test_judge_and_generator_are_different_families() -> None:
    assert GENERATOR.model.split("/")[0] != JUDGE.model.split("/")[0]


def test_embedder_pins_quantization() -> None:
    assert EMBEDDER.provider_prefs()["quantizations"] == ["bf16"]


def test_chat_body_defaults_are_deterministic() -> None:
    body = chat_body(GENERATOR, MESSAGES, max_tokens=16)
    assert body["temperature"] == 0.0
    assert body["seed"] == 0
    assert "response_format" not in body


def test_chat_body_optional_fields() -> None:
    body = chat_body(
        JUDGE, MESSAGES, max_tokens=16, seed=None, response_format={"type": "json_object"}
    )
    assert "seed" not in body
    assert body["response_format"] == {"type": "json_object"}


def test_chat_body_requires_positive_max_tokens() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        chat_body(GENERATOR, MESSAGES, max_tokens=0)


def test_bodies_reject_wrong_model_kind() -> None:
    with pytest.raises(ValueError, match="not chat"):
        chat_body(EMBEDDER, MESSAGES, max_tokens=16)
    with pytest.raises(ValueError, match="not embedding"):
        embedding_body(GENERATOR, ["x"])


def test_embedding_body() -> None:
    body = embedding_body(EMBEDDER, ["a", "b"])
    assert body == {
        "model": "qwen/qwen3-embedding-8b",
        "input": ["a", "b"],
        "encoding_format": "float",
        "provider": {"only": ["nebius"], "allow_fallbacks": False, "quantizations": ["bf16"]},
    }
    with pytest.raises(ValueError, match="empty"):
        embedding_body(EMBEDDER, [])
