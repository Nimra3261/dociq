"""Provider selection and error mapping for the answer-generation layer."""

from types import SimpleNamespace

import groq
import httpx
import pytest

import llm


def _groq_error(status: int) -> groq.APIStatusError:
    request = httpx.Request("POST", "https://api.groq.test/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return groq.APIStatusError("provider said no", response=response, body=None)


def _groq_client(reply=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    completions = SimpleNamespace(create=create)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


class TestResolveConfig:
    def test_defaults_to_claude(self):
        provider, model, key = llm.resolve_config({"ANTHROPIC_API_KEY": "k"})
        assert (provider, model, key) == ("anthropic", "claude-sonnet-5", "k")

    def test_groq_uses_its_own_key_and_default_model(self):
        env = {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "g"}
        assert llm.resolve_config(env) == ("groq", "openai/gpt-oss-120b", "g")

    def test_provider_name_is_case_insensitive(self):
        env = {"LLM_PROVIDER": " Groq ", "GROQ_API_KEY": "g"}
        assert llm.resolve_config(env)[0] == "groq"

    def test_model_can_be_overridden(self):
        env = {"ANTHROPIC_API_KEY": "k", "LLM_MODEL": "claude-haiku-5-5"}
        assert llm.resolve_config(env)[1] == "claude-haiku-5-5"

    def test_missing_key_names_the_variable_to_set(self):
        with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
            llm.resolve_config({"LLM_PROVIDER": "groq"})

    def test_unknown_provider_is_rejected(self):
        with pytest.raises(RuntimeError, match="LLM_PROVIDER"):
            llm.resolve_config({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "x"})


class TestGenerateWithGroq:
    @pytest.fixture(autouse=True)
    def use_groq(self, monkeypatch):
        monkeypatch.setattr(llm, "PROVIDER", "groq")

    def test_returns_the_model_text(self, monkeypatch):
        monkeypatch.setattr(llm, "_client", _groq_client(reply="Grounded answer."))
        assert llm.generate("system", "question") == "Grounded answer."

    def test_empty_reply_becomes_empty_string(self, monkeypatch):
        monkeypatch.setattr(llm, "_client", _groq_client(reply=None))
        assert llm.generate("system", "question") == ""

    def test_rate_limit_is_reported_as_429(self, monkeypatch):
        monkeypatch.setattr(llm, "_client", _groq_client(error=_groq_error(429)))
        with pytest.raises(llm.LLMError) as caught:
            llm.generate("system", "question")
        assert caught.value.status_code == 429

    def test_other_provider_errors_are_reported_as_502(self, monkeypatch):
        monkeypatch.setattr(llm, "_client", _groq_client(error=_groq_error(500)))
        with pytest.raises(llm.LLMError) as caught:
            llm.generate("system", "question")
        assert caught.value.status_code == 502

    def test_unreachable_provider_is_reported_as_503(self, monkeypatch):
        request = httpx.Request("POST", "https://api.groq.test")
        down = groq.APIConnectionError(request=request)
        monkeypatch.setattr(llm, "_client", _groq_client(error=down))
        with pytest.raises(llm.LLMError) as caught:
            llm.generate("system", "question")
        assert caught.value.status_code == 503
