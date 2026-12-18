"""LLMAnalyzer: the arguments of the LangChain chat model per provider, and the text of its responses."""
from types import SimpleNamespace
from unittest.mock import patch

from src.library.LLMAnalyzer import LLMAnalyzer

RESPONSES_URL = "https://example-resource.cognitiveservices.azure.com/openai/responses?api-version=2025-04-01-preview"


def chat_model_arguments(**analyzer_arguments):
    """The model string and keyword arguments LLMAnalyzer passes to init_chat_model."""
    with patch("src.library.LLMAnalyzer.init_chat_model") as init_chat_model:
        LLMAnalyzer(**analyzer_arguments)
    (model,), kwargs = init_chat_model.call_args
    return model, kwargs


def test_azure_openai_endpoint_and_api_version_come_from_the_responses_url():
    model, kwargs = chat_model_arguments(
        provider="azure_openai", model_name="gpt-5.6-luna", api_key="secret", base_url=RESPONSES_URL, temperature=None,
    )
    assert model == "azure_openai:gpt-5.6-luna"
    assert kwargs["azure_endpoint"] == "https://example-resource.cognitiveservices.azure.com/"
    assert kwargs["azure_deployment"] == "gpt-5.6-luna"
    assert kwargs["api_version"] == "2025-04-01-preview"
    assert kwargs["use_responses_api"] is True
    assert kwargs["api_key"] == "secret"
    # not a base_url: the Azure client builds its URLs from azure_endpoint
    assert "base_url" not in kwargs
    # reasoning models only accept their default temperature
    assert "temperature" not in kwargs


def test_options_are_passed_on_and_override_what_comes_from_the_url():
    _, kwargs = chat_model_arguments(
        provider="azure_openai", model_name="gpt-5.6-luna", base_url=RESPONSES_URL,
        options={"api_version": "2025-03-01-preview", "reasoning": {"effort": "low"}},
    )
    assert kwargs["api_version"] == "2025-03-01-preview"
    assert kwargs["reasoning"] == {"effort": "low"}


def test_azure_openai_with_the_resource_endpoint_only():
    _, kwargs = chat_model_arguments(
        provider="azure_openai", model_name="gpt-4o", base_url="https://example-resource.openai.azure.com/",
        options={"api_version": "2024-10-21"},
    )
    assert kwargs["azure_endpoint"] == "https://example-resource.openai.azure.com/"
    assert kwargs["api_version"] == "2024-10-21"
    assert "use_responses_api" not in kwargs


def test_other_providers_are_unchanged():
    model, kwargs = chat_model_arguments(
        provider="mistralai", model_name="mistral-medium-3.5", api_key="secret", base_url="https://api.mistral.ai/v1",
    )
    assert model == "mistralai:mistral-medium-3.5"
    assert kwargs["base_url"] == "https://api.mistral.ai/v1"
    assert kwargs["temperature"] == 0.0
    assert kwargs["model_kwargs"] == {"response_format": {"type": "json_object"}}
    assert "azure_endpoint" not in kwargs


def test_response_text_of_a_string_and_of_content_blocks():
    assert LLMAnalyzer._response_text(SimpleNamespace(content='{"a": 1}')) == '{"a": 1}'
    # Responses API: reasoning and text blocks; only the text is the answer
    blocks = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
        {"type": "text", "text": '{"a": '},
        {"type": "text", "text": "1}"},
    ]
    assert LLMAnalyzer._response_text(SimpleNamespace(content=blocks)) == '{"a": 1}'


def test_a_response_of_content_blocks_is_parsed_as_json():
    with patch("src.library.LLMAnalyzer.init_chat_model") as init_chat_model:
        init_chat_model.return_value.invoke.return_value = SimpleNamespace(
            content=[{"type": "reasoning", "summary": []}, {"type": "text", "text": '{"entities": []}'}],
            usage_metadata=None,
        )
        analyzer = LLMAnalyzer(provider="azure_openai", model_name="gpt-5.6-luna", base_url=RESPONSES_URL,
                               temperature=None, max_retries=1)
        result = analyzer.analyze_single_entry(
            "tekst", "system", "{text}", {"entities": {"type": list, "default": []}}, text_limit=None)
    assert result == {"entities": []}
