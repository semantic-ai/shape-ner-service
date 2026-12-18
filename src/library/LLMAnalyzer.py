import json
import re
import time
from typing import Dict, Any, Optional
from urllib.parse import urlsplit, parse_qs

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from ..retry import retry_call
import json_repair
from helpers import logger


class LLMAnalyzer:
    """
    Analyzer that routes LLM calls through LangChain's init_chat_model factory.
    Supports any provider recognised by LangChain (openai, ollama, mistral, …)
    purely through configuration — no if/else branching.
    """

    def __init__(
        self,
        provider: str = "ollama",
        model_name: str = "mistral-nemo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = 0.0,
        max_retries: int = 3,
        retry_delay: float = 15.0,
        options: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self._provider = provider
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        # Task the calls are recorded on (see record_llm_call), set by the caller
        self._task = None
        # Last LangChain response, e.g. for its usage_metadata (token counts)
        self.last_response = None
        self._endpoint = base_url or "local"

        kwargs: Dict[str, Any] = {}
        # None leaves the temperature to the model: OpenAI's reasoning models only accept their default
        if temperature is not None:
            kwargs["temperature"] = temperature
        if api_key:
            kwargs["api_key"] = api_key
        if provider == "azure_openai":
            kwargs.update(self._azure_arguments(model_name, base_url))
        elif base_url:
            kwargs["base_url"] = base_url
        # JSON mode
        if provider == "ollama":
            kwargs["format"] = "json"
        elif provider in {"mistralai", "mistral"}:
            # ChatMistralAI has no response_format field: passed as model_kwargs, it is sent with every request
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}

        # Other arguments for the provider's chat model, from the config (e.g. api_version, use_responses_api)
        kwargs.update(options or {})

        self._chat_model = init_chat_model(
            f"{provider}:{model_name}",
            **kwargs,
            timeout=600,
            max_retries=0,
        )

    @staticmethod
    def _azure_arguments(deployment: str, url: Optional[str]) -> Dict[str, Any]:
        """
        The Azure OpenAI arguments of the chat model. url is the endpoint of the Azure resource or any URL on it,
        e.g. the Responses API URL the Azure portal shows: the endpoint is its scheme and host, and its api-version
        query parameter, if any, is the API version (options can override both).
        """
        arguments: Dict[str, Any] = {"azure_deployment": deployment}
        if url:
            parts = urlsplit(url)
            arguments["azure_endpoint"] = f"{parts.scheme}://{parts.netloc}/"
            api_version = parse_qs(parts.query).get("api-version")
            if api_version:
                arguments["api_version"] = api_version[0]
            if parts.path.rstrip("/").endswith("/responses"):
                arguments["use_responses_api"] = True
        return arguments

    @staticmethod
    def _response_text(response) -> str:
        """
        The text of a chat model's response. Its content is a string, or, e.g. from OpenAI's Responses API, a list
        of content blocks, of which the text blocks make up the answer (reasoning blocks are left out).
        """
        content = response.content
        if isinstance(content, str):
            return content
        return "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or block.get("type") in {"text", "output_text"}
        )

    def analyze_single_entry(
        self,
        text: str,
        system_prompt: str,
        user_prompt_template: str,
        expected_schema: Dict[str, Any],
        text_limit: Optional[int] = 8000,
    ) -> Dict[str, Any]:
        # text_limit=None sends the text as it is: the caller has already truncated it exactly where the offsets it
        # resolves later refer to (e.g. the segmentor's numbered document, cut at a line boundary)
        user_prompt = user_prompt_template.format(text=text[:text_limit])

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            start = time.monotonic()
            response = retry_call(self._chat_model.invoke, messages, max_retries=self._max_retries, retry_delay=self._retry_delay)
            duration = time.monotonic() - start

            if self._task is not None:
                from decide_ai_service_base.ai_logging import record_llm_call
                record_llm_call(self._task, self._endpoint, self.model_name, response, duration)

            self.last_response = response
            result = self._parse_json(self._response_text(response))
            return self._validate_result(result, expected_schema)

        except Exception as e:
            logger.exception("LLM analysis failed")
            raise RuntimeError(
                f"LLM analysis failed ({self._provider}:{self.model_name}): {e}"
            ) from e

    def _parse_json(self, text: str) -> Dict[str, Any]:
        """Parse JSON from LLM response with multiple fallback strategies."""
        if not isinstance(text, str):
            raise ValueError(f"Expected string response, got {type(text)}")

        original_text = text
        text = text.strip()

        if not text:
            raise ValueError("Empty response from LLM")

        # 1. Direct parse
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError(f"Expected JSON object, got {type(parsed)}")
        except json.JSONDecodeError:
            pass

        # 2. Strip markdown code fences
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if fence_match:
            fenced_text = fence_match.group(1).strip()

            try:
                parsed = json.loads(fenced_text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

            # 2b. Repair fenced JSON
            try:
                repaired = json_repair.loads(fenced_text)
                if isinstance(repaired, dict):
                    return repaired
            except Exception:
                pass

        # 3. Find first valid JSON object embedded in text
        decoder = json.JSONDecoder()

        for i, char in enumerate(text):
            if char != "{":
                continue

            try:
                parsed, _ = decoder.raw_decode(text[i:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

        # 4. Extract balanced {...} block
        json_block = self._extract_balanced_json_object(text)
        if json_block:
            try:
                parsed = json.loads(json_block)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

            # 4b. Repair extracted JSON block
            try:
                repaired = json_repair.loads(json_block)
                if isinstance(repaired, dict):
                    return repaired
            except Exception:
                pass

        # 5. Last resort: repair entire response
        try:
            repaired = json_repair.loads(text)
            if isinstance(repaired, dict):
                return repaired
        except Exception:
            pass

        raise ValueError(
            "Could not parse JSON from response. First 1000 chars:\n"
            f"{original_text[:1000]}"
        )

    def _extract_balanced_json_object(self, text: str) -> Optional[str]:
        """
        Extract the first balanced {...} JSON-like object from text.
        Handles braces inside strings.
        """

        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape = False

        for i in range(start, len(text)):
            char = text[i]

            if escape:
                escape = False
                continue

            if char == "\\":
                escape = True
                continue

            if char == '"':
                in_string = not in_string
                continue

            if in_string:
                continue

            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1

                if depth == 0:
                    return text[start : i + 1]

        return None

    # Schema validation helpers
    def _validate_result(self, result: Dict[str, Any], expected_schema: Dict[str, Any]) -> Dict[str, Any]:
        validated_result = {}

        for key, schema_info in expected_schema.items():
            if isinstance(schema_info, dict) and "default" in schema_info:
                default_value = schema_info["default"]
                expected_type = schema_info.get("type", type(default_value))

                clean_key = key.strip()
                value = None

                for result_key in result.keys():
                    if result_key.strip() == clean_key:
                        value = result[result_key]
                        break

                if value is not None:
                    if expected_type == list:
                        if isinstance(value, list):
                            validated_result[clean_key] = value
                        elif value:
                            validated_result[clean_key] = [value]
                        else:
                            validated_result[clean_key] = default_value
                    else:
                        validated_result[clean_key] = value if isinstance(value, expected_type) else default_value
                else:
                    validated_result[clean_key] = default_value
            else:
                clean_key = key.strip()
                value = None
                for result_key in result.keys():
                    if result_key.strip() == clean_key:
                        value = result[result_key]
                        break
                validated_result[clean_key] = value if value is not None else schema_info

        return validated_result
