"""
Configuration Management with Pydantic Validation

This module provides Pydantic models for validating application configuration
loaded from config.json.
"""

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from decide_ai_service_base.config import load_config


class LlmConfig(BaseModel):
    """LLM provider configuration for the segmentation task."""

    provider: str = Field(
        default="ollama",
        description="LangChain provider name, e.g. 'ollama', 'openai', 'mistral'"
    )
    model_name: str = Field(
        default="mistral-nemo",
        description="Model name as understood by the provider"
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="API key for the provider"
    )
    base_url: str | None = Field(
        default=None,
        description="Custom base URL (required for Ollama and self-hosted endpoints)"
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Generation temperature (lower = more deterministic)"
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        description="Max attempts on LLM call failure"
    )
    retry_delay: float = Field(
        default=15.0,
        ge=0,
        description="Seconds to sleep between retries"
    )


class TargetConfig(BaseModel):
    """
    A kind of task input and how to segment it, after the targets of the annotation-review-service: which inputs it
    applies to (a SPARQL check on ?target) and the SHACL shape to segment them along. Relative paths are
    resolved against the project root.
    """

    uri: str = Field(
        description="URI identifying the target, e.g. for a test case to name it (test:config)"
    )
    label: str | None = Field(
        default=None,
        description="Human-readable name of the target"
    )
    prefixes: str = Field(
        default="",
        description="PREFIX declarations used by target_filter"
    )
    target_filter: str = Field(
        description="SPARQL graph pattern on ?target, a resource in the task's input container: the target applies "
                    "to the resources it matches, e.g. '?target a besluit:Besluit .'"
    )
    text_predicate: str = Field(
        description="Property of the input resource holding the text to segment"
    )
    shape_path: str = Field(
        description="SHACL shape (Turtle) describing what to segment"
    )
    example_text_path: str | None = Field(
        default=None,
        description="Text of a worked example, shown numbered in the prompt with the answer in example_answer_path; "
                    "none for no worked example"
    )
    example_answer_path: str | None = Field(
        default=None,
        description="The expected JSON answer for the text in example_text_path, with the keys of the prompt"
    )
    placeholders: bool = Field(
        default=False,
        description="A relation to a class that no node shape in scope is of can also be given as the passage that "
                    "mentions what it refers to (e.g. a target audience): that becomes a new entity of the "
                    "relation's sh:class, one per distinct passage, without properties of its own"
    )


class SegmentationConfig(BaseModel):
    """Segmentation model configuration for document structure extraction."""

    llm: LlmConfig = Field(
        default_factory=LlmConfig,
        description="LLM provider and model settings"
    )
    targets: dict[str, TargetConfig] = Field(
        min_length=1,
        description="Kinds of task inputs to segment, by name; an input is segmented with the first target (in this "
                    "order) whose target_filter matches it"
    )


class AppConfig(BaseSettings):
    """Root application configuration model."""
    
    model_config = SettingsConfigDict(
        extra="forbid", # Reject extra fields not defined in the model
        env_nested_delimiter="__",  # allows SEGMENTATION__LLM__API_KEY etc.
        env_ignore_empty=True,      # treat empty string env vars as unset
    )
    
    segmentation: SegmentationConfig = Field(
        default_factory=SegmentationConfig,
        description="Segmentation model configuration"
    )


def get_config() -> AppConfig:
    """
    Get the current configuration instance.
    
    If not yet loaded, attempts to load from default location.
    
    Returns:
        AppConfig instance
    """
    return load_config(AppConfig)
