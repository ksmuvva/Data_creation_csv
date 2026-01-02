"""Configuration management for the AI Data Generation Agent."""

import os
from dataclasses import dataclass, field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

ProviderType = Literal["openai", "claude"]


@dataclass
class AgentConfig:
    """Configuration for agent behavior."""

    max_reflection_iterations: int = 3
    confidence_threshold: int = 7
    default_row_count: int = 100


@dataclass
class ProviderConfig:
    """Configuration for LLM providers."""

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    default_provider: ProviderType = field(
        default_factory=lambda: os.getenv("DEFAULT_PROVIDER", "claude")  # type: ignore
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o")
    )
    claude_model: str = field(
        default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
    )


@dataclass
class OutputConfig:
    """Configuration for output settings."""

    default_output_dir: str = field(
        default_factory=lambda: os.getenv("DEFAULT_OUTPUT_DIR", "./output")
    )
    default_filename: str = "generated_data.csv"


@dataclass
class Config:
    """Main configuration container."""

    agent: AgentConfig = field(default_factory=AgentConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    def validate(self) -> list[str]:
        """Validate configuration and return list of errors."""
        errors = []

        if not self.provider.openai_api_key and not self.provider.anthropic_api_key:
            errors.append(
                "At least one API key (OPENAI_API_KEY or ANTHROPIC_API_KEY) must be set"
            )

        if self.provider.default_provider == "openai" and not self.provider.openai_api_key:
            errors.append("OPENAI_API_KEY required when default provider is 'openai'")

        if self.provider.default_provider == "claude" and not self.provider.anthropic_api_key:
            errors.append(
                "ANTHROPIC_API_KEY required when default provider is 'claude'"
            )

        return errors


def load_config() -> Config:
    """Load and return configuration."""
    return Config()
