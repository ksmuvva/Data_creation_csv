"""Claude (Anthropic) LLM provider implementation."""

from typing import TypeVar, Any
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from .base import LLMProvider

T = TypeVar("T")


class ClaudeProvider(LLMProvider[T]):
    """Claude provider implementation using LangChain."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        """Initialize the Claude provider.

        Args:
            api_key: Anthropic API key.
            model: Model identifier (default: claude-sonnet-4-20250514).
        """
        self.model = model
        self.client = ChatAnthropic(
            api_key=api_key,
            model=model,
            temperature=0.7,
        )

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a text completion.

        Args:
            prompt: The prompt to send to the LLM.
            **kwargs: Additional arguments (system_prompt, temperature, etc.).

        Returns:
            The generated text response.
        """
        messages = []

        if system_prompt := kwargs.get("system_prompt"):
            messages.append(SystemMessage(content=system_prompt))

        messages.append(HumanMessage(content=prompt))

        response = await self.client.ainvoke(messages)
        return str(response.content)

    async def generate_structured(
        self, prompt: str, schema: type[T], **kwargs: Any
    ) -> T:
        """Generate a structured output matching the provided schema.

        Args:
            prompt: The prompt to send to the LLM.
            schema: A Pydantic model class defining the expected output structure.
            **kwargs: Additional arguments.

        Returns:
            An instance of the schema type with the generated data.
        """
        # Use LangChain's structured output feature
        structured_llm = self.client.with_structured_output(schema)

        messages = []
        if system_prompt := kwargs.get("system_prompt"):
            messages.append(SystemMessage(content=system_prompt))

        messages.append(HumanMessage(content=prompt))

        response = await structured_llm.ainvoke(messages)
        return response  # type: ignore

    def get_model_name(self) -> str:
        """Get the name of the current model."""
        return self.model

    def get_provider_name(self) -> str:
        """Get the provider name."""
        return "claude"
