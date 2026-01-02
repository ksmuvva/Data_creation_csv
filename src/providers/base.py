"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod
from typing import TypeVar, Generic, Any

T = TypeVar("T")


class LLMProvider(ABC, Generic[T]):
    """Abstract base class for LLM providers.

    This provides a common interface for both OpenAI and Claude providers,
    allowing the agent system to work with either provider interchangeably.
    """

    @abstractmethod
    async def generate(self, prompt: str, **kwargs: Any) -> str:
        """Generate a text completion.

        Args:
            prompt: The prompt to send to the LLM.
            **kwargs: Additional provider-specific arguments.

        Returns:
            The generated text response.
        """
        pass

    @abstractmethod
    async def generate_structured(
        self, prompt: str, schema: type[T], **kwargs: Any
    ) -> T:
        """Generate a structured output matching the provided schema.

        Args:
            prompt: The prompt to send to the LLM.
            schema: A Pydantic model class defining the expected output structure.
            **kwargs: Additional provider-specific arguments.

        Returns:
            An instance of the schema type with the generated data.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get the name of the current model being used.

        Returns:
            The model identifier string.
        """
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Get the name of this provider.

        Returns:
            The provider name (e.g., 'openai', 'claude').
        """
        pass
