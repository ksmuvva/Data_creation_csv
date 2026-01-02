"""Orchestrator Agent - Main workflow coordinator using LangGraph."""

from typing import Any, Literal
from dataclasses import dataclass
from langgraph.graph import StateGraph, END

from ..providers.base import LLMProvider
from ..schemas.state import AgentState, ValidationResult
from ..schemas.data import DataSchema
from .planner import PlannerAgent
from .generator import GeneratorAgent
from .validator import ValidatorAgent
from .reflector import ReflectorAgent


class OrchestratorAgent:
    """Main orchestrator that coordinates the data generation workflow.

    Uses LangGraph to manage the state machine:
    START -> PLANNING -> GENERATING -> VALIDATING -> (REFLECTING <-> GENERATING) -> END
    """

    def __init__(self, provider: LLMProvider, max_iterations: int = 3):
        """Initialize the orchestrator.

        Args:
            provider: The LLM provider to use.
            max_iterations: Maximum reflection iterations.
        """
        self.provider = provider
        self.max_iterations = max_iterations

        # Initialize sub-agents
        self.planner = PlannerAgent(provider)
        self.generator = GeneratorAgent(provider)
        self.validator = ValidatorAgent(provider)
        self.reflector = ReflectorAgent(provider)

        # Build the workflow graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""

        # Define the state graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("planning", self._planning_node)
        workflow.add_node("generating", self._generating_node)
        workflow.add_node("validating", self._validating_node)
        workflow.add_node("reflecting", self._reflecting_node)

        # Set entry point
        workflow.set_entry_point("planning")

        # Add edges
        workflow.add_edge("planning", "generating")
        workflow.add_edge("generating", "validating")

        # Conditional edges from validating
        workflow.add_conditional_edges(
            "validating",
            self._should_continue,
            {
                "pass": END,
                "reflect": "reflecting",
                "max_iterations": END,
            },
        )

        # Conditional edges from reflecting
        workflow.add_conditional_edges(
            "reflecting",
            self._after_reflection,
            {
                "continue": "generating",
                "stop": END,
            },
        )

        return workflow.compile()

    async def _planning_node(self, state: AgentState) -> dict[str, Any]:
        """Planning phase - analyze prompt and create schema."""
        state.add_message("Starting planning phase...")

        result = await self.planner.plan(state.prompt, state.requested_rows)

        return {
            "schema": result.schema.model_dump(),
            "generation_strategy": result.generation_strategy,
            "messages": state.messages + [f"Plan created with {len(result.schema.columns)} columns"],
        }

    async def _generating_node(self, state: AgentState) -> dict[str, Any]:
        """Generation phase - create data based on plan."""
        state.add_message(f"Generating {state.requested_rows} rows...")

        # Reconstruct schema from dict
        schema = DataSchema(**state.schema)

        result = await self.generator.generate(
            schema=schema,
            strategy=state.generation_strategy,
            original_prompt=state.prompt,
            rows=state.requested_rows,
        )

        return {
            "data": result.rows,
            "messages": state.messages + [f"Generated {len(result.rows)} rows"],
        }

    async def _validating_node(self, state: AgentState) -> dict[str, Any]:
        """Validation phase - check data quality."""
        state.add_message("Validating generated data...")

        schema = DataSchema(**state.schema)

        result = await self.validator.validate(
            data=state.data,
            schema=schema,
            original_prompt=state.prompt,
        )

        return {
            "validation_result": result,
            "messages": state.messages + [
                f"Validation {'PASSED' if result.passed else 'FAILED'}: {len(result.issues)} issues"
            ],
        }

    async def _reflecting_node(self, state: AgentState) -> dict[str, Any]:
        """Reflection phase - analyze failures and propose fixes."""
        state.add_message(f"Reflecting on iteration {state.iteration + 1}...")

        result = await self.reflector.reflect(
            validation_result=state.validation_result,  # type: ignore
            original_prompt=state.prompt,
            iteration=state.iteration + 1,
            max_iterations=self.max_iterations,
        )

        return {
            "reflection_result": result,
            "iteration": state.iteration + 1,
            "messages": state.messages + [
                f"Reflection complete. Confidence: {result.confidence}/10. Continue: {result.should_continue}"
            ],
        }

    def _should_continue(self, state: AgentState) -> Literal["pass", "reflect", "max_iterations"]:
        """Determine next step after validation."""
        if state.validation_result and state.validation_result.passed:
            return "pass"

        if state.iteration >= self.max_iterations:
            return "max_iterations"

        return "reflect"

    def _after_reflection(self, state: AgentState) -> Literal["continue", "stop"]:
        """Determine next step after reflection."""
        if state.reflection_result and state.reflection_result.should_continue:
            if state.iteration < self.max_iterations:
                return "continue"

        return "stop"

    async def run(self, prompt: str, rows: int = 100) -> AgentState:
        """Run the complete data generation workflow.

        Args:
            prompt: The user's natural language request.
            rows: Number of rows to generate.

        Returns:
            The final AgentState with generated data.
        """
        # Reset reflector history
        self.reflector.reset()

        # Create initial state
        initial_state = AgentState(
            prompt=prompt,
            requested_rows=rows,
            max_iterations=self.max_iterations,
        )

        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)

        return AgentState(**final_state)
