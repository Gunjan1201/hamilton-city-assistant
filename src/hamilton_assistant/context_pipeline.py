
from dataclasses import dataclass

from hamilton_assistant.context import (
    ContextAssembler,
    ContextAssembly,
    ContextBudget,
)
from hamilton_assistant.prompts.registry import (
    PromptEnvironment,
    PromptRegistry,
)
from hamilton_assistant.session_memory import (
    SessionMemory,
    SessionMemoryManager,
)
from hamilton_assistant.trace_store import TraceStore
from hamilton_assistant.tracing import ContextTrace


@dataclass
class ContextPipelineResult:
    """Contains assembled context, memory, and tracing information."""

    assembly: ContextAssembly
    session_memory: SessionMemory
    context_trace_id: str | None = None


class ContextPipeline:
    """Coordinates prompt loading, memory, context assembly, and tracing."""

    def __init__(
        self,
        environment: PromptEnvironment = "development",
        city_name: str = "Hamilton",
        budget: ContextBudget | None = None,
        max_recent_messages: int = 6,
        trace_store: TraceStore | None = None,
    ):
        self.environment = environment
        self.city_name = city_name
        self.trace_store = trace_store

        self.prompt_registry = PromptRegistry()

        self.memory_manager = SessionMemoryManager(
            max_recent_messages=max_recent_messages
        )

        self.context_assembler = ContextAssembler(
            budget if budget is not None else ContextBudget()
        )

    def prepare(
        self,
        question: str,
        history: list[dict],
        retrieved_chunks: list[str],
        existing_summary: str = "",
    ) -> ContextPipelineResult:
        """Prepare and optionally trace the context for one request."""

        # Load the appropriate system prompt.
        system_prompt = self.prompt_registry.get_prompt(
            self.environment,
            city_name=self.city_name,
        )

        # Separate older conversation messages from recent messages.
        session_memory = self.memory_manager.prepare(
            history=history,
            existing_summary=existing_summary,
        )

        # Assemble everything within the configured token budget.
        assembly = self.context_assembler.assemble(
            system_prompt=system_prompt,
            history=session_memory.recent_messages,
            retrieved_chunks=retrieved_chunks,
            question=question,
            memory_summary=session_memory.summary,
        )

        context_trace_id = None

        # Save the completed context if tracing is enabled.
        if self.trace_store is not None:
            context_trace = ContextTrace.create(assembly)
            self.trace_store.save_context(context_trace)
            context_trace_id = context_trace.trace_id

        return ContextPipelineResult(
            assembly=assembly,
            session_memory=session_memory,
            context_trace_id=context_trace_id,
        )
