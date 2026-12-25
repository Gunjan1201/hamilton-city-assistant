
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
    MemorySummarizer,
    SessionMemory,
    SessionMemoryManager,
)
from hamilton_assistant.trace_store import TraceStore
from hamilton_assistant.tracing import ContextTrace

from hamilton_assistant.retrieval.models import HybridRankedChunk


@dataclass
class ContextPipelineResult:
    """Contains assembled context, memory, and tracing information."""

    assembly: ContextAssembly
    session_memory: SessionMemory
    context_trace_id: str | None = None


class ContextPipeline:
    """Coordinates prompts, memory, context assembly, and tracing."""

    def __init__(
        self,
        environment: PromptEnvironment = "development",
        city_name: str = "Hamilton",
        budget: ContextBudget | None = None,
        max_recent_messages: int = 4,
        trace_store: TraceStore | None = None,
        memory_summarizer: MemorySummarizer | None = None,
    ):
        self.environment = environment
        self.city_name = city_name
        self.trace_store = trace_store
        self.memory_summarizer = memory_summarizer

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
        retrieved_chunks: list[HybridRankedChunk] ,
        existing_summary: str = "",
    ) -> ContextPipelineResult:
        """Prepare, assemble, and optionally trace one request."""

        # Load the environment-specific system prompt.
        system_prompt = self.prompt_registry.get_prompt(
            self.environment,
            city_name=self.city_name,
        )

        # Separate older messages from recent conversation history.
        session_memory = self.memory_manager.prepare(
            history=history,
            existing_summary=existing_summary,
        )

        # Compress older messages when a summarizer is configured.
        if (
            self.memory_summarizer is not None
            and session_memory.messages_to_summarize
        ):
            session_memory = self.memory_manager.compress(
                session_memory,
                self.memory_summarizer,
            )

        # Assemble context within the configured token budget.
        assembly = self.context_assembler.assemble(
            system_prompt=system_prompt,
            history=session_memory.recent_messages,
            retrieved_chunks=retrieved_chunks,
            question=question,
            memory_summary=session_memory.summary,
        )

        context_trace_id = None

        # Persist the exact assembled context when tracing is enabled.
        if self.trace_store is not None:
            context_trace = ContextTrace.create(assembly)
            self.trace_store.save_context(context_trace)
            context_trace_id = context_trace.trace_id

        return ContextPipelineResult(
            assembly=assembly,
            session_memory=session_memory,
            context_trace_id=context_trace_id,
        )
