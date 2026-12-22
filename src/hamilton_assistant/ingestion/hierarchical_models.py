from dataclasses import dataclass, field


class HierarchicalExtractionError(ValueError):
    """Raised when hierarchical document extraction fails."""


class HierarchicalChunkingError(ValueError):
    """Raised when hierarchical chunking settings are invalid."""


@dataclass(frozen=True, slots=True)
class ParentSection:
    """A logical section of a source document."""

    section_index: int
    heading: str
    heading_level: int
    heading_path: tuple[str, ...]
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChildChunk:
    """A searchable child chunk belonging to a parent section."""

    child_index: int
    content: str
    start_char: int
    end_char: int
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HierarchicalDocument:
    """A source document represented as parent sections and child chunks."""

    title: str
    sections: tuple[ParentSection, ...]
    metadata: dict[str, str] = field(default_factory=dict)
