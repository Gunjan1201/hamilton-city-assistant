
import re
from dataclasses import dataclass, replace
from typing import Iterable

from hamilton_assistant.retrieval.models import HybridRankedChunk


_STOP_WORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are",
    "as", "at", "be", "before", "but", "by", "can", "could", "do",
    "does", "for", "from", "how", "i", "if", "in", "into", "is",
    "it", "me", "my", "of", "on", "or", "our", "please", "should",
    "that", "the", "their", "them", "there", "these", "this", "to",
    "what", "when", "where", "which", "who", "why", "will", "with",
    "would", "you", "your",
}


@dataclass(frozen=True, slots=True)
class EvidenceSelection:
    """Selected evidence and diagnostics from the selection stage."""

    results: list[HybridRankedChunk]
    estimated_tokens: int
    query_terms: tuple[str, ...]
    covered_query_terms: tuple[str, ...]
    duplicate_count: int
    token_budget_skips: int
    limit_skips: int


def _terms(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOP_WORDS
    }


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    """Return consecutive word sequences for redundancy comparison."""
    tokens = _word_tokens(text)

    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()

    return {
        tuple(tokens[index:index + size])
        for index in range(len(tokens) - size + 1)
    }


def _estimated_tokens(text: str) -> int:
    """Use the project's existing whitespace-based token estimate."""
    return len(text.split())


def _similarity(
    left: set[tuple[str, ...]],
    right: set[tuple[str, ...]],
) -> float:
    """Calculate Jaccard similarity between word-shingle sets."""
    if not left or not right:
        return 0.0

    union = left | right
    return len(left & right) / len(union) if union else 0.0


class EvidenceSelector:
    """Select a compact, relevant, non-redundant evidence set."""

    DEFAULT_LIMIT = 5
    DEFAULT_TOKEN_BUDGET = 2500
    REDUNDANCY_THRESHOLD = 0.90

    def __init__(
        self,
        limit: int = DEFAULT_LIMIT,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
    ) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Evidence limit must be an integer.")
        if limit <= 0:
            raise ValueError("Evidence limit must be positive.")

        if not isinstance(token_budget, int) or isinstance(token_budget, bool):
            raise TypeError("Evidence token budget must be an integer.")
        if token_budget <= 0:
            raise ValueError("Evidence token budget must be positive.")

        self.limit = limit
        self.token_budget = token_budget

    def select(
        self,
        query: str,
        candidates: Iterable[HybridRankedChunk],
        limit: int | None = None,
    ) -> EvidenceSelection:
        if limit is None:
            limit = self.limit

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("Evidence limit must be an integer.")
        if not 1 <= limit <= self.limit:
            raise ValueError("Requested evidence limit exceeds selector limit.")

        candidate_list = list(candidates)
        query_terms = _terms(query)

        candidate_terms = {
            candidate.chunk.chunk_id: _terms(candidate.chunk.content)
            for candidate in candidate_list
        }

        candidate_shingles = {
            candidate.chunk.chunk_id: _shingles(candidate.chunk.content)
            for candidate in candidate_list
        }

        remaining = list(candidate_list)
        selected: list[HybridRankedChunk] = []
        selected_terms: set[str] = set()
        selected_shingles: list[set[tuple[str, ...]]] = []

        estimated_tokens = 0
        duplicate_count = 0
        token_budget_skips = 0

        while remaining and len(selected) < limit:
            best_candidate = None
            best_utility = float("-inf")

            for candidate in remaining:
                terms = candidate_terms[candidate.chunk.chunk_id]
                uncovered = query_terms - selected_terms

                coverage_gain = (
                    len(terms & uncovered) / len(uncovered)
                    if uncovered
                    else 0.0
                )

                # Candidate rank reflects reranked order when enabled,
                # or RRF order when reranking is disabled.
                relevance = 1.0 / candidate.rank

                # Balance relevance with the candidate's contribution
                # to query terms that are not yet represented.
                utility = (0.25 * relevance) + (0.75 * coverage_gain)

                if utility > best_utility:
                    best_utility = utility
                    best_candidate = candidate

            if best_candidate is None:
                break

            remaining.remove(best_candidate)

            content = best_candidate.chunk.content
            content_tokens = _estimated_tokens(content)

            if estimated_tokens + content_tokens > self.token_budget:
                token_budget_skips += 1
                continue

            shingles = candidate_shingles[best_candidate.chunk.chunk_id]

            if any(
                _similarity(shingles, existing) >= self.REDUNDANCY_THRESHOLD
                for existing in selected_shingles
            ):
                duplicate_count += 1
                continue

            selected.append(best_candidate)
            selected_shingles.append(shingles)
            selected_terms.update(
                candidate_terms[best_candidate.chunk.chunk_id]
            )
            estimated_tokens += content_tokens

        # Candidates remaining after reaching the requested result count
        # were not examined by the selector.
        limit_skips = len(remaining)

        ranked_results = [
            replace(candidate, final_selection_rank=index)
            for index, candidate in enumerate(selected, start=1)
        ]

        return EvidenceSelection(
            results=ranked_results,
            estimated_tokens=estimated_tokens,
            query_terms=tuple(sorted(query_terms)),
            covered_query_terms=tuple(sorted(selected_terms & query_terms)),
            duplicate_count=duplicate_count,
            token_budget_skips=token_budget_skips,
            limit_skips=limit_skips,
        )
