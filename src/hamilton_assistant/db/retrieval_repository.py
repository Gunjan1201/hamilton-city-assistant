from collections.abc import Iterable
from uuid import UUID

from psycopg.types.json import Jsonb

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.models import RetrievalOutcome


class RetrievalRepository:
    """Persists retrieval-stage telemetry for a single interaction."""

    @staticmethod
    def _parse_uuid(value: str, label: str) -> UUID:
        try:
            return UUID(str(value))
        except ValueError, TypeError, AttributeError:
            raise ValueError(f"Invalid {label} ID.") from None

    @staticmethod
    def _filters_payload(outcome: RetrievalOutcome) -> dict:
        filters = outcome.filters

        payload = (
            {
                "categories": list(filters.categories),
                "source_urls": list(filters.source_urls),
            }
            if filters is not None
            else {}
        )

        payload["candidate_limits"] = {
            "semantic": outcome.semantic_candidate_limit,
            "keyword": outcome.keyword_candidate_limit,
            "fusion": outcome.candidate_limit,
            "final": outcome.final_limit,
        }

        payload["reranking"] = {
            "model": getattr(outcome, "reranking_model", None),
            "status": getattr(outcome, "reranking_status", "disabled"),
            "latency_ms": getattr(outcome, "reranking_latency_ms", 0),
            "total_tokens": getattr(outcome, "reranking_tokens", 0),
            "scores": getattr(outcome, "reranking_scores", []),
        }

        payload["evidence_selection"] = {
            "token_budget": outcome.evidence_token_budget,
            "estimated_tokens_used": outcome.evidence_tokens_used,
            **outcome.evidence_selection,
        }

        query_retrievals = getattr(outcome, "query_retrievals", [])

        payload["multi_query"] = {
            "enabled": len(query_retrievals) > 1,
            "query_count": len(query_retrievals),
            "queries": query_retrievals,
        }

        return payload

    @staticmethod
    def _result_row(
        *,
        chunk_id: int,
        stage: str,
        rank: int,
        score: float | None,
        score_type: str,
        source_url: str | None,
        source_title: str | None,
    ) -> tuple:
        return (
            chunk_id,
            stage,
            rank,
            score,
            score_type,
            source_url,
            source_title,
        )

    @staticmethod
    def _query_result_rows(
        query_retrievals: list[dict],
    ) -> list[tuple]:
        """Build ordered per-query semantic and keyword chunk ID arrays."""

        rows = []

        for query in query_retrievals:
            semantic_chunk_ids = [
                result["chunk_id"] for result in query.get("semantic_results", [])
            ]
            keyword_chunk_ids = [
                result["chunk_id"] for result in query.get("keyword_results", [])
            ]

            rows.append(
                (
                    query["query_index"],
                    query["query_type"],
                    semantic_chunk_ids,
                    keyword_chunk_ids,
                )
            )

        return rows

    @staticmethod
    def _reranked_chunk_ids(outcome: RetrievalOutcome) -> list[int]:
        """Return the complete Voyage ranking, or an empty list if unavailable."""

        if getattr(outcome, "reranking_status", "disabled") != "success":
            return []

        scores = getattr(outcome, "reranking_scores", [])

        return [
            record["chunk_id"]
            for record in sorted(scores, key=lambda record: record["rank"])
        ]

    def record_retrieval_run(
        self,
        interaction_id: str,
        outcome: RetrievalOutcome,
        included_chunk_ids: Iterable[int] = (),
        dropped_chunk_ids: Iterable[int] = (),
        tenant_id: str = "hamilton-city",
    ) -> str:
        """Persist one retrieval run and its stage-level chunk rankings."""

        parsed_interaction_id = self._parse_uuid(interaction_id, "interaction")

        included_chunk_ids = list(included_chunk_ids)
        dropped_chunk_ids = list(dropped_chunk_ids)

        semantic_results = outcome.semantic_results
        keyword_results = outcome.keyword_results
        fused_results = outcome.fused_results

        reranking_status = getattr(outcome, "reranking_status", "disabled")
        selected_results = getattr(outcome, "selected_results", None)

        # Preserve compatibility with outcomes created before reranking.
        # When reranking is disabled or falls back, RRF remains authoritative.
        if (
            not selected_results
            and reranking_status != "success"
            or selected_results is None
        ):
            selected_results = fused_results[: outcome.final_limit]

        result_rows: list[tuple] = []

        for result in semantic_results:
            chunk = result.chunk
            result_rows.append(
                self._result_row(
                    chunk_id=chunk.chunk_id,
                    stage="semantic",
                    rank=result.rank,
                    score=result.score,
                    score_type="cosine_distance",
                    source_url=chunk.source_url,
                    source_title=chunk.title,
                )
            )

        for result in keyword_results:
            chunk = result.chunk
            result_rows.append(
                self._result_row(
                    chunk_id=chunk.chunk_id,
                    stage="keyword",
                    rank=result.rank,
                    score=result.score,
                    score_type="ts_rank_cd",
                    source_url=chunk.source_url,
                    source_title=chunk.title,
                )
            )

        # Keep the complete RRF candidate list for comparison.
        for result in fused_results:
            chunk = result.chunk
            result_rows.append(
                self._result_row(
                    chunk_id=chunk.chunk_id,
                    stage="fused",
                    rank=result.rank,
                    score=result.score,
                    score_type="rrf",
                    source_url=chunk.source_url,
                    source_title=chunk.title,
                )
            )

        # Selected ranks represent the actual final order used by the LLM.
        # Migration 008 does not support a Voyage score_type, so Voyage
        # relevance scores are preserved in the reranking JSONB metadata.
        reranked_successfully = reranking_status == "success"

        for rank, result in enumerate(selected_results, start=1):
            chunk = result.chunk

            result_rows.append(
                self._result_row(
                    chunk_id=chunk.chunk_id,
                    stage="selected",
                    rank=rank,
                    score=None if reranked_successfully else result.score,
                    score_type="none" if reranked_successfully else "rrf",
                    source_url=chunk.source_url,
                    source_title=chunk.title,
                )
            )

        chunks_by_id = {
            result.chunk.chunk_id: result.chunk
            for result in (
                list(semantic_results)
                + list(keyword_results)
                + list(fused_results)
                + list(selected_results)
            )
        }

        for stage, chunk_ids in (
            ("context_included", included_chunk_ids),
            ("context_dropped", dropped_chunk_ids),
        ):
            for rank, chunk_id in enumerate(chunk_ids, start=1):
                chunk = chunks_by_id.get(chunk_id)

                result_rows.append(
                    self._result_row(
                        chunk_id=chunk_id,
                        stage=stage,
                        rank=rank,
                        score=None,
                        score_type="none",
                        source_url=chunk.source_url if chunk else None,
                        source_title=chunk.title if chunk else None,
                    )
                )

        legacy_insert_sql = """
            INSERT INTO retrieval_results (
                tenant_id,
                retrieval_run_id,
                chunk_id,
                stage,
                rank,
                score,
                score_type,
                source_url,
                source_title
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        query_insert_sql = """
            INSERT INTO query_retrieval_results (
                tenant_id,
                retrieval_run_id,
                query_index,
                query_type,
                semantic_chunk_ids,
                keyword_chunk_ids
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """

        run_results_insert_sql = """
            INSERT INTO retrieval_run_results (
                tenant_id,
                retrieval_run_id,
                fused_chunk_ids,
                reranked_chunk_ids,
                selected_chunk_ids,
                context_chunk_ids,
                dropped_chunk_ids
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """

        query_retrievals = getattr(outcome, "query_retrievals", [])
        query_rows = self._query_result_rows(query_retrievals)

        fused_chunk_ids = [result.chunk.chunk_id for result in fused_results]
        reranked_chunk_ids = self._reranked_chunk_ids(outcome)
        selected_chunk_ids = [result.chunk.chunk_id for result in selected_results]

        with get_connection(tenant_id) as connection:
            run_row = connection.execute(
                """
                INSERT INTO retrieval_runs (
                    tenant_id,
                    interaction_id,
                    retrieval_method,
                    embedding_model,
                    candidate_limit,
                    final_limit,
                    semantic_count,
                    keyword_count,
                    fused_count,
                    selected_count,
                    latency_ms,
                    filters
                )
                VALUES (
                    %s, %s, 'hybrid', %s, %s, %s,
                    %s, %s, %s, %s, %s, %s
                )
                RETURNING id
                """,
                (
                    tenant_id,
                    parsed_interaction_id,
                    outcome.embedding_model,
                    outcome.candidate_limit,
                    outcome.final_limit,
                    len(semantic_results),
                    len(keyword_results),
                    len(fused_results),
                    len(selected_results),
                    outcome.latency_ms,
                    Jsonb(self._filters_payload(outcome)),
                ),
            ).fetchone()

            retrieval_run_id = run_row[0]

            # Preserve the existing legacy stage-level records.
            if result_rows:
                rows = [(tenant_id, retrieval_run_id, *row) for row in result_rows]

                if hasattr(connection, "cursor"):
                    with connection.cursor() as cursor:
                        cursor.executemany(legacy_insert_sql, rows)
                else:
                    connection.executemany(legacy_insert_sql, rows)

            # Persist one record for each executed query.
            if query_rows:
                rows = [(tenant_id, retrieval_run_id, *row) for row in query_rows]

                if hasattr(connection, "cursor"):
                    with connection.cursor() as cursor:
                        cursor.executemany(query_insert_sql, rows)
                else:
                    connection.executemany(query_insert_sql, rows)

            # Persist the complete ordered stage arrays for this run.
            connection.execute(
                run_results_insert_sql,
                (
                    tenant_id,
                    retrieval_run_id,
                    fused_chunk_ids,
                    reranked_chunk_ids,
                    selected_chunk_ids,
                    included_chunk_ids,
                    dropped_chunk_ids,
                ),
            )

        return str(retrieval_run_id)
