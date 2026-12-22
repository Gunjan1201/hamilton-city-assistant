
from __future__ import annotations

from hamilton_assistant.db.connection import get_connection
from hamilton_assistant.retrieval.hierarchical_models import (
    RetrievedParentSection,
)


class HierarchicalParentRepository:
    """Retrieve parent sections for matched hierarchical child chunks."""

    def __init__(self, tenant_id: str = "hamilton-city") -> None:
        if not isinstance(tenant_id, str):
            raise TypeError("tenant_id must be a string")
        if not tenant_id.strip():
            raise ValueError("tenant_id cannot be empty")

        self.tenant_id = tenant_id

    def get_by_child_ids(
        self,
        child_ids: list[int],
    ) -> dict[int, RetrievedParentSection]:
        """Return parent sections associated with the supplied child IDs."""

        if not isinstance(child_ids, list):
            raise TypeError("child_ids must be a list")

        for child_id in child_ids:
            if isinstance(child_id, bool) or not isinstance(child_id, int):
                raise TypeError("child IDs must be integers")
            if child_id <= 0:
                raise ValueError("child IDs must be positive")

        if len(child_ids) != len(set(child_ids)):
            raise ValueError("child_ids cannot contain duplicates")

        if not child_ids:
            return {}

        query = """
            SELECT
                parent.id,
                parent.source_document_id,
                parent.section_index,
                parent.heading,
                parent.heading_level,
                parent.heading_path,
                parent.content,
                parent.metadata,
                documents.source_url,
                documents.title,
                documents.source_metadata->>'category' AS category
            FROM document_child_chunks AS children
            JOIN document_parent_sections AS parent
                ON parent.id = children.parent_section_id
            JOIN source_documents AS documents
                ON documents.id = parent.source_document_id
            WHERE children.id = ANY(%s)
                AND documents.is_active = TRUE
        """

        with (
            get_connection(self.tenant_id) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(query, (child_ids,))
            rows = cursor.fetchall()

        sections: dict[int, RetrievedParentSection] = {}

        for row in rows:
            section = RetrievedParentSection(
                parent_section_id=row[0],
                source_document_id=row[1],
                section_index=row[2],
                heading=row[3],
                heading_level=row[4],
                heading_path=row[5],
                content=row[6],
                metadata=row[7] or {},
                source_url=row[8],
                title=row[9],
                category=row[10],
            )
            sections[section.parent_section_id] = section

        return sections
