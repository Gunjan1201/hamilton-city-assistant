
from typing import Literal

from pydantic import BaseModel, Field


class CityQuestion(BaseModel):
    category: Literal[
        "building_permits",
        "waste_collection",
        "property_taxes",
        "other",
    ]

    requires_official_source: bool = Field(strict=True)

    explanation: str = Field(
        description="Briefly explain why the question belongs to this category."
    )
