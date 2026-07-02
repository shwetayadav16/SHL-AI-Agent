"""Models for records loaded from the SHL product catalog."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Assessment(BaseModel):
    """A normalized assessment record from the catalog.

    The known fields mirror the current catalog. Unknown fields are retained so
    that a future catalog export can add searchable metadata without requiring
    a model change.
    """

    model_config = ConfigDict(extra="allow", frozen=True, str_strip_whitespace=True)

    entity_id: str = ""
    name: str = ""
    link: str = ""
    scraped_at: datetime | None = None
    job_levels: list[str] = Field(default_factory=list)
    job_levels_raw: str = ""
    languages: list[str] = Field(default_factory=list)
    languages_raw: str = ""
    duration: str = ""
    duration_raw: str = ""
    status: str = ""
    remote: str = ""
    adaptive: str = ""
    description: str = ""
    keys: list[str] = Field(default_factory=list)

    @field_validator(
        "entity_id",
        "name",
        "link",
        "job_levels_raw",
        "languages_raw",
        "duration",
        "duration_raw",
        "status",
        "remote",
        "adaptive",
        "description",
        mode="before",
    )
    @classmethod
    def normalize_text(cls, value: Any) -> str:
        """Represent missing scalar metadata as an empty string."""

        return "" if value is None else str(value)

    @field_validator("scraped_at", mode="before")
    @classmethod
    def normalize_timestamp(cls, value: Any) -> Any:
        return None if value in (None, "") else value

    @field_validator("job_levels", "languages", "keys", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[str]:
        """Normalize absent or scalar list fields without losing their values."""

        if value in (None, ""):
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, Mapping):
            value = value.values()
        if isinstance(value, Iterable):
            return [str(item).strip() for item in value if item not in (None, "")]
        return [str(value).strip()]

    def searchable_values(self) -> tuple[str, ...]:
        """Return text from all supported search and recommendation fields."""

        field_names = (
            "name",
            "description",
            "skills",
            "skill",
            "categories",
            "category",
            "test_type",
            "test_types",
            "assessment_type",
            "assessment_types",
            "keys",
        )
        values: list[str] = []
        for field_name in field_names:
            values.extend(_flatten_text(getattr(self, field_name, None)))
        return tuple(value for value in values if value)


class CatalogStructure(BaseModel):
    """Description of the catalog shape detected while loading it."""

    model_config = ConfigDict(frozen=True)

    root_type: str
    collection_path: str | None = None
    record_count: int
    fields: tuple[str, ...]


def _flatten_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()]
    if isinstance(value, Mapping):
        flattened: list[str] = []
        for key, item in value.items():
            flattened.extend(_flatten_text(key))
            flattened.extend(_flatten_text(item))
        return flattened
    if isinstance(value, Iterable):
        flattened = []
        for item in value:
            flattened.extend(_flatten_text(item))
        return flattened
    return [str(value).strip()]
