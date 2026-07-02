"""Loading, searching, and recommendation logic for the SHL catalog."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models.catalog import Assessment, CatalogStructure


class CatalogLoadError(RuntimeError):
    """Raised when the catalog cannot be read or validated."""


class CatalogService:
    """Read-only access to the assessment catalog.

    Construct this service once during application startup. The TF-IDF index is
    built at the same time and reused by every request handled by that process.
    """

    def __init__(
        self,
        assessments: list[Assessment],
        structure: CatalogStructure,
        source_path: Path,
    ) -> None:
        self._assessments = tuple(assessments)
        self._structure = structure
        self._source_path = source_path
        self._name_index = {
            assessment.name.casefold(): assessment
            for assessment in self._assessments
            if assessment.name
        }
        self._search_documents = tuple(
            " ".join(assessment.searchable_values())
            for assessment in self._assessments
        )
        self._normalized_documents = tuple(
            _normalize_for_search(document) for document in self._search_documents
        )

        self._vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any | None = None
        if any(document.strip() for document in self._search_documents):
            vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                stop_words="english",
                strip_accents="unicode",
                sublinear_tf=True,
            )
            try:
                self._tfidf_matrix = vectorizer.fit_transform(self._search_documents)
                self._vectorizer = vectorizer
            except ValueError as exc:
                if "empty vocabulary" not in str(exc).lower():
                    raise

    @classmethod
    def from_json_file(cls, path: str | Path) -> CatalogService:
        """Read and validate a catalog file exactly once."""

        source_path = Path(path).resolve()
        try:
            with source_path.open("r", encoding="utf-8") as catalog_file:
                payload = json.load(catalog_file)
        except FileNotFoundError as exc:
            raise CatalogLoadError(f"Catalog file not found: {source_path}") from exc
        except OSError as exc:
            raise CatalogLoadError(f"Unable to read catalog: {source_path}") from exc
        except json.JSONDecodeError as exc:
            raise CatalogLoadError(
                f"Invalid catalog JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc

        records, root_type, collection_path = _inspect_catalog(payload)
        fields = tuple(sorted({str(key) for record in records for key in record}))
        structure = CatalogStructure(
            root_type=root_type,
            collection_path=collection_path,
            record_count=len(records),
            fields=fields,
        )

        assessments: list[Assessment] = []
        for index, record in enumerate(records):
            try:
                assessments.append(Assessment.model_validate(record))
            except ValidationError as exc:
                raise CatalogLoadError(
                    f"Invalid assessment record at index {index}: {exc}"
                ) from exc

        return cls(assessments, structure, source_path)

    @property
    def structure(self) -> CatalogStructure:
        return self._structure

    @property
    def source_path(self) -> Path:
        return self._source_path

    def get_all_assessments(self) -> list[Assessment]:
        """Return all catalog records in their original order."""

        return list(self._assessments)

    def get_assessment_by_name(self, name: str) -> Assessment | None:
        """Return an assessment by exact name, ignoring case and outer spaces."""

        if not isinstance(name, str) or not name.strip():
            return None
        return self._name_index.get(name.strip().casefold())

    def search(self, query: str) -> list[Assessment]:
        """Perform a case-insensitive lexical search over catalog metadata."""

        if not isinstance(query, str):
            return []
        normalized_query = _normalize_for_search(query)
        if not normalized_query:
            return []

        query_tokens = set(normalized_query.split())
        matches: list[tuple[int, int, Assessment]] = []
        for index, (assessment, document) in enumerate(
            zip(self._assessments, self._normalized_documents, strict=True)
        ):
            document_tokens = set(document.split())
            phrase_match = normalized_query in document
            token_match = query_tokens.issubset(document_tokens)
            if not phrase_match and not token_match:
                continue

            normalized_name = _normalize_for_search(assessment.name)
            if normalized_name == normalized_query:
                rank = 0
            elif normalized_query in normalized_name:
                rank = 1
            elif phrase_match:
                rank = 2
            else:
                rank = 3
            matches.append((rank, index, assessment))

        matches.sort(key=lambda match: (match[0], match[1]))
        return [assessment for _, _, assessment in matches]

    def recommend(self, query: str, top_k: int = 10) -> list[Assessment]:
        """Rank relevant catalog assessments using TF-IDF cosine similarity."""

        if not isinstance(query, str) or not query.strip() or top_k <= 0:
            return []
        if self._vectorizer is None or self._tfidf_matrix is None:
            return []

        query_vector = self._vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self._tfidf_matrix).ravel()
        ranked_indices = sorted(
            (index for index, score in enumerate(similarities) if score > 0),
            key=lambda index: (-similarities[index], index),
        )
        return [self._assessments[index] for index in ranked_indices[:top_k]]


def _inspect_catalog(payload: Any) -> tuple[list[Mapping[str, Any]], str, str | None]:
    """Locate assessment records without assuming a fixed top-level wrapper."""

    root_type = type(payload).__name__
    if isinstance(payload, list):
        return _validate_record_collection(payload), root_type, None

    if not isinstance(payload, Mapping):
        raise CatalogLoadError(
            "Catalog root must be a list or an object containing a list of records"
        )

    if _looks_like_assessment(payload):
        return [payload], root_type, None

    candidates: list[tuple[str, list[Any]]] = []
    _collect_record_collections(payload, path="", depth=0, candidates=candidates)
    if not candidates:
        raise CatalogLoadError("No assessment record collection found in catalog")

    collection_path, collection = max(candidates, key=lambda item: len(item[1]))
    return _validate_record_collection(collection), root_type, collection_path


def _collect_record_collections(
    value: Mapping[str, Any],
    path: str,
    depth: int,
    candidates: list[tuple[str, list[Any]]],
) -> None:
    if depth > 2:
        return
    for key, child in value.items():
        child_path = f"{path}.{key}" if path else str(key)
        if isinstance(child, list) and (
            not child or all(isinstance(item, Mapping) for item in child)
        ):
            candidates.append((child_path, child))
        elif isinstance(child, Mapping):
            _collect_record_collections(child, child_path, depth + 1, candidates)


def _validate_record_collection(records: list[Any]) -> list[Mapping[str, Any]]:
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise CatalogLoadError(
                f"Catalog record at index {index} must be a JSON object"
            )
    return records


def _looks_like_assessment(value: Mapping[str, Any]) -> bool:
    return "name" in value and any(
        field in value for field in ("description", "link", "entity_id")
    )


def _normalize_for_search(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).casefold()
    return " ".join(re.findall(r"\w+", normalized))
