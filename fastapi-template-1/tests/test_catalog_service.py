"""Tests for catalog loading, search, and recommendation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.catalog import CatalogService


CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "shl_product_catalog.json"


@pytest.fixture(scope="module")
def catalog_service() -> CatalogService:
    return CatalogService.from_json_file(CATALOG_PATH)


def test_loads_and_inspects_current_catalog(catalog_service: CatalogService) -> None:
    assessments = catalog_service.get_all_assessments()

    assert assessments
    assert catalog_service.structure.root_type == "list"
    assert catalog_service.structure.collection_path is None
    assert catalog_service.structure.record_count == len(assessments)
    assert {"name", "description", "keys"}.issubset(
        catalog_service.structure.fields
    )


def test_get_assessment_by_name_is_exact_and_case_insensitive(
    catalog_service: CatalogService,
) -> None:
    assessment = catalog_service.get_assessment_by_name("  microsoft 365 (new) ")

    assert assessment is not None
    assert assessment.name == "Microsoft 365 (New)"
    assert catalog_service.get_assessment_by_name("Microsoft 365") is None


def test_search_returns_only_catalog_assessments(
    catalog_service: CatalogService,
) -> None:
    all_entity_ids = {
        assessment.entity_id for assessment in catalog_service.get_all_assessments()
    }

    results = catalog_service.search("Microsoft 365")

    assert results
    assert results[0].name == "Microsoft 365 (New)"
    assert all(result.entity_id in all_entity_ids for result in results)


def test_recommend_uses_tfidf_and_honors_top_k(
    catalog_service: CatalogService,
) -> None:
    all_entity_ids = {
        assessment.entity_id for assessment in catalog_service.get_all_assessments()
    }

    results = catalog_service.recommend(
        "Java programming skills for a software developer", top_k=5
    )

    assert 0 < len(results) <= 5
    assert all(result.entity_id in all_entity_ids for result in results)
    assert catalog_service.recommend("", top_k=5) == []
    assert catalog_service.recommend("Java", top_k=0) == []


def test_nested_catalog_and_optional_search_fields(tmp_path: Path) -> None:
    catalog_path = tmp_path / "nested-catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "metadata": {"version": 1},
                "products": [
                    {
                        "name": "Python Knowledge Test",
                        "description": None,
                        "skills": ["Python"],
                        "categories": ["Programming"],
                        "test_type": "Knowledge",
                    },
                    {"name": "Minimal Assessment"},
                ],
            }
        ),
        encoding="utf-8",
    )

    service = CatalogService.from_json_file(catalog_path)
    minimal = service.get_assessment_by_name("Minimal Assessment")

    assert service.structure.collection_path == "products"
    assert minimal is not None
    assert minimal.description == ""
    assert minimal.languages == []
    assert service.search("python programming")[0].name == "Python Knowledge Test"
    assert service.recommend("python knowledge", top_k=1)[0].name == (
        "Python Knowledge Test"
    )


def test_fastapi_lifespan_loads_catalog_once(monkeypatch: pytest.MonkeyPatch) -> None:
    original_loader = CatalogService.from_json_file
    load_count = 0

    def counting_loader(path: str | Path) -> CatalogService:
        nonlocal load_count
        load_count += 1
        return original_loader(path)

    monkeypatch.setattr(
        CatalogService, "from_json_file", staticmethod(counting_loader)
    )

    with TestClient(app) as client:
        service_id = id(client.app.state.catalog_service)
        assert client.app.state.conversation_policy is not None
        client.get("/")
        assert id(client.app.state.catalog_service) == service_id

    assert load_count == 1
