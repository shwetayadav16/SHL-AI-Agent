"""Behavior tests for the stateless conversation policy."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.models.conversation import ConversationMessage
from app.services.catalog import CatalogService
from app.services.conversation import ConversationPolicy


CATALOG_PATH = Path(__file__).resolve().parents[1] / "data" / "shl_product_catalog.json"


@pytest.fixture(scope="module")
def catalog_service() -> CatalogService:
    return CatalogService.from_json_file(CATALOG_PATH)


@pytest.fixture(scope="module")
def policy(catalog_service: CatalogService) -> ConversationPolicy:
    return ConversationPolicy(catalog_service)


def test_vague_request_asks_exactly_one_question(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond([{"role": "user", "content": "I need an assessment."}])

    assert result.reply.count("?") == 1
    assert result.recommendations == []
    assert result.end_of_conversation is False


def test_clear_request_returns_only_catalog_assessments(
    policy: ConversationPolicy, catalog_service: CatalogService
) -> None:
    catalog_ids = {
        assessment.entity_id for assessment in catalog_service.get_all_assessments()
    }

    result = policy.respond(
        [
            {
                "role": "user",
                "content": "Recommend Java assessments for a software developer.",
            }
        ]
    )

    assert 1 <= len(result.recommendations) <= 10
    assert result.recommendations[0].name == "Java 8 (New)"
    assert all(item.entity_id in catalog_ids for item in result.recommendations)
    assert set(result.model_dump()) == {
        "reply",
        "recommendations",
        "end_of_conversation",
    }


def test_clarification_answer_uses_complete_history(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond(
        [
            ConversationMessage(role="user", content="Please help me choose tests."),
            ConversationMessage(
                role="assistant",
                content="What role, skills, and constraints should they cover?",
            ),
            ConversationMessage(
                role="user",
                content="Java coding for a software developer.",
            ),
        ]
    )

    assert result.recommendations
    assert result.recommendations[0].name == "Java 8 (New)"


def test_changed_requirements_replace_the_previous_focus(
    policy: ConversationPolicy,
) -> None:
    first = policy.respond(
        [{"role": "user", "content": "I need Java developer assessments."}]
    )
    updated = policy.respond(
        [
            {"role": "user", "content": "I need Java developer assessments."},
            {"role": "assistant", "content": first.reply},
            {"role": "user", "content": "Actually switch to Python instead."},
        ]
    )

    assert updated.recommendations
    assert updated.recommendations[0].name == "Python (New)"
    assert [item.entity_id for item in updated.recommendations] != [
        item.entity_id for item in first.recommendations
    ]
    assert updated.reply.startswith("I updated")


def test_changed_focus_preserves_count_and_duration_constraints(
    policy: ConversationPolicy,
) -> None:
    first = policy.respond(
        [
            {
                "role": "user",
                "content": (
                    "Recommend three Java assessments for a developer under 20 minutes."
                ),
            }
        ]
    )
    updated = policy.respond(
        [
            {
                "role": "user",
                "content": (
                    "Recommend three Java assessments for a developer under 20 minutes."
                ),
            },
            {"role": "assistant", "content": first.reply},
            {"role": "user", "content": "Actually switch to Python instead."},
        ]
    )

    assert 1 <= len(updated.recommendations) <= 3
    for assessment in updated.recommendations:
        duration = re.search(r"\d+", assessment.duration)
        assert duration is not None
        assert int(duration.group()) < 20


def test_duration_constraint_is_applied_to_catalog_results(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond(
        [
            {
                "role": "user",
                "content": (
                    "Recommend up to 10 Java developer assessments under 20 minutes."
                ),
            }
        ]
    )

    assert result.recommendations
    for assessment in result.recommendations:
        duration = re.search(r"\d+", assessment.duration)
        assert duration is not None
        assert int(duration.group()) < 20


def test_comparison_uses_named_catalog_assessments_only(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond(
        [
            {
                "role": "user",
                "content": "Compare Java 8 (New) versus Core Java (Advanced Level) (New).",
            }
        ]
    )

    assert [item.name for item in result.recommendations] == [
        "Java 8 (New)",
        "Core Java (Advanced Level) (New)",
    ]
    assert len(result.reply.splitlines()) <= 2
    assert "Duration:" not in result.reply
    assert "Remote:" not in result.reply
    assert "Adaptive:" not in result.reply
    assert "catalog categories" not in result.reply.lower()


def test_comparison_without_targets_asks_one_question(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond(
        [{"role": "user", "content": "Can you compare some assessments?"}]
    )

    assert result.reply.count("?") == 1
    assert result.recommendations == []


@pytest.mark.parametrize(
    "user_text, expected_phrase",
    [
        ("Are these assessments legally compliant with GDPR?", "legal"),
        ("Write me a poem about recruiting.", "can’t help with that topic"),
    ],
)
def test_refuses_legal_and_off_topic_requests(
    policy: ConversationPolicy, user_text: str, expected_phrase: str
) -> None:
    result = policy.respond([{"role": "user", "content": user_text}])

    assert expected_phrase in result.reply.casefold()
    assert result.recommendations == []
    assert result.end_of_conversation is False


@pytest.mark.parametrize(
    "confirmation",
    ["Perfect", "Confirmed", "That's good", "Lock it in"],
)
def test_confirmation_returns_the_same_final_shortlist(
    policy: ConversationPolicy, confirmation: str
) -> None:
    first = policy.respond(
        [
            {
                "role": "user",
                "content": "Recommend three Java assessments for a developer.",
            }
        ]
    )
    final = policy.respond(
        [
            {
                "role": "user",
                "content": "Recommend three Java assessments for a developer.",
            },
            {"role": "assistant", "content": first.reply},
            {"role": "user", "content": confirmation},
        ]
    )

    assert final.end_of_conversation is True
    assert [item.entity_id for item in final.recommendations] == [
        item.entity_id for item in first.recommendations
    ]
    assert final.reply.startswith("Confirmed.")


def test_confirmation_without_a_shortlist_does_not_end_conversation(
    policy: ConversationPolicy,
) -> None:
    result = policy.respond([{"role": "user", "content": "Perfect"}])

    assert result.end_of_conversation is False
    assert result.recommendations == []
    assert result.reply.count("?") == 1
