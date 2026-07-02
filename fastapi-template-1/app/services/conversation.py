"""Deterministic conversation policy for SHL assessment recommendations."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from app.models.catalog import Assessment
from app.models.conversation import ConversationMessage, ConversationResult
from app.services.catalog import CatalogService


_GENERIC_REQUEST_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "assessment",
        "assessments",
        "candidate",
        "candidates",
        "choose",
        "find",
        "for",
        "give",
        "help",
        "hi",
        "hello",
        "hire",
        "hiring",
        "i",
        "job",
        "looking",
        "me",
        "need",
        "option",
        "options",
        "please",
        "recommend",
        "recommendation",
        "recommendations",
        "role",
        "some",
        "test",
        "tests",
        "the",
        "to",
        "want",
    }
)
_CONSTRAINT_WORDS = frozenset(
    {
        "adaptive",
        "at",
        "below",
        "director",
        "entry",
        "executive",
        "graduate",
        "international",
        "language",
        "languages",
        "less",
        "level",
        "longer",
        "manager",
        "max",
        "maximum",
        "mid",
        "min",
        "minimum",
        "minute",
        "minutes",
        "more",
        "non",
        "remote",
        "short",
        "shorter",
        "supervisor",
        "than",
        "under",
        "untimed",
        "up",
        "within",
    }
)
_CHANGE_MARKERS = (
    "actually",
    "instead",
    "switch",
    "change",
    "replace",
    "rather than",
    "focus on",
    "remove",
    "exclude",
    "shorter",
    "longer",
    "make them",
    "make it",
)
_ADDITIVE_MARKERS = ("also", "add", "include", "as well", "too")
_CONFIRMATION_PHRASES = (
    "perfect",
    "confirmed",
    "that s good",
    "thats good",
    "looks good",
    "these work",
    "those work",
    "lock it in",
    "finalize it",
    "finalise it",
)
_LEGAL_PATTERN = re.compile(
    r"\b(?:law|laws|lawyer|legal|legally|regulation|regulatory|compliance|"
    r"gdpr|eeoc|litigation|discrimination|data protection)\b",
    re.IGNORECASE,
)
_OFF_TOPIC_PATTERN = re.compile(
    r"\b(?:weather|recipe|joke|poem|football|cricket|sports score|stock price|"
    r"movie|music|travel itinerary|medical advice|diagnose|diagnosis|election|"
    r"president|latest news|write (?:me )?code|write (?:me )?a program)\b",
    re.IGNORECASE,
)
_COMPARISON_PATTERN = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|difference|differences|between)\b",
    re.IGNORECASE,
)
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_ORDINALS = {
    "first": 0,
    "second": 1,
    "third": 2,
    "fourth": 3,
    "fifth": 4,
    "sixth": 5,
    "seventh": 6,
    "eighth": 7,
    "ninth": 8,
    "tenth": 9,
}


class ConversationPolicy:
    """Apply conversation behavior using only history and catalog data.

    The class stores no conversation state. A caller must pass the complete
    history to :meth:`respond` on every turn.
    """

    def __init__(self, catalog_service: CatalogService, default_top_k: int = 5) -> None:
        if not 1 <= default_top_k <= 10:
            raise ValueError("default_top_k must be between 1 and 10")

        self._catalog = catalog_service
        self._default_top_k = default_top_k
        self._assessments = tuple(catalog_service.get_all_assessments())
        self._job_levels = tuple(
            sorted(
                {
                    job_level
                    for assessment in self._assessments
                    for job_level in assessment.job_levels
                    if job_level
                },
                key=len,
                reverse=True,
            )
        )
        self._languages = tuple(
            sorted(
                {
                    language
                    for assessment in self._assessments
                    for language in assessment.languages
                    if language
                },
                key=len,
                reverse=True,
            )
        )

    def respond(
        self,
        messages: Sequence[ConversationMessage | Mapping[str, Any]],
    ) -> ConversationResult:
        """Produce a reply from the complete conversation history."""

        history = tuple(_coerce_message(message) for message in messages)
        latest_user_index = _latest_user_message_index(history)
        if latest_user_index is None:
            return _clarification_result()

        latest_user_text = history[latest_user_index].content
        previous_history = history[:latest_user_index]

        if _LEGAL_PATTERN.search(latest_user_text):
            return ConversationResult(
                reply=(
                    "I can’t provide legal or regulatory advice. I can only help "
                    "select and compare SHL assessments using the product catalog."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        if _OFF_TOPIC_PATTERN.search(latest_user_text):
            return ConversationResult(
                reply=(
                    "I can’t help with that topic. I can help select or compare "
                    "SHL assessments for a role, skill set, or hiring need."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        previous_shortlist = self._latest_shortlist(previous_history)

        if _is_confirmation(latest_user_text):
            final_recommendations = previous_shortlist
            if not final_recommendations:
                earlier_users = [
                    message
                    for message in previous_history
                    if message.role == "user"
                ]
                final_recommendations = self._recommend_from_messages(earlier_users)

            if final_recommendations:
                return ConversationResult(
                    reply=self._format_recommendations(
                        "Confirmed. Your final SHL assessment shortlist is:",
                        final_recommendations,
                    ),
                    recommendations=final_recommendations,
                    end_of_conversation=True,
                )
            return _clarification_result()

        if _COMPARISON_PATTERN.search(latest_user_text):
            comparison_targets = self._comparison_targets(
                latest_user_text, previous_shortlist
            )
            if len(comparison_targets) < 2:
                return ConversationResult(
                    reply="Which SHL assessments would you like me to compare?",
                    recommendations=[],
                    end_of_conversation=False,
                )
            return ConversationResult(
                reply=self._format_comparison(comparison_targets),
                recommendations=comparison_targets,
                end_of_conversation=False,
            )

        user_messages = [message for message in history if message.role == "user"]
        requirements = _effective_requirements(user_messages)
        if _is_vague(requirements):
            return _clarification_result()

        requested_count = _requested_recommendation_count(
            requirements, self._default_top_k
        )
        recommendations = self._recommend(requirements, requested_count)
        if not recommendations:
            return ConversationResult(
                reply=(
                    "I couldn’t find a catalog match with those constraints; which "
                    "role, skill, or constraint should I adjust?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        heading = (
            "I updated the shortlist to these options:"
            if _is_requirement_change(latest_user_text)
            else "Here are a few strong matches for you:"
        )
        return ConversationResult(
            reply=self._format_recommendations(heading, recommendations),
            recommendations=recommendations,
            end_of_conversation=False,
        )

    def _recommend_from_messages(
        self, messages: Sequence[ConversationMessage]
    ) -> list[Assessment]:
        requirements = _effective_requirements(messages)
        if _is_vague(requirements):
            return []
        count = _requested_recommendation_count(requirements, self._default_top_k)
        return self._recommend(requirements, count)

    def _recommend(self, requirements: str, top_k: int) -> list[Assessment]:
        candidate_limit = max(len(self._assessments), top_k)
        candidates = self._catalog.recommend(requirements, top_k=candidate_limit)
        if not candidates:
            candidates = self._catalog.search(requirements)

        constrained = self._apply_constraints(requirements, candidates)
        return constrained[: min(max(top_k, 1), 10)]

    def _apply_constraints(
        self, requirements: str, candidates: Sequence[Assessment]
    ) -> list[Assessment]:
        normalized_query = _normalize(requirements)
        max_duration = _maximum_duration(requirements)
        min_duration = _minimum_duration(requirements)
        adaptive = _yes_no_constraint(
            requirements,
            positive=r"\badaptive\b",
            negative=r"\b(?:non[ -]?adaptive|not adaptive|without adaptive)\b",
        )
        remote = _yes_no_constraint(
            requirements,
            positive=r"\bremote\b",
            negative=r"\b(?:not remote|non[ -]?remote|without remote)\b",
        )
        requested_levels = {
            level
            for level in self._job_levels
            if _contains_phrase(normalized_query, _normalize(level))
        }
        requested_languages = {
            language
            for language in self._languages
            if _contains_phrase(normalized_query, _normalize(language))
        }

        filtered: list[Assessment] = []
        for assessment in candidates:
            duration = _duration_minutes(assessment.duration)
            if max_duration is not None:
                limit, inclusive = max_duration
                if duration is None or duration > limit or (
                    not inclusive and duration == limit
                ):
                    continue
            if min_duration is not None:
                limit, inclusive = min_duration
                if duration is None or duration < limit or (
                    not inclusive and duration == limit
                ):
                    continue
            if adaptive is not None and assessment.adaptive.casefold() != adaptive:
                continue
            if remote is not None and assessment.remote.casefold() != remote:
                continue
            if requested_levels and requested_levels.isdisjoint(assessment.job_levels):
                continue
            if requested_languages and requested_languages.isdisjoint(
                assessment.languages
            ):
                continue
            filtered.append(assessment)

        if re.search(r"\b(?:shorter|shortest|quick|quickest)\b", requirements, re.I):
            filtered.sort(
                key=lambda item: (
                    _duration_minutes(item.duration) is None,
                    _duration_minutes(item.duration) or 0,
                )
            )
        elif re.search(r"\b(?:longer|longest)\b", requirements, re.I):
            filtered.sort(
                key=lambda item: (
                    _duration_minutes(item.duration) is None,
                    -(_duration_minutes(item.duration) or 0),
                )
            )
        return filtered

    def _latest_shortlist(
        self, history: Sequence[ConversationMessage]
    ) -> list[Assessment]:
        for message in reversed(history):
            if message.role != "assistant":
                continue
            assessments: list[Assessment] = []
            for line in message.content.splitlines():
                if not line.startswith("- ") or " — " not in line:
                    continue
                name = line[2:].split(" — ", maxsplit=1)[0].strip()
                assessment = self._catalog.get_assessment_by_name(name)
                if assessment is not None and assessment not in assessments:
                    assessments.append(assessment)
            if assessments:
                return assessments[:10]
        return []

    def _comparison_targets(
        self, request: str, previous_shortlist: Sequence[Assessment]
    ) -> list[Assessment]:
        mentioned = _mentioned_assessments(request, self._assessments)
        if len(mentioned) >= 2:
            return mentioned[:10]

        selected = list(mentioned)
        normalized_request = _normalize(request)
        for ordinal, index in _ORDINALS.items():
            if ordinal in normalized_request.split() and index < len(previous_shortlist):
                assessment = previous_shortlist[index]
                if assessment not in selected:
                    selected.append(assessment)

        if not selected and previous_shortlist:
            selected.extend(previous_shortlist[:2])
        elif len(selected) == 1:
            selected.extend(
                assessment
                for assessment in previous_shortlist
                if assessment not in selected
            )
        return selected[:10]

    @staticmethod
    def _format_recommendations(
        heading: str, assessments: Sequence[Assessment]
    ) -> str:
        lines = [heading]
        for assessment in assessments:
            lines.append(f"- {assessment.name}")
        return "\n".join(lines)

    @staticmethod
    def _format_comparison(assessments: Sequence[Assessment]) -> str:
        if not assessments:
            return "Which SHL assessments would you like me to compare?"
        names = ", ".join(assessment.name for assessment in assessments)
        return f"Here’s a quick comparison of the options: {names}."


def _coerce_message(
    message: ConversationMessage | Mapping[str, Any],
) -> ConversationMessage:
    if isinstance(message, ConversationMessage):
        return message
    return ConversationMessage.model_validate(message)


def _latest_user_message_index(
    history: Sequence[ConversationMessage],
) -> int | None:
    for index in range(len(history) - 1, -1, -1):
        if history[index].role == "user":
            return index
    return None


def _effective_requirements(messages: Sequence[ConversationMessage]) -> str:
    requirements: list[str] = []
    for message in messages:
        text = message.content.strip()
        if (
            _is_confirmation(text)
            or _COMPARISON_PATTERN.search(text)
            or _LEGAL_PATTERN.search(text)
            or _OFF_TOPIC_PATTERN.search(text)
        ):
            continue

        cleaned = _clean_requirement_update(text)
        if not cleaned:
            continue
        if _is_requirement_change(text) and not _is_additive_change(text):
            if _contains_domain_detail(cleaned):
                previous_requirements = " ".join(requirements)
                requirements = [
                    cleaned,
                    *_preserved_constraints(previous_requirements, cleaned),
                ]
            else:
                requirements.append(cleaned)
        else:
            requirements.append(cleaned)
    return " ".join(requirements)


def _clean_requirement_update(text: str) -> str:
    cleaned = re.sub(r"^\s*(?:actually|instead|please)[,;:\s-]*", "", text, flags=re.I)
    cleaned = re.sub(
        r"^\s*(?:switch|change|replace)(?:\s+(?:it|them|that))?\s+to\s+",
        "",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"\b(?:instead|rather than)\b\.?", "", cleaned, flags=re.I)
    return " ".join(cleaned.split())


def _contains_domain_detail(text: str) -> bool:
    tokens = set(_normalize(text).split())
    return bool(tokens - _GENERIC_REQUEST_WORDS - _CONSTRAINT_WORDS)


def _is_vague(requirements: str) -> bool:
    return not requirements or not _contains_domain_detail(requirements)


def _is_requirement_change(text: str) -> bool:
    normalized = _normalize(text)
    return any(marker in normalized for marker in _CHANGE_MARKERS)


def _is_additive_change(text: str) -> bool:
    normalized = _normalize(text)
    return any(marker in normalized.split() for marker in _ADDITIVE_MARKERS) or any(
        marker in normalized for marker in ("as well",)
    )


def _is_confirmation(text: str) -> bool:
    normalized = _normalize(text)
    if not normalized or len(normalized.split()) > 9:
        return False
    if re.search(r"\b(?:not|but|except|remove|exclude|change|add)\b", normalized):
        return False
    return any(phrase in normalized for phrase in _CONFIRMATION_PHRASES)


def _requested_recommendation_count(text: str, default: int) -> int:
    explicit_count = _explicit_recommendation_count(text)
    return explicit_count if explicit_count is not None else default


def _explicit_recommendation_count(text: str) -> int | None:
    normalized = _normalize(text)
    patterns = (
        r"\b(?:top|show|give|recommend|shortlist(?: of)?)\s+(?:me\s+)?"
        r"(\d{1,2})\b",
        r"\b(\d{1,2})\b(?:\s+\w+){0,3}\s+"
        r"(?:assessments|tests|options)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            return min(max(int(match.group(1)), 1), 10)
    for word, number in _NUMBER_WORDS.items():
        if re.search(
            rf"\b{word}\b(?:\s+\w+){{0,3}}\s+"
            rf"(?:assessments|tests|options)\b",
            normalized,
        ):
            return number
    return None


def _preserved_constraints(previous: str, update: str) -> list[str]:
    """Carry forward constraints that a replacement turn does not override."""

    if not previous:
        return []

    preserved: list[str] = []
    previous_maximum = _maximum_duration(previous)
    if previous_maximum is not None and _maximum_duration(update) is None:
        value, inclusive = previous_maximum
        preserved.append(f"{'up to' if inclusive else 'under'} {value} minutes")

    previous_minimum = _minimum_duration(previous)
    if previous_minimum is not None and _minimum_duration(update) is None:
        value, inclusive = previous_minimum
        preserved.append(f"{'at least' if inclusive else 'over'} {value} minutes")

    previous_count = _explicit_recommendation_count(previous)
    if previous_count is not None and _explicit_recommendation_count(update) is None:
        preserved.append(f"{previous_count} assessments")

    for positive, negative, label_yes, label_no in (
        (
            r"\bremote\b",
            r"\b(?:not remote|non[ -]?remote|without remote)\b",
            "remote",
            "not remote",
        ),
        (
            r"\badaptive\b",
            r"\b(?:non[ -]?adaptive|not adaptive|without adaptive)\b",
            "adaptive",
            "not adaptive",
        ),
    ):
        previous_value = _yes_no_constraint(previous, positive, negative)
        update_value = _yes_no_constraint(update, positive, negative)
        if previous_value is not None and update_value is None:
            preserved.append(label_yes if previous_value == "yes" else label_no)

    job_level_phrases = (
        "front line manager",
        "general population",
        "mid professional",
        "entry level",
        "director",
        "executive",
        "graduate",
        "manager",
        "supervisor",
    )
    normalized_previous = _normalize(previous)
    normalized_update = _normalize(update)
    update_has_job_level = any(
        _contains_phrase(normalized_update, level) for level in job_level_phrases
    )
    if not update_has_job_level:
        for level in job_level_phrases:
            if _contains_phrase(normalized_previous, level):
                preserved.append(level)
                break

    return preserved


def _maximum_duration(text: str) -> tuple[int, bool] | None:
    strict_patterns = (
        r"\b(?:under|below|less than)\s+(\d{1,3})\s*(?:minutes?|mins?)\b",
    )
    inclusive_patterns = (
        r"\b(?:up to|within|no more than|max(?:imum)?(?: of)?)\s+"
        r"(\d{1,3})\s*(?:minutes?|mins?)\b",
        r"\b(\d{1,3})\s*(?:minutes?|mins?)\s+or less\b",
    )
    for patterns, inclusive in ((strict_patterns, False), (inclusive_patterns, True)):
        matches = [
            match
            for pattern in patterns
            for match in re.finditer(pattern, text, re.IGNORECASE)
        ]
        if matches:
            latest = max(matches, key=lambda match: match.start())
            return int(latest.group(1)), inclusive
    return None


def _minimum_duration(text: str) -> tuple[int, bool] | None:
    patterns = (
        r"\b(?:at least|minimum(?: of)?)\s+(\d{1,3})\s*(?:minutes?|mins?)\b",
        r"\b(?:over|more than)\s+(\d{1,3})\s*(?:minutes?|mins?)\b",
    )
    matches = [
        (match, not pattern.startswith(r"\b(?:over"))
        for pattern in patterns
        for match in re.finditer(pattern, text, re.IGNORECASE)
    ]
    if not matches:
        return None
    latest, inclusive = max(matches, key=lambda item: item[0].start())
    return int(latest.group(1)), inclusive


def _yes_no_constraint(text: str, positive: str, negative: str) -> str | None:
    if re.search(negative, text, re.IGNORECASE):
        return "no"
    if re.search(positive, text, re.IGNORECASE):
        return "yes"
    return None


def _duration_minutes(value: str) -> int | None:
    match = re.search(r"\d+", value)
    return int(match.group()) if match else None


def _mentioned_assessments(
    text: str, assessments: Sequence[Assessment]
) -> list[Assessment]:
    normalized_text = text.casefold()
    matches: list[tuple[int, int, Assessment]] = []
    for assessment in assessments:
        name = assessment.name.casefold()
        start = normalized_text.find(name)
        if start >= 0:
            matches.append((start, -len(name), assessment))

    selected: list[Assessment] = []
    occupied: list[tuple[int, int]] = []
    for start, negative_length, assessment in sorted(matches):
        end = start - negative_length
        if any(start < used_end and end > used_start for used_start, used_end in occupied):
            continue
        selected.append(assessment)
        occupied.append((start, end))
    return selected


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?:^|\s){re.escape(phrase)}(?:$|\s)", text))


def _normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value).casefold()
    return " ".join(re.findall(r"\w+", normalized))


def _clarification_result() -> ConversationResult:
    return ConversationResult(
        reply="What role, skills, and constraints should the SHL assessments cover?",
        recommendations=[],
        end_of_conversation=False,
    )
