"""Validates natural-language QA text."""

from __future__ import annotations

import random
import re


TECHNICAL_REFERENCE_PATTERN = re.compile(
    r"\b(?:"
    r"O\d+|"
    r"Object\s+\d+|"
    r"[A-Za-z][A-Za-z0-9-]*_\d+|"
    r"visual\s+(?:marker|tag|label)|"
    r"annotation\s+(?:marker|tag|label)|"
    r"colou?red\s+(?:box|outline)|"
    r"bounding\s+box|"
    r"bbox"
    r")\b",
    re.IGNORECASE,
)

HEX_COLOR_PATTERN = re.compile(r"(?<!\w)#(?:[0-9a-f]{6}|[0-9a-f]{8})(?!\w)", re.IGNORECASE)
CHOICE_LABEL_PATTERN = re.compile(r"(?<!\S)([A-Z])[.)]\s+")
CHOICE_ANSWER_PATTERN = re.compile(
    r"(?:([A-D])|The correct answer is ([A-D])\.?)"
)
ATTRIBUTE_QUERY_PATTERN = re.compile(
    r"\bwhat\b[^?]*\b(?:material|state|visibility|occlusion|truncation|"
    r"interaction)\b|"
    r"\bhow\s+(?:visible|occluded|truncated)\b|"
    r"\bwhich\s+(?:(?:of\s+the\s+following|option)\s+)?"
    r"(?:best\s+describes\s+the\s+)?"
    r"(?:material|state|visibility|occlusion|truncation|interaction)\b",
    re.IGNORECASE,
)


def validate_natural_qa_text(
    question: object,
    answer: object,
    context: str,
) -> None:
    """Requires QA text to be non-empty and free of technical references."""

    for field, value in (("question", question), ("answer", answer)):
        validate_natural_qa_field(value, field, context)
    validate_choice_qa(question, answer, context)
    _validate_answer_clue(question, answer, context)


def _validate_answer_clue(question: str, answer: str, context: str) -> None:
    """Rejects explicit answer values in color, material and state stems."""

    stem, choices = _question_choices(question, context)
    if stem.strip().casefold() == answer.strip().casefold():
        raise ValueError(f"{context} answer clue: stem repeats the answer")
    if re.search(r"\b(?:nitrile|latex)\b", stem, re.I):
        raise ValueError(
            f"{context} answer clue: use a visible glove identifier"
        )
    if re.search(r"\b(?:surface distance|surface gap)\b", stem, re.I):
        if re.search(r"\b(?:touching|in contact)\b", stem, re.I):
            raise ValueError(f"{context} answer clue: contact reveals the gap")
    if re.search(r"\bcloser to (?:the )?camera\b", stem, re.I):
        if re.search(r"\b(?:foreground|background)\b", stem, re.I):
            raise ValueError(f"{context} answer clue: depth reveals closeness")
    if not re.search(r"\b(?:color|colour|material|state)\b", stem, re.I):
        return
    value = answer.strip()
    if choices:
        match = CHOICE_ANSWER_PATTERN.fullmatch(value)
        letter = match.group(1) or match.group(2)
        value = choices["ABCD".index(letter)]
    value = value.casefold().rstrip(".").rsplit(" is ", 1)[-1]
    value = value.removeprefix("made of ")
    if re.search(r"\b" + re.escape(value) + r"\b", stem, re.I):
        raise ValueError(f"{context} answer clue in question stem: {value!r}")
    if re.search(r"\bmaterial\b", stem, re.I):
        if re.search(r"\b(?:silver|metallic|chrome)\b", stem, re.I):
            raise ValueError(f"{context} answer clue in material description")
        for name, pattern in (
            ("metal", r"\bmetal(?:lic)?\b"),
            ("wood", r"\bwood(?:en)?\b"),
        ):
            if name in value.split() and re.search(pattern, stem, re.I):
                raise ValueError(
                    f"{context} answer clue in material description: {name}"
                )


def _question_choices(question: str, context: str) -> tuple[str, list[str]]:
    """Extracts the stem and four distinct labeled options, when present."""

    labels = list(CHOICE_LABEL_PATTERN.finditer(question))
    if not labels:
        return question, []
    letters = [match.group(1) for match in labels]
    if letters not in (list("AB"), list("ABCD")):
        raise ValueError(
            f"{context} must have exactly four choices A, B, C, D"
        )
    stem = question[:labels[0].start()].strip()
    choices = [
        question[match.end():end].strip()
        for match, end in zip(
            labels,
            [item.start() for item in labels[1:]] + [len(question)],
        )
    ]
    normalized = [
        re.sub(r"\s+", " ", choice).rstrip(".!").casefold()
        for choice in choices
    ]
    binary = (
        letters == list("AB")
        and set(normalized) == {"yes", "no"}
        and not ATTRIBUTE_QUERY_PATTERN.search(stem)
    )
    if letters == list("AB") and not binary:
        raise ValueError(f"{context} attribute choices must have A, B, C, D")
    if not stem or not all(normalized) or len(set(normalized)) != len(letters):
        raise ValueError(f"{context} needs a stem and four distinct choices")
    if any(value in {
        "unknown", "unclear", "cannot determine", "all of the above",
        "none of the above",
    } for value in normalized):
        raise ValueError(f"{context} choices must describe observable values")
    interaction_values = {
        "held": "holding", "grasped": "holding", "grasping": "holding",
    }
    meanings = [interaction_values.get(value, value) for value in normalized]
    if len(set(meanings)) != len(letters):
        raise ValueError(f"{context} choices contain synonymous interactions")
    return stem, choices


def validate_choice_qa(question: str, answer: str, context: str) -> None:
    """Requires four labeled choices to have a single-letter answer."""

    stem, choices = _question_choices(question, context)
    if not choices and ATTRIBUTE_QUERY_PATTERN.search(question):
        raise ValueError(
            f"{context} attribute question needs four labeled choices "
            "A, B, C, D and a letter-only answer; use one supported value "
            "and three mutually exclusive, clearly false alternatives, "
            "or replace it with another directly observed question"
        )
    match = CHOICE_ANSWER_PATTERN.fullmatch(answer.strip())
    if choices and match is None:
        raise ValueError(f"{context} choice answer must be A, B, C, or D")
    if choices and match is not None:
        letter = match.group(1) or match.group(2)
        if "ABCD".index(letter) >= len(choices):
            raise ValueError(f"{context} choice answer has no matching option")
    if match is not None and not choices:
        raise ValueError(f"{context} choice answer needs four labeled choices")
    if choices and re.search(r"\bstate\b", stem, re.I):
        _validate_state_choices(choices, context)
    if choices and re.search(r"\bmaterial\b", stem, re.I):
        if re.search(r"\b(?:monitor|laptop)\b", stem, re.I) and not re.search(
            r"\b(?:screen|frame|bezel|housing|casing|stand)\s+(?:of|on)\b|"
            r"\b(?:monitor|laptop)(?:'s)?\s+"
            r"(?:screen|frame|bezel|housing|casing|stand)\b",
            stem, re.I,
        ):
            raise ValueError(
                f"{context} material choices need an explicit device component"
            )


def _validate_state_choices(choices: list[str], context: str) -> None:
    """Accepts explicit non-overlapping closure or fill-level state choices."""

    values = {
        value.casefold().rstrip(".").rsplit(" is ", 1)[-1].strip()
        for value in choices
    }
    dimensions = (
        {"fully closed", "partially open", "fully open", "detached"},
        {"empty", "less than half full", "half full",
         "more than half full but not full", "full"},
    )
    if len(values) != 4 or not any(values <= axis for axis in dimensions):
        raise ValueError(
            f"{context} state choices need four explicit non-overlapping "
            "values of one visible dimension; use a lid opening position "
            "or an exact fill level, otherwise omit this question"
        )


def shuffle_qa_choices(question: str, answer: str) -> tuple[str, str]:
    """Randomizes validated choices and remaps the correct answer letter."""

    stem, choices = _question_choices(question, "QA shuffle")
    if not choices:
        return question, answer
    validate_choice_qa(question, answer, "QA shuffle")
    correct_letter = answer.strip().removeprefix("The correct answer is ")
    correct_index = "ABCD".index(correct_letter.rstrip("."))
    order = random.sample(range(len(choices)), len(choices))
    shuffled = " ".join(
        f"{letter}. {choices[index]}"
        for letter, index in zip("ABCD", order)
    )
    return f"{stem} {shuffled}", "ABCD"[order.index(correct_index)]


def validate_natural_qa_field(
    value: object,
    field: str,
    context: str,
) -> None:
    """Requires one non-empty QA field without technical references."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {field} must be non-empty text")
    match = TECHNICAL_REFERENCE_PATTERN.search(value) or HEX_COLOR_PATTERN.search(value)
    if match is not None:
        raise ValueError(
            f"{context} {field} exposes technical reference "
            f"{match.group(0)!r}"
        )
