"""Check answer sentences for numbers missing from source passages."""

from decimal import Decimal, InvalidOperation
import re

_UNITS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_LARGE_SCALES = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_SMALL_WORDS = {**_UNITS, **_TEENS, **_TENS}
_NUMBER_WORDS = {**_SMALL_WORDS, "zero": 0, "hundred": 100, **_LARGE_SCALES}

_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?(?!\.\d)|[A-Za-z]+"
)
_JOIN_RE = re.compile(r"\s+|-")


def _word_kind(word: str) -> str:
    if word == "zero":
        return "zero"
    if word in _UNITS:
        return "unit"
    if word in _TEENS:
        return "teen"
    if word in _TENS:
        return "tens"
    if word == "hundred":
        return "hundred"
    if word in _LARGE_SCALES:
        return "large_scale"
    if word == "and":
        return "and"
    return "other"


def extract_numbers(text: str) -> list[tuple[str, Decimal]]:
    """Extract (surface_text, numeric_value) pairs for digits and English number words."""
    tokens = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if raw[0].isdigit():
            kind = "digit"
        else:
            kind = _word_kind(low)
        tokens.append((m.start(), m.end(), raw, low, kind))

    def can_join(idx_a: int, idx_b: int) -> bool:
        return bool(_JOIN_RE.fullmatch(text[tokens[idx_a][1]:tokens[idx_b][0]]))

    results: list[tuple[str, Decimal]] = []
    i = 0
    n = len(tokens)
    while i < n:
        start, end, raw, low, kind = tokens[i]

        # Skip pronoun "no one".
        if low == "one" and i > 0 and tokens[i - 1][3] == "no" and can_join(i - 1, i):
            i += 1
            continue

        if kind == "zero":
            results.append((raw, Decimal(0)))
            i += 1
            continue

        if kind == "digit":
            try:
                val = Decimal(raw.replace(",", ""))
            except InvalidOperation:
                i += 1
                continue
            phrase_end = end
            if i + 1 < n and can_join(i, i + 1) and tokens[i + 1][4] in ("hundred", "large_scale"):
                val *= _NUMBER_WORDS[tokens[i + 1][3]]
                phrase_end = tokens[i + 1][1]
                i += 2
            else:
                i += 1
            results.append((text[start:phrase_end], val))
            continue

        if kind not in ("unit", "teen", "tens", "hundred", "large_scale"):
            i += 1
            continue

        total = 0
        current = 0
        state = "init"
        last_large_scale: int | None = None
        phrase_end = end

        while i < n:
            if i > 0 and state != "init" and not can_join(i - 1, i):
                break

            _, tok_end, _, tok_low, tok_kind = tokens[i]

            if tok_kind == "and":
                if (
                    state in ("hundred", "large_scale")
                    and i + 1 < n
                    and can_join(i, i + 1)
                    and tokens[i + 1][4] in ("unit", "teen", "tens")
                ):
                    i += 1
                    continue
                break

            if tok_kind == "unit":
                if state in ("init", "tens", "hundred", "large_scale"):
                    current += _UNITS[tok_low]
                    state = "unit"
                    phrase_end = tok_end
                    i += 1
                    continue
                break

            if tok_kind == "teen":
                if state in ("init", "hundred", "large_scale"):
                    current += _TEENS[tok_low]
                    state = "teen"
                    phrase_end = tok_end
                    i += 1
                    continue
                break

            if tok_kind == "tens":
                if state in ("init", "hundred", "large_scale"):
                    current += _TENS[tok_low]
                    state = "tens"
                    phrase_end = tok_end
                    i += 1
                    continue
                break

            if tok_kind == "hundred":
                if state in ("init", "unit", "teen", "large_scale"):
                    current = (current if current else 1) * 100
                    state = "hundred"
                    phrase_end = tok_end
                    i += 1
                    continue
                break

            if tok_kind == "large_scale":
                scale = _LARGE_SCALES[tok_low]
                if state in ("init", "unit", "teen", "tens", "hundred") and (
                    last_large_scale is None or scale < last_large_scale
                ):
                    total += (current if current else 1) * scale
                    current = 0
                    last_large_scale = scale
                    state = "large_scale"
                    phrase_end = tok_end
                    i += 1
                    continue
                break

            break

        results.append((text[start:phrase_end], Decimal(total + current)))

    return results


def find_mismatched_numbers(sentence: str, source: str) -> list[str]:
    """Return numbers from `sentence` that do not appear anywhere in `source`."""
    source_values = {val for _, val in extract_numbers(source)}
    mismatched: list[str] = []
    seen: set[Decimal] = set()
    for surface, val in extract_numbers(sentence):
        if val not in source_values and val not in seen:
            mismatched.append(surface)
            seen.add(val)
    return mismatched
