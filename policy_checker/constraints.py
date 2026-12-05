"""Exact-detail checks applied across policy domains."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal


_MARKER = r"only (?:if|when|with)|as long as|provided that|if|unless|except(?: when| for)?|when"
_LEADING = re.compile(rf"^({_MARKER})\s+(.+?),\s*(?:then\s+)?(.+)$", re.I | re.S)
_TRAILING = re.compile(rf"^(.+?),?\s+({_MARKER})\s+(.+)$", re.I | re.S)
_FOLLOW_ON = re.compile(
    r"^(.+?[.!?])\s+((?:however\b|except\b|only if\b|this (?:only applies|applies only|does not apply)\b).+)$",
    re.I | re.S,
)
_QUOTE = re.compile(r'"([^"\n]+)"|“([^”\n]+)”')
_ID = re.compile(r"\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*-[A-Z0-9-]+\b")
_NUMBERS = dict(zip(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety".split(),
    (*range(21), 30, 40, 50, 60, 70, 80, 90),
))
_NUMBER = r"(?:\d+(?:\.\d+)?|" + "|".join(_NUMBERS) + r")"
_UNIT = (
    r"business days?|calendar days?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"dollars?|euros?|percent|%|gb|mb|tb|kg|g|lb|lbs|mm|cm|meters?|volts?|watts?|°[cf]"
)
_VALUE = re.compile(
    rf"(?<!\w)(?P<date>\d{{4}}-\d{{2}}-\d{{2}})(?!\w)|"
    rf"(?<!\w)(?P<currency>[$€£])?(?P<low>{_NUMBER})"
    rf"(?:\s*(?:-|to)\s*(?P<high>{_NUMBER}))?\s*-?\s*(?P<unit>{_UNIT})(?!\w)|"
    rf"(?<!\w)(?P<symbol>[$€£])(?P<amount>\d+(?:\.\d+)?)(?!\w)|"
    rf"(?<=up to )(?P<word_count>{_NUMBER})(?!\w)|"
    r"(?<![\w-])(?P<count>\d+(?:\.\d+)?)(?![\w-])",
    re.I,
)
_MODAL = re.compile(r"\b(can|may|must|shall|will|cannot|can not|must not)\b")
_NEGATION = re.compile(r"\b(is|are|can|will|do|does) not\b")
_OPEN_QUANTIFIER = re.compile(r"\b(?:some|many|most|any|every|all|no|may|might)\b")
_CONJUNCTION = re.compile(r"\b(?:and|or|nor|but|however|than)\b|[;]")
_QUALIFIER_FILLER = set(
    "a an the has have had is are was were be in of for to if it this that only unless when "
    "with as long provided your you their they must can or and then does do not".split()
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("’–—", "'--"))
    text = re.sub(r"\b(?:can't|cannot)\b", "can not", text)
    return " ".join(text.split()).rstrip(".! ")


def parts(text: str) -> tuple[str, str]:
    follow_on = _FOLLOW_ON.fullmatch(text)
    if follow_on:
        return follow_on[1].strip(), follow_on[2].strip()
    front = _LEADING.fullmatch(text)
    if front:
        return front[3].strip(), f"{front[1]} {front[2]}".strip()
    back = _TRAILING.fullmatch(text)
    if back:
        return back[1].strip().rstrip(","), f"{back[2]} {back[3]}".strip()
    return text, ""


def possibly_dropped(claim: str, qualifier: str) -> bool:
    if not qualifier or parts(claim)[1]:
        return False
    words = set(re.findall(r"[^\W_]+", normalize(qualifier))) - _QUALIFIER_FILLER
    return bool(words.difference(re.findall(r"[^\W_]+", normalize(claim))))


@dataclass(frozen=True)
class Detail:
    dimension: str
    low: str | Decimal
    high: str | Decimal


def _number(text: str) -> Decimal:
    return Decimal(_NUMBERS.get(text, text))


def _values(text: str) -> tuple[str, list[Detail]]:
    values = []

    def replace(match: re.Match) -> str:
        if match["date"]:
            detail = Detail("date", match["date"], match["date"])
        elif match["symbol"]:
            value = _number(match["amount"])
            detail = Detail(match["symbol"], value, value)
        elif match["count"] or match["word_count"]:
            value = _number(match["count"] or match["word_count"])
            detail = Detail("count", value, value)
        else:
            unit = match["unit"]
            unit = unit[:-1] if unit.endswith("s") else unit
            unit = {"percent": "%", "calendar day": "day", "dollar": "$", "euro": "€"}.get(unit, unit)
            low, high = _number(match["low"]), _number(match["high"] or match["low"])
            detail = Detail(match["currency"] or unit, low, high)
        values.append(detail)
        return f" <{detail.dimension}>"

    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalize(text))
    return " ".join(_VALUE.sub(replace, normalized).split()), values


def details_missing(claim: str, evidence: str) -> str:
    if any((quote[0] or quote[1]) not in evidence for quote in _QUOTE.findall(claim)):
        return "A quoted phrase is missing from this passage."
    if _ID.search(claim) and not set(_ID.findall(claim)).issubset(_ID.findall(evidence)):
        return "An exact identifier is missing from this passage."
    _, claimed = _values(claim)
    _, provided = _values(evidence)
    if not set(claimed).issubset(provided):
        return "A stated amount, count, date, or duration could not be matched."
    return ""


def aligned_conflict(claim: str, evidence: str) -> str:
    """Only override the model when one local detail changes within the same wording."""
    claim_core, claim_condition = parts(claim)
    policy_core, policy_condition = parts(evidence)
    if normalize(claim_condition) != normalize(policy_condition):
        return ""
    first, second = normalize(claim_core), normalize(policy_core)
    if not any(_OPEN_QUANTIFIER.search(text) or _CONJUNCTION.search(text) for text in (first, second)):
        affirmative_first, count_first = _NEGATION.subn(r"\1", first)
        affirmative_second, count_second = _NEGATION.subn(r"\1", second)
        if {count_first, count_second} == {0, 1} and affirmative_first == affirmative_second:
            return "The policy states the opposite."
    claim_frame, claim_values = _values(claim_core)
    policy_frame, policy_values = _values(policy_core)
    if claim_frame != policy_frame or _CONJUNCTION.search(claim_frame):
        return ""
    if len(claim_values) != len(policy_values):
        return ""
    changed = [(a, b) for a, b in zip(claim_values, policy_values) if a != b]
    if len(changed) != 1:
        return ""
    new, old = changed[0]
    if re.search(r"\b(?:at most|up to|maximum of)\b", claim_frame):
        return "The claim increases an explicit upper limit." if new.high > old.high else ""
    if re.search(r"\b(?:at least|minimum of)\b", claim_frame):
        return "The claim lowers an explicit minimum." if new.low < old.low else ""
    if "within " in claim_frame and (new.high < old.high or "eligible" not in claim_frame):
        return ""
    if new.low > old.high or new.high < old.low:
        return "A value conflicts with the same rule in the policy."
    return ""


def stronger_modal(claim: str, evidence: str) -> bool:
    claim, evidence = normalize(parts(claim)[0]), normalize(parts(evidence)[0])
    # Look at the aligned statement, not at every modal somewhere in a passage.
    claim_modal = _MODAL.search(claim)
    policy_modal = _MODAL.search(evidence)
    return bool(
        claim_modal and policy_modal
        and claim_modal[0] in {"must", "shall", "will"}
        and policy_modal[0] in {"may", "can"}
        and _MODAL.sub("<modal>", claim, count=1) == _MODAL.sub("<modal>", evidence, count=1)
    )
