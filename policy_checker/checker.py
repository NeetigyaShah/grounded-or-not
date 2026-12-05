"""Sentence-level verification with evidence drawn from the original text."""

import re
from dataclasses import asdict, dataclass


_BOUNDARY = re.compile(
    r"\r?\n[ \t]*\r?\n|\r?\n(?=[ \t]*(?:[-*•]|\d+[.)])[ \t]+)"
    r"|(?:(?<=[.!?])|(?<=[.!?][\"”’)]))\s+"
)
_ABBREVIATION = re.compile(r"(?i)\b(?:e\.g|i\.e|mr|ms|dr|etc|vs|[A-Z])\.$")
_CONDITION = r"only if|provided that|as long as|if|unless|except(?: when| for)?"
_LEADING_CONDITION = re.compile(rf"^({_CONDITION}) (.+?), (?:then )?(.+)$")
_TRAILING_CONDITION = re.compile(rf"^(.+?)(?:,)? ({_CONDITION}) (.+)$")
_FOLLOW_ON = re.compile(
    r"^(?:exceptions?[: ]|except\b|however\b|only if\b|"
    r"this (?:only applies|applies only|does not apply)\b)"
)
_ELIGIBILITY = re.compile(
    r"^(?P<subject>.+?) (?P<verb>is|are|may|can) (?P<negative>not )?"
    r"(?P<predicate>refundable|eligible(?: for .+)?|request .+)$"
)
_COMPOUND = re.compile(r"[,;:]|\b(?:and|or|nor|but|because|although|that|which)\b")
_QUANTIFIED_SUBJECT = re.compile(r"^(?:all|some|many|most|any|each|every|no)\b")
_LIMIT = re.compile(
    r"\bwithin (?P<high>\d+) (?P<unit>(?:business )?(?:hours?|days?|weeks?))"
    r" (?P<anchor>(?:of|after) (?:approval|purchase|delivery|receipt))\b"
)
_DELIVERY = re.compile(
    r"\bin (?P<low>\d+)(?:\s*-\s*(?P<high>\d+))?"
    r" (?P<unit>(?:business )?(?:hours?|days?|weeks?))$"
)
_AFFIRMATIVE_DELIVERY = re.compile(
    r"^.+? (?:arrive|arrives|is issued|are issued) in \d"
)
_SOCIAL = re.compile(
    r"(?:h(?:ello|i)(?: there)?|thanks(?: for (?:reaching out|contacting us))?|"
    r"thank you(?: for (?:reaching out|contacting us))?|"
    r"(?:i am|i'm|we are|we're) sorry(?: (?:for the inconvenience|"
    r"to hear that|this has been frustrating))?)"
)
_COMMON = set(
    "a an the is are it in of on you your if for to and or may can must "
    "will not within with from after before this that".split()
)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Statement:
    span: Span
    body: str
    condition: str = ""


def _spans(text: str) -> list[Span]:
    """Find sentences or list items without rewriting their source text."""
    spans = []
    start = 0

    def append(end: int) -> None:
        raw = text[start:end]
        if raw.strip():
            left = start + len(raw) - len(raw.lstrip())
            right = start + len(raw.rstrip())
            spans.append(
                Span(text[left:right], left, right,
                     text.count("\n", 0, left) + 1, text.count("\n", 0, right) + 1)
            )

    for boundary in _BOUNDARY.finditer(text):
        end = boundary.start()
        if not boundary.group().strip(" \t") and _ABBREVIATION.search(text[start:end]):
            continue
        append(end)
        start = boundary.end()
    append(len(text))
    return spans


def _normalize(text: str) -> str:
    text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", text)
    text = " ".join(text.lower().translate(str.maketrans("’–—", "'--")).split())
    text = re.sub(r"\b(?:can't|cannot)\b", "can not", text)
    text = re.sub(r"\b(is|are)n't\b", r"\1 not", text)
    # Treat these simple request constructions as statements of permission.
    text = re.sub(r"^(you|customers) can ((?:not )?request )", r"\1 may \2", text)
    return text.removesuffix(".").removesuffix("!")


def _parse(span: Span) -> Statement:
    text = _normalize(span.text)
    leading = _LEADING_CONDITION.fullmatch(text)
    if leading:
        marker, condition, body = leading.groups()
        return Statement(span, body, f"{marker} {condition}")
    trailing = _TRAILING_CONDITION.fullmatch(text)
    if trailing:
        body, marker, condition = trailing.groups()
        return Statement(span, body, f"{marker} {condition}")
    return Statement(span, text)


def _opposite_polarity(claim: str, policy: str) -> bool:
    if _COMPOUND.search(claim) or _COMPOUND.search(policy):
        return False
    claim_match = _ELIGIBILITY.fullmatch(claim)
    policy_match = _ELIGIBILITY.fullmatch(policy)
    if not claim_match or not policy_match:
        return False
    original = policy_match.groupdict(default="")
    if _QUANTIFIED_SUBJECT.match(original["subject"]):
        return False
    if original["verb"] in ("is", "are") and original["predicate"].startswith("request "):
        return False
    if original["verb"] in ("can", "may") and not original["predicate"].startswith("request "):
        return False
    original["negative"] = "" if original["negative"] else "not "
    return claim_match.groupdict(default="") == original


def _duration(statement: str, pattern: re.Pattern) -> tuple[str, int, int] | None:
    match = pattern.search(statement)
    if not match:
        return None
    parts = match.groupdict()
    high = int(parts["high"] or parts["low"]) if "low" in parts else int(parts["high"])
    low = int(parts["low"]) if "low" in parts else 0
    if low > high:
        return None
    # Preserve the action, subject, timing unit, trigger, and all remaining words.
    unit_and_anchor = " ".join(
        part for part in (parts["unit"].removesuffix("s"), parts.get("anchor")) if part
    )
    frame = statement[:match.start()] + unit_and_anchor + statement[match.end():]
    return frame, low, high


def _incompatible_duration(claim: str, policy: str) -> bool:
    if _COMPOUND.search(claim) or _COMPOUND.search(policy):
        return False
    for pattern in (_LIMIT, _DELIVERY):
        claim_duration = _duration(claim, pattern)
        policy_duration = _duration(policy, pattern)
        if not claim_duration or not policy_duration:
            continue
        claim_frame, claim_low, claim_high = claim_duration
        policy_frame, policy_low, policy_high = policy_duration
        if claim_frame != policy_frame:
            continue
        if pattern is _LIMIT:
            # A longer eligibility window extends the stated rule beyond its bound.
            rule = _ELIGIBILITY.fullmatch(policy)
            return bool(rule and not rule["negative"] and claim_high > policy_high)
        return bool(
            _AFFIRMATIVE_DELIVERY.match(policy)
            and (claim_low > policy_high or claim_high < policy_low)
        )
    return False


def _related(claim: Statement, policy: list[Statement]) -> list[Span]:
    def words(text: str) -> set[str]:
        return set(re.findall(r"[^\W\d_]+", text.lower())) - _COMMON

    claim_words = words(claim.span.text)
    best_score = 1
    best = []
    for passage in policy:
        score = len(claim_words & words(passage.span.text))
        if score > best_score:
            best_score, best = score, [passage.span]
        elif score == best_score and best:
            best.append(passage.span)
    return best[:2]


def _judge(claim: Statement, policy: list[Statement]) -> tuple[str, str, list[Span]]:
    if _SOCIAL.fullmatch(claim.body) and not claim.condition:
        return "not_checkable", "This sentence is a greeting or empathy.", []
    if claim.span.text.endswith("?"):
        return "not_checkable", "This sentence asks a question.", []

    supported, partial, contradicted, qualified = [], [], [], []
    for index, passage in enumerate(policy):
        same_body = claim.body == passage.body
        same_condition = claim.condition == passage.condition
        if same_body and same_condition:
            following = policy[index + 1:index + 2]
            if following and _FOLLOW_ON.match(_normalize(following[0].span.text)):
                qualified.extend([passage.span, following[0].span])
            else:
                supported.append(passage.span)
        elif same_body and not claim.condition:
            partial.append(passage)
        elif same_condition and (not claim.condition or claim.condition.startswith("if ")):
            if _opposite_polarity(claim.body, passage.body):
                contradicted.append(("The policy states the opposite.", passage.span))
            elif _incompatible_duration(claim.body, passage.body):
                contradicted.append(("The timing conflicts with the same policy rule.", passage.span))

    if qualified or sum(bool(group) for group in (supported, partial, contradicted)) > 1:
        evidence = supported + [p.span for p in partial] + [p for _, p in contradicted] + qualified
        return "unsupported", "Matching passages contain qualifications or competing rules.", evidence
    if supported:
        return "supported", "The policy makes the same statement.", supported[:1]
    if partial:
        if len({passage.condition for passage in partial}) > 1:
            return "unsupported", "Matching policy rules have different conditions.", [p.span for p in partial]
        return "partially_supported", f"The answer leaves out '{partial[0].condition}'.", [partial[0].span]
    if contradicted:
        reason, evidence = contradicted[0]
        return "contradicted", reason, [evidence]

    related = _related(claim, policy)
    if related:
        return "unsupported", "Related policy wording does not establish this claim.", related
    return "unsupported", "No relevant policy passage was found.", []


def check_answer(reference_text: str, answer_text: str) -> dict:
    """Return one verdict per answer sentence with zero-based [start, end) offsets."""
    if not reference_text.strip() or not answer_text.strip():
        raise ValueError("The policy and answer must both contain text.")

    policy = [_parse(span) for span in _spans(reference_text)]
    claims = []
    summary = dict.fromkeys(
        ("supported", "partially_supported", "contradicted", "unsupported", "not_checkable"), 0
    )
    for span in _spans(answer_text):
        verdict, reason, evidence = _judge(_parse(span), policy)
        claims.append({
            "claim": asdict(span),
            "verdict": verdict,
            "reason": reason,
            "evidence": [asdict(passage) for passage in evidence],
        })
        summary[verdict] += 1
    return {"claims": claims, "summary": summary}
