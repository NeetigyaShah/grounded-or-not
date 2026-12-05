"""Decide whether a policy proves each sentence of a support answer."""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .constraints import aligned_conflict, details_missing, normalize, parts, possibly_dropped, stronger_modal
from .evidence import Candidate, Document, EvidenceIndex, Passage, Span
from .models import cache_dir, load_models


VERDICTS = (
    "supported", "partially_supported", "contradicted", "unsupported", "no_evidence",
    "retrieval_gap", "inconclusive", "not_checkable", "not_evaluable",
)
_SOCIAL = re.compile(
    r"(?:hi|hello|hey|thanks|thank you|thanks for reaching out|thank you for contacting us|"
    r"(?:i am|i'm|we are|we're) (?:happy to help|sorry(?: (?:for the inconvenience|to hear that))?)|"
    r"i understand (?:your frustration|this is frustrating))"
)


@dataclass(frozen=True)
class Finding:
    verdict: str
    reason: str
    evidence: tuple[Passage, ...] = ()
    source: str = "local"
    score: float | None = None


def _strong(scores: dict | None, label: str, threshold: float = 0.79) -> bool:
    return bool(scores and scores[label] >= threshold and
                scores[label] - max(value for key, value in scores.items() if key != label) >= 0.20)


def _condition_clause(text: str) -> str:
    # Preserve the text after the marker for the condition-to-condition test.
    return re.sub(r"^(?:only if|if|provided that|as long as)\s+", "", text, flags=re.I)


def _review_candidates(claim: str, candidates: list[Candidate], models) -> Finding:
    texts = [candidate.passage.span.text for candidate in candidates]
    conditions = [parts(text) for text in texts]
    _, claim_condition = parts(claim)
    pairs = [(candidate.passage.context, claim) for candidate in candidates]
    auxiliary = {}
    for index, (core, qualifier) in enumerate(conditions):
        if possibly_dropped(claim, qualifier):
            auxiliary[index] = len(pairs)
            section = candidates[index].passage.section
            pairs.append((f"{section}\n{core}" if section else core, claim))
        elif qualifier and claim_condition and normalize(qualifier) != normalize(claim_condition):
            auxiliary[index] = len(pairs)
            pairs.append((_condition_clause(claim_condition), _condition_clause(qualifier)))
    scores = models.score(pairs)

    support, partial, conflict, uncertain, truncated = [], [], [], [], []
    for index, candidate in enumerate(candidates):
        passage = candidate.passage
        if not candidate.relevant and normalize(claim) != normalize(texts[index]):
            continue
        prediction = scores[index]
        if prediction is None:
            truncated.append(passage)
            continue
        auxiliary_score = scores[auxiliary[index]] if index in auxiliary else None
        _, qualifier = conditions[index]
        aligned = aligned_conflict(claim, texts[index])
        missing = details_missing(claim, texts[index])
        if aligned:
            conflict.append(Finding("contradicted", aligned, (passage,), "exact-detail"))
        elif stronger_modal(claim, texts[index]):
            uncertain.append(Finding(
                "unsupported", "The claim strengthens a permission into a requirement or commitment.",
                (passage,), "exact-detail",
            ))
        elif possibly_dropped(claim, qualifier) and not missing and _strong(auxiliary_score, "entailment"):
            partial.append(Finding(
                "partially_supported", f"The governing qualifier is missing: {qualifier}",
                (passage,), "local+condition", auxiliary_score["entailment"],
            ))
        elif candidate.similarity >= 0.60 and _strong(prediction, "contradiction", 0.83):
            conflict.append(Finding(
                "contradicted", "The policy passage conflicts with the claim.",
                (passage,), score=prediction["contradiction"],
            ))
        elif _strong(prediction, "entailment") or normalize(claim) == normalize(texts[index]):
            if missing:
                uncertain.append(Finding("unsupported", missing, (passage,), "exact-detail"))
            elif qualifier and index in auxiliary and not claim_condition:
                uncertain.append(Finding(
                    "inconclusive", "The passage includes a qualifier whose effect remains unclear.", (passage,),
                ))
            elif qualifier and claim_condition and index in auxiliary and not _strong(auxiliary_score, "entailment"):
                uncertain.append(Finding(
                    "inconclusive", "The answer and the policy use different conditions.", (passage,),
                ))
            else:
                support.append(Finding(
                    "supported", "This passage supports the claim.", (passage,), score=prediction["entailment"],
                ))

    if support and conflict:
        return Finding(
            "inconclusive", "Retrieved passages give conflicting signals.",
            support[0].evidence + conflict[0].evidence,
        )
    if partial and conflict:
        return Finding(
            "inconclusive", "A policy qualifier and contradictory evidence both apply.",
            partial[0].evidence + conflict[0].evidence,
        )
    if partial:
        return max(partial, key=lambda finding: finding.score)
    if support:
        return max(support, key=lambda finding: (round(finding.score, 2), -len(finding.evidence[0].span.text)))
    if conflict:
        return max(conflict, key=lambda finding: (round(finding.score or 1.0, 2), -len(finding.evidence[0].span.text)))
    if uncertain:
        return uncertain[0]
    if truncated:
        return Finding("retrieval_gap", "Relevant text exceeds the verifier's context limit.", (truncated[0],))

    relevant = tuple(candidate.passage for candidate in candidates if candidate.relevant)
    if relevant:
        moderate = any(
            prediction and max(prediction["entailment"], prediction["contradiction"]) >= 0.55
            for candidate, prediction in zip(candidates, scores)
            if candidate.relevant
        )
        if moderate:
            return Finding(
                "inconclusive", "The retrieved evidence is insufficient for a confident decision.",
                relevant[:2], "local-review",
            )
        return Finding(
            "unsupported", "The policy discusses the topic, but this evidence does not establish the claim.",
            relevant[:2],
        )
    if candidates and max(candidate.similarity for candidate in candidates) >= 0.26:
        return Finding("retrieval_gap", "There are weak matches, but none gives a usable policy premise.")
    return Finding("no_evidence", "No relevant policy passage was found.")


def _eligible_for_escalation(claim: str, passage: Passage) -> bool:
    text = passage.span.text
    qualifier = parts(text)[1]
    return (
        not details_missing(claim, text)
        and not stronger_modal(claim, text)
        and (not qualifier or normalize(parts(claim)[1]) == normalize(qualifier))
    )


def _find(claim: str, index: EvidenceIndex, vector, models, escalation=None) -> Finding:
    if _SOCIAL.fullmatch(normalize(claim)) or claim.rstrip().endswith("?"):
        return Finding("not_checkable", "This sentence is conversational framing or a question.")
    candidates = index.search(claim, vector)
    result = _review_candidates(claim, candidates, models)
    if escalation and result.source == "local-review":
        eligible = tuple(
            passage for passage in result.evidence
            if _eligible_for_escalation(claim, passage)
        )
        if eligible:
            revised = escalation(claim, eligible)
            if revised and not details_missing(claim, revised.evidence[0].span.text):
                return revised
    return result


def _result(claim: Span, finding: Finding) -> dict:
    scope = "in_scope" if finding.evidence else "not_evaluable"
    if finding.verdict == "no_evidence":
        scope = "out_of_scope"
    return {
        "claim": asdict(claim),
        "verdict": finding.verdict,
        "reason": finding.reason,
        "evidence": [passage.citation() for passage in finding.evidence],
        "scope": scope,
        "source": finding.source,
        "model_score": finding.score,
    }


def _coverage(facts: list[str], forward: EvidenceIndex, reverse: EvidenceIndex, models) -> dict:
    results = []
    for fact, vector in zip(facts, models.embed(facts)):
        grounded = _find(fact, forward, vector, models)
        if grounded.verdict != "supported":
            results.append({"fact": fact, "verdict": "not_evaluable", "evidence": [],
                            "reason": "This required fact could not be verified against the policy."})
            continue
        exact = any(normalize(fact) == normalize(passage.span.text) for passage in reverse.passages)
        covered = (
            Finding("supported", "The answer explicitly states the required fact.")
            if exact else _find(fact, reverse, vector, models)
        )
        verdict = {
            "supported": "covered", "contradicted": "omitted", "partially_supported": "omitted",
            "unsupported": "omitted", "no_evidence": "omitted",
        }.get(covered.verdict, "not_evaluable")
        results.append({"fact": fact, "verdict": verdict,
                        "evidence": [passage.citation() for passage in grounded.evidence],
                        "reason": covered.reason})
    status = "omissions_found" if any(row["verdict"] == "omitted" for row in results) else (
        "not_evaluable" if any(row["verdict"] == "not_evaluable" for row in results) else "covered"
    )
    return {"status": status, "facts": results}


def check_answer(
    reference_text: str, answer_text: str, *, question: str | None = None,
    required_facts: list[str] | None = None, model_dir: Path | None = None,
    escalation=None, models=None,
) -> dict:
    """Return evidence-linked sentence verdicts and optional required-fact coverage."""
    if not reference_text.strip() or not answer_text.strip():
        raise ValueError("The policy and answer must both contain text.")
    policy, answer = Document(reference_text), Document(answer_text)
    passages, claims = policy.passages(), answer.sentences()
    if not passages or not claims:
        raise ValueError("The policy and answer must each contain readable text beyond headings.")
    if required_facts is not None and (
        not isinstance(required_facts, list)
        or any(not isinstance(fact, str) or not fact.strip() for fact in required_facts)
    ):
        raise ValueError("Required facts must be a JSON array of nonempty strings.")
    models = models or load_models((model_dir or cache_dir()).resolve())
    index = EvidenceIndex(passages, models)
    rows = [
        _result(claim, _find(claim.text, index, vector, models, escalation))
        for claim, vector in zip(claims, models.embed([claim.text for claim in claims]))
    ]
    summary = dict.fromkeys(VERDICTS, 0)
    for row in rows:
        summary[row["verdict"]] += 1
    if required_facts:
        coverage = _coverage(required_facts, index, EvidenceIndex(answer.passages(), models), models)
    else:
        reason = ("The question gives context; supply required facts to score coverage."
                  if question else "Supply required facts to score coverage.")
        coverage = {"status": "not_evaluable", "reason": reason, "facts": []}
    blocked = any(summary[verdict] for verdict in ("contradicted", "unsupported", "partially_supported", "no_evidence"))
    uncertain = any(summary[verdict] for verdict in ("inconclusive", "retrieval_gap", "not_evaluable"))
    if blocked or coverage["status"] == "omissions_found":
        gate = "fail"
    elif uncertain or not summary["supported"] or (required_facts and coverage["status"] == "not_evaluable"):
        gate = "review"
    else:
        gate = "pass"
    return {
        "reference_sha256": hashlib.sha256(reference_text.encode("utf-8")).hexdigest(),
        "claims": rows, "summary": summary, "coverage": coverage, "answer_gate": gate,
    }
