"""Locate candidate passages while keeping source text and offsets intact."""

import re
from bisect import bisect_left
from dataclasses import asdict, dataclass

import pysbd
from rank_bm25 import BM25Plus


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_FOLLOW_ON = re.compile(
    r"^(?:however\b|exceptions?\b|except\b|only if\b|"
    r"(?:this|that|it) (?:only applies|applies only|does not apply)\b)", re.I
)
_WORDS = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*")
_STOP = set(
    "a an the and but or if for to of with in on from at is are was were be been it its "
    "this that they them you your we our can may must will do does has have not only".split()
)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Passage:
    span: Span
    section: str

    @property
    def context(self) -> str:
        return f"{self.section}\n{self.span.text}" if self.section else self.span.text

    def citation(self) -> dict:
        return {**asdict(self.span), "section": self.section or None}


@dataclass(frozen=True)
class Candidate:
    passage: Passage
    similarity: float
    shared: int

    @property
    def relevant(self) -> bool:
        return self.shared >= 2 or self.similarity >= 0.36


class Document:
    def __init__(self, text: str):
        self.text = text
        self.newlines = [index for index, char in enumerate(text) if char == "\n"]

    def span(self, start: int, end: int) -> Span:
        return Span(self.text[start:end], start, end,
                    bisect_left(self.newlines, start) + 1,
                    bisect_left(self.newlines, end - 1) + 1)

    def blocks(self):
        """Keep prose paragraphs, heading context, and list item boundaries."""
        section = ""
        start = end = offset = 0
        for raw in self.text.splitlines(keepends=True):
            line = raw.rstrip("\r\n")
            heading = _HEADING.fullmatch(line)
            title = line.strip()
            if not heading and len(title.split()) in range(1, 9) and title.endswith(":"):
                heading = _HEADING.fullmatch(f"# {title[:-1]}")
            bullet = _BULLET.match(line)
            starts_block = not title or heading or bullet
            if starts_block and end > start:
                yield start, end, section
                start = end = offset
            if heading:
                section = heading[1]
            elif title:
                if end <= start:
                    start = offset + (bullet.end() if bullet else 0)
                end = offset + len(line)
            offset += len(raw)
        if end > start:
            yield start, end, section

    def _sentences(self, start: int, end: int, segmenter) -> list[Span]:
        sentences = []
        for part in segmenter.segment(self.text[start:end]):
            left = start + part.start + len(part.sent) - len(part.sent.lstrip())
            right = start + part.start + len(part.sent.rstrip())
            if left < right:
                sentences.append(self.span(left, right))
        return sentences

    def sentences(self) -> list[Span]:
        segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
        spans = [
            sentence
            for start, end, _ in self.blocks()
            for sentence in self._sentences(start, end, segmenter)
        ]
        return spans

    def passages(self) -> list[Passage]:
        segmenter = pysbd.Segmenter(language="en", clean=False, char_span=True)
        sentences = [
            (sentence, section, block)
            for block, (start, end, section) in enumerate(self.blocks())
            for sentence in self._sentences(start, end, segmenter)
        ]
        passages = []
        for index, (sentence, section, block) in enumerate(sentences):
            following = sentences[index + 1:index + 2]
            if following and following[0][1] == section:
                next_sentence, _, next_block = following[0]
                if _FOLLOW_ON.match(next_sentence.text):
                    passages.append(Passage(self.span(sentence.start, next_sentence.end), section))
                    continue
                if next_block == block and next_sentence.end - sentence.start <= 900:
                    passages.append(Passage(self.span(sentence.start, next_sentence.end), section))
            passages.append(Passage(sentence, section))
        return passages


def _terms(text: str) -> list[str]:
    return [word for word in _WORDS.findall(text.casefold()) if word not in _STOP]


class EvidenceIndex:
    def __init__(self, passages: list[Passage], models):
        self.passages = passages
        self.terms = [_terms(passage.context) for passage in passages]
        self.lexical = BM25Plus([terms or [""] for terms in self.terms])
        self.vectors = models.embed([passage.context for passage in passages])

    def search(self, claim: str, vector, limit: int = 8) -> list[Candidate]:
        terms = _terms(claim)
        similarity = self.vectors @ vector
        lexical = self.lexical.get_scores(terms)
        semantic_order = sorted(range(len(self.passages)), key=lambda i: -similarity[i])
        exact_order = sorted(range(len(self.passages)), key=lambda i: (-lexical[i], -similarity[i]))
        sem_rank = {index: rank for rank, index in enumerate(semantic_order, 1)}
        lex_rank = {index: rank for rank, index in enumerate(exact_order, 1)}
        ordered = sorted(semantic_order, key=lambda i: 1 / (10 + sem_rank[i]) + 1 / (10 + lex_rank[i]),
                         reverse=True)
        words = set(terms)
        return [
            Candidate(self.passages[i], float(similarity[i]), len(words.intersection(self.terms[i])))
            for i in ordered[:limit]
        ]
