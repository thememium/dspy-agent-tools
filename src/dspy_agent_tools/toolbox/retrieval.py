"""Optional semantic retrieval using an application-supplied batch embedder."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

from .catalog import CatalogEntry, _search

Embedder = Callable[[list[str]], Iterable[Iterable[float]]]


def _unit(values: Iterable[float]) -> tuple[float, ...]:
    vector = tuple(float(v) for v in values)
    length = math.hypot(*vector)
    if not length or not math.isfinite(length):
        raise ValueError("Expected finite nonzero embeddings")
    return tuple(x / length for x in vector)


class Retrieval:
    """Fuse lexical and cosine rankings by reciprocal rank. Embed documents once."""

    def __init__(self, entries: Sequence[CatalogEntry], embed: Embedder | None):
        self.entries = entries
        self.embed = embed
        self.vectors = []

    def _index(self):
        entries = self.entries
        embed = self.embed
        if embed and entries and not self.vectors:
            docs = [
                " ".join(
                    [
                        e.name,
                        e.spec.summary or e.description,
                        *e.spec.aliases,
                        *e.spec.examples,
                    ]
                )
                for e in entries
            ]
            vectors = [_unit(row) for row in embed(docs)]
            if len(vectors) != len(entries) or len({len(row) for row in vectors}) != 1:
                raise ValueError("Expected one same-sized vector per tool")
            self.vectors = vectors

    def search(self, query: str, limit: int = 5) -> list[CatalogEntry]:
        self._index()
        if not self.embed or not self.vectors or not query.strip():
            return _search(self.entries, query, limit)
        (vector,) = self.embed([query])
        unit = _unit(vector)
        scores = [math.sumprod(row, unit) for row in self.vectors]
        ranked = sorted(
            zip(scores, self.entries, strict=True), key=lambda pair: -pair[0]
        )
        semantic = [entry for score, entry in ranked if score > 0]
        lexical = _search(self.entries, query, 50)
        totals: dict[CatalogEntry, float] = {}
        for order in (lexical, semantic):
            for index, entry in enumerate(order):
                totals[entry] = totals.get(entry, 0) + 1 / (10 + index)
        return sorted(totals, key=lambda e: -totals[e])[: max(1, min(int(limit), 50))]
