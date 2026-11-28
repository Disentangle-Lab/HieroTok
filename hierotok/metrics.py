"""Intrinsic morphological boundary metrics and paired statistical tests."""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

from .orthography import clean_translit, denotate, marker_cuts, project_boundaries

GOLD_TIERS = ("inflection", "all markers")


def lemma_cut(word: str, lemma_field: str) -> set[int] | None:
    """Lemma-derived inflection boundary: surface == lemma + suffix -> {len(lemma)}."""
    lemma = lemma_field.split("|", 1)[1] if "|" in lemma_field else lemma_field
    sl, ll = word.lower(), lemma.lower()
    if not ll:
        return None
    if sl == ll or ll.startswith(sl):
        return set()
    if sl.startswith(ll):
        return {len(lemma)}
    return None


def build_gold_items(
    transliterations: Iterable[str],
    lemmatizations: Iterable[str],
) -> list[tuple[str, str, dict[str, set[int] | None]]]:
    """Build de-notated gold boundary items for both ``inflection`` and ``all markers`` tiers."""
    items: list[tuple[str, str, dict[str, set[int] | None]]] = []
    for t, l in zip(transliterations, lemmatizations):
        tw, lw = t.split(), l.split()
        aligned = len(tw) == len(lw)
        for i, raw in enumerate(tw):
            if raw.startswith("="):
                continue
            w = clean_translit(raw)
            s = denotate(w)
            if len(s) < 2:
                continue
            infl = lemma_cut(w, lw[i]) if aligned else None
            items.append((
                w,
                s,
                {
                    "inflection": None if infl is None else project_boundaries(w, infl),
                    "all markers": project_boundaries(w, marker_cuts(w)),
                },
            ))
    return items


def _scorable(s: str, offsets: set[int], ignore_hyphen_adjacent: bool = True) -> set[int]:
    if not ignore_hyphen_adjacent:
        return offsets
    return {o for o in offsets if s[o] != "-" and s[o - 1] != "-"}


def score_boundaries(
    segmenter: Callable[[str], set[int]],
    items: Sequence[tuple[str, str, dict[str, set[int] | None]]],
    condition: str = "denotated",
    ignore_hyphen_adjacent: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute micro-averaged boundary Precision, Recall, and F1 per gold tier."""
    counts = {tier: [0, 0, 0] for tier in GOLD_TIERS}
    for w, s, golds in items:
        if condition == "notated":
            p = project_boundaries(w, segmenter(w))
        else:
            p = {o for o in segmenter(s) if 0 < o < len(s)}
        p = _scorable(s, p, ignore_hyphen_adjacent)
        for tier, g in golds.items():
            if g is None:
                continue
            g = _scorable(s, g, ignore_hyphen_adjacent)
            c = counts[tier]
            c[0] += len(p & g)
            c[1] += len(p - g)
            c[2] += len(g - p)

    out: dict[str, dict[str, float]] = {}
    for tier, (tp, fp, fn) in counts.items():
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / (tp + fn) if tp + fn else 0.0
        out[tier] = {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0}
    return out


def holm_adjust(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserves NaNs)."""
    adj = [float("nan")] * len(pvals)
    valid = sorted(
        [(i, p) for i, p in enumerate(pvals) if not math.isnan(p)],
        key=lambda x: x[1],
    )
    m, prev = len(valid), 0.0
    for rank, (idx, p) in enumerate(valid):
        val = min(1.0, max(prev, (m - rank) * p))
        adj[idx] = val
        prev = val
    return adj
