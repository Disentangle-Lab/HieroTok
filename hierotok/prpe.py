"""Prefix-Root-Postfix-Encoding (PRPE) and hybrid subword fallback for Earlier Egyptian."""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Sequence

from .orthography import denotate, marker_cuts, project_boundaries

# v4 lexicon in TLA v18-premium orthography (yod = '\ua7bd', alef = '\ua723', etc.)
EGYPTIAN_SUFFIXES: list[str] = [
    # suffix pronouns
    "=\ua7bd", "=k", "=\u1e6f", "=f", "=s", "=n", "=tn", "=\u1e6fn", "=sn",
    # enclitic particles
    "=pw", "=\ua7bds", "=grt", "=swt", "=rf",
    # verbal / nominal suffixes
    ".n", ".\ua7bdn", ".\u1e2br", ".k\ua723", ".tw", ".w", ".t", ".w\ua7bd", ".t\ua7bd",
    # stative / pseudoparticiple
    ".kw\ua7bd", ".kw",
    # nisba (derivational)
    ".y",
    # TLA number markers (zero-marked plural / dual annotations)
    ".PL", ".DU",
]

# Multi-character proclitics only (1-letter prefixes over-split real roots without a root lexicon).
EGYPTIAN_PREFIXES: list[str] = [
    "\ua7bdw", "\ua7bdr", "\u1e25r", "\u1e0fd", "\u1e2br", "tp", "\u1e2bft",
]


def denotated_suffixes(suffixes: Sequence[str] = EGYPTIAN_SUFFIXES) -> list[str]:
    """Bare consonantal '.'-suffixes for de-notated text (drops '=X' clitics & PL/DU tags)."""
    return sorted({s[1:].replace(".", "") for s in suffixes if s.startswith(".") and s not in (".PL", ".DU")})


def prpe_segment(
    word: str,
    prefixes: Sequence[str] = EGYPTIAN_PREFIXES,
    suffixes: Sequence[str] = EGYPTIAN_SUFFIXES,
) -> list[str]:
    """Greedy Prefix-Root-Postfix segmentation for a single word."""
    segments: list[str] = []
    remainder = word

    for p in sorted(prefixes, key=len, reverse=True):
        if remainder.startswith(p) and len(remainder) > len(p):
            segments.append(p)
            remainder = remainder[len(p):]
            break

    suffix_stack: list[str] = []
    changed = True
    while changed and len(remainder) > 1:
        changed = False
        for s in sorted(suffixes, key=len, reverse=True):
            if remainder.endswith(s) and len(remainder) > len(s):
                suffix_stack.insert(0, s)
                remainder = remainder[:-len(s)]
                changed = True
                break

    segments.append(remainder)
    segments.extend(suffix_stack)
    return segments


def prpe_boundaries(
    prefixes: Sequence[str] = EGYPTIAN_PREFIXES,
    suffixes: Sequence[str] = EGYPTIAN_SUFFIXES,
) -> Callable[[str], set[int]]:
    """Return a function mapping a word to its predicted internal boundary offsets."""
    def _cut(word: str) -> set[int]:
        segs = prpe_segment(word, prefixes, suffixes)
        out: set[int] = set()
        cursor = 0
        for seg in segs[:-1]:
            cursor += len(seg)
            out.add(cursor)
        return out
    return _cut


def pieces_from_cuts(cut_fn: Callable[[str], set[int]]) -> Callable[[str], list[str]]:
    """Convert a boundary-offset function into a word -> pieces segmenter."""
    def _seg(word: str) -> list[str]:
        cuts = sorted(o for o in cut_fn(word) if 0 < o < len(word))
        return [word[a:b] for a, b in zip([0] + cuts, cuts + [len(word)])]
    return _seg


def build_root_lexicon(lemmatizations: Iterable[str]) -> dict[str, set[int]]:
    """Map each de-notated training lemma to its internal TLA editorial cuts."""
    roots: dict[str, set[int]] = {}
    for line in lemmatizations:
        for field in line.split():
            lemma = field.split("|", 1)[1] if "|" in field else field
            if lemma.startswith("="):
                continue
            key = denotate(lemma).lower()
            if len(key) >= 2:
                roots.setdefault(key, project_boundaries(lemma, marker_cuts(lemma)))
    return roots


def prpe_root_boundaries(
    roots: dict[str, set[int]],
    suffixes: Sequence[str],
    internal_cuts: bool = True,
    fallback: bool = True,
) -> Callable[[str], set[int]]:
    """Strip suffixes only when the remainder matches a known training root."""
    sufs = sorted(suffixes, key=len, reverse=True)
    greedy = prpe_boundaries([], suffixes)

    def _analyse(word: str, depth: int = 0) -> tuple[str, list[str]] | None:
        if word in roots:
            return word, []
        if depth == 3:
            return None
        best: tuple[str, list[str]] | None = None
        for s in sufs:
            if word.endswith(s) and len(word) - len(s) >= 2:
                sub = _analyse(word[:-len(s)], depth + 1)
                if sub and (best is None or len(sub[1]) + 1 < len(best[1])):
                    best = (sub[0], sub[1] + [s])
        return best

    def _cut(word: str) -> set[int]:
        analysis = _analyse(word.lower())
        if analysis is None:
            return greedy(word) if fallback else set()
        stem, sfx = analysis
        cuts = set(roots[stem]) if internal_cuts else set()
        pos = len(stem)
        for s in sfx:
            cuts.add(pos)
            pos += len(s)
        return cuts

    return _cut


class PRPETokenizer:
    """Lightweight, zero-dependency PRPE tokenizer for Earlier Egyptian transliteration."""

    def __init__(
        self,
        prefixes: Sequence[str] = EGYPTIAN_PREFIXES,
        suffixes: Sequence[str] = EGYPTIAN_SUFFIXES,
        denotated: bool = False,
    ) -> None:
        self.prefixes = list(prefixes)
        self.suffixes = denotated_suffixes(suffixes) if denotated else list(suffixes)

    def tokenize(self, text: str) -> list[str]:
        tokens: list[str] = []
        for word in text.split():
            tokens.extend(prpe_segment(word, self.prefixes, self.suffixes))
        return tokens


def hybrid_cut_and_piece_fns(prpe_cut_fn: Callable[[str], set[int]], hf_tok):
    """Two-stage segmenter: PRPE morphological cuts followed by HF subword tokenization per chunk."""
    chunker = pieces_from_cuts(prpe_cut_fn)

    def seg_fn(word: str) -> list[str]:
        out: list[str] = []
        for ch in chunker(word):
            out.extend(hf_tok.encode(ch).tokens or [ch])
        return out

    def cut_fn(word: str) -> set[int]:
        cuts: set[int] = set()
        base = 0
        for i, ch in enumerate(chunker(word)):
            if i > 0:
                cuts.add(base)
            for (_, e) in hf_tok.encode(ch).offsets[:-1]:
                if 0 < e < len(ch):
                    cuts.add(base + e)
            base += len(ch)
        return cuts

    return cut_fn, seg_fn


def rare_stem_fallback_fns(
    prpe_cut_fn: Callable[[str], set[int]],
    corpus: Iterable[str],
    hf_tok,
    min_freq: int = 2,
):
    """Keep frequent PRPE chunks (>= ``min_freq``) intact; split hapax/unseen chunks via ``hf_tok``."""
    chunker = pieces_from_cuts(prpe_cut_fn)
    counts = Counter(ch for line in corpus for w in line.split() for ch in chunker(w))
    keep = {ch for ch, c in counts.items() if c >= min_freq}

    def seg_fn(word: str) -> list[str]:
        out: list[str] = []
        for ch in chunker(word):
            if ch in keep:
                out.append(ch)
            else:
                out.extend(hf_tok.encode(ch).tokens or [ch])
        return out

    def cut_fn(word: str) -> set[int]:
        cuts: set[int] = set()
        base = 0
        for i, ch in enumerate(chunker(word)):
            if i > 0:
                cuts.add(base)
            if ch not in keep:
                for (_, e) in hf_tok.encode(ch).offsets[:-1]:
                    if 0 < e < len(ch):
                        cuts.add(base + e)
            base += len(ch)
        return cuts

    return cut_fn, seg_fn
