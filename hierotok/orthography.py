"""TLA Earlier Egyptian orthography, de-notation, and hieroglyphic sign encoding."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

# Editorial notation added by TLA editors: '.' / '=' boundaries and PL/DU number tags.
_NOTATION_RE = re.compile(r"\.?(?:PL|DU)|[.=]")

# A hieroglyphic sign token in TLA: either <g>CODE</g> (with optional variation selector)
# or a single Unicode character (with optional variation selector).
_SIGN_RE = re.compile(r"<g>[^<]*</g>[\ufe00-\ufe0f]?|[^\s][\ufe00-\ufe0f]?")

# Unicode Egyptian Hieroglyph cartouche enclosure signs (opening/closing variants).
CARTOUCHE_CHARS = {"\U00013379", "\U0001337a", "\U0001337b", "\U0001337c"}


def clean_translit(text: str) -> str:
    """Remove editorial restoration parentheses from TLA transliteration."""
    return text.replace("(", "").replace(")", "")


def denotate(word: str) -> str:
    """Strip TLA editorial boundary markers ('.', '=') and PL/DU tags."""
    return _NOTATION_RE.sub("", word)


def _keep_mask(word: str) -> list[int]:
    keep = [1] * len(word)
    for m in _NOTATION_RE.finditer(word):
        for i in range(m.start(), m.end()):
            keep[i] = 0
    return keep


def marker_cuts(word: str) -> set[int]:
    """Return every word-internal editorial marker offset ('.' or '=')."""
    return {i for i, c in enumerate(word) if c in ".=" and i > 0}


def project_boundaries(word: str, offsets: set[int]) -> set[int]:
    """Project offsets from notated TLA coordinates into de-notated coordinates."""
    keep = _keep_mask(word)
    n = sum(keep)
    return {p for p in (sum(keep[:o]) for o in offsets) if 0 < p < n}


class SignEncoder:
    """Bijective 1-char-per-sign encoder for TLA hieroglyphic strings.

    Single-code-point Unicode hieroglyphs keep their own character; multi-character
    ``<g>CODE</g>`` placeholders and sign + variation-selector pairs are assigned
    Private Use Area code points (``U+E000+``) so any character-based subword
    tokenizer (BPE, WordPiece, Unigram, Morfessor) works directly on sign sequences.
    """

    def __init__(self, pua_start: int = 0xE000) -> None:
        self._pua_start = pua_start
        self.sign_to_char: dict[str, str] = {}
        self.char_to_sign: dict[str, str] = {}

    def encode_word(self, word: str) -> str:
        out: list[str] = []
        for sign in _SIGN_RE.findall(word):
            if len(sign) > 1 and sign not in self.sign_to_char:
                ch = chr(self._pua_start + len(self.sign_to_char))
                self.sign_to_char[sign] = ch
                self.char_to_sign[ch] = sign
            out.append(self.sign_to_char.get(sign, sign))
        return "".join(out)

    def decode_word(self, encoded: str) -> str:
        return "".join(self.char_to_sign.get(c, c) for c in encoded)


def find_empirical_determinatives(
    glyph_sentences: Iterable[list[str]],
    min_count: int = 5,
    min_final_rate: float = 0.80,
) -> set[str]:
    """Identify signs occurring word-finally >= ``min_final_rate`` in multi-sign words."""
    tot: Counter[str] = Counter()
    fin: Counter[str] = Counter()
    for words in glyph_sentences:
        for w in words:
            if len(w) < 2:
                continue
            for c in w:
                tot[c] += 1
            fin[w[-1]] += 1
    return {c for c, n in tot.items() if n >= min_count and fin[c] / n >= min_final_rate}


def transform_glyph_word(
    word: str,
    mode: str,
    empirical_determinatives: set[str] | None = None,
    encoder: SignEncoder | None = None,
) -> str:
    """Apply Phase 2B mechanistic ablations to an encoded hieroglyphic word."""
    if mode == "Full glyphs":
        return word
    if mode == "No cartouches":
        decode = encoder.decode_word if encoder is not None else (lambda s: s)
        out = "".join(c for c in word if decode(c)[:1] not in CARTOUCHE_CHARS)
        return out or word
    if mode == "No empirical determinatives":
        emp = empirical_determinatives or set()
        end = len(word)
        while end > 1 and word[end - 1] in emp:
            end -= 1
        return word[:end]
    if mode == "Drop last sign (len>=2)":
        return word[:-1] if len(word) >= 2 else word
    if mode == "Drop first sign (len>=2)":
        return word[1:] if len(word) >= 2 else word
    if mode == "Final sign only":
        return word[-1:]
    raise ValueError(f"Unknown ablation mode: {mode}")
