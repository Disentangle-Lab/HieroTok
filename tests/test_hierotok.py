"""Unit tests for the HieroTok package and archived benchmark results."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest

from hierotok import (
    CARTOUCHE_CHARS,
    PRPETokenizer,
    SignEncoder,
    build_gold_items,
    build_root_lexicon,
    clean_translit,
    denotate,
    denotated_suffixes,
    find_empirical_determinatives,
    holm_adjust,
    marker_cuts,
    pieces_from_cuts,
    project_boundaries,
    prpe_boundaries,
    prpe_root_boundaries,
    prpe_segment,
    score_boundaries,
    transform_glyph_word,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_denotation_and_boundary_projection():
    assert clean_translit("(w)s\ua7bdr") == "ws\ua7bdr"
    assert denotate("\u1e25nq.t") == "\u1e25nqt"
    assert denotate("k\ua723.PL") == "k\ua723"
    assert denotate("s\u1e0fm.n=f") == "s\u1e0fmnf"

    # Boundary before '.t' projects to offset 3 in 'ḥnqt'
    assert marker_cuts("\u1e25nq.t") == {3}
    assert project_boundaries("\u1e25nq.t", {3}) == {3}
    # Cut before '.PL' disappears because PL is removed
    assert project_boundaries("k\ua723.PL", {2}) == set()


def test_sign_encoder_bijective_roundtrip():
    enc = SignEncoder()
    samples = [
        "<g>M12B</g>",
        "\U00013379\U000130F9\U00013216\U000131CB\U000132F4\U0001337A",
        "\U00013000\ufe00\U00013001",
    ]
    for s in samples:
        code = enc.encode_word(s)
        assert enc.decode_word(code) == s
    # '<g>M12B</g>' must map to a single PUA character
    assert len(enc.encode_word("<g>M12B</g>")) == 1


def test_determinative_and_cartouche_ablations():
    enc = SignEncoder()
    cartouche_word = enc.encode_word("\U00013379\U000130F9\U00013216\U0001337A")
    no_cart = transform_glyph_word(cartouche_word, "No cartouches", encoder=enc)
    assert all(ch not in CARTOUCHE_CHARS for ch in no_cart)
    assert len(no_cart) == 2

    # Empirical determinative detection: 'D' always appears last (>= 80%, count >= 5)
    sents = [[f"a{i}D" for i in range(6)]]
    emp = find_empirical_determinatives(sents, min_count=5, min_final_rate=0.80)
    assert "D" in emp
    assert transform_glyph_word("abD", "No empirical determinatives", emp) == "ab"
    assert transform_glyph_word("abc", "Drop last sign (len>=2)") == "ab"
    assert transform_glyph_word("abc", "Drop first sign (len>=2)") == "bc"
    assert transform_glyph_word("abc", "Final sign only") == "c"
    assert transform_glyph_word("x", "Drop last sign (len>=2)") == "x"


def test_prpe_and_root_lexicon():
    assert prpe_segment("\u1e25nq.t") == ["\u1e25nq", ".t"]
    tok = PRPETokenizer()
    assert tok.tokenize("\u1e25nq.t s\u1e0fm.n =f") == ["\u1e25nq", ".t", "s\u1e0fm", ".n", "=f"]

    roots = build_root_lexicon(["110300|\u1e25nq.t 90880|s\u1e0fm"])
    assert roots["\u1e25nqt"] == {3}
    assert roots["s\u1e0fm"] == set()

    sufs = denotated_suffixes()
    cut_fn = prpe_root_boundaries(roots, sufs, internal_cuts=True, fallback=False)
    assert pieces_from_cuts(cut_fn)("\u1e25nqt") == ["\u1e25nq", "t"]
    assert pieces_from_cuts(cut_fn)("s\u1e0fmn") == ["s\u1e0fm", "n"]

    cut_no_int = prpe_root_boundaries(roots, sufs, internal_cuts=False, fallback=False)
    assert pieces_from_cuts(cut_no_int)("\u1e25nqt") == ["\u1e25nqt"]


def test_gold_builder_and_boundary_scoring():
    trans = ["\u1e25nq.t s\u1e0fm.n =f"]
    lemmas = ["110300|\u1e25nq.t 90880|s\u1e0fm 10050|=f"]
    items = build_gold_items(trans, lemmas)
    # '=f' is skipped; 'ḥnq.t' has 0 inflection cuts and 1 all-marker cut; 'sḏm.n' has 1 cut in both
    assert len(items) == 2
    assert items[0][2]["inflection"] == set()
    assert items[0][2]["all markers"] == {3}
    assert items[1][2]["inflection"] == {3}
    assert items[1][2]["all markers"] == {3}

    perfect_all = score_boundaries(lambda w: {3}, items, condition="denotated")
    assert perfect_all["all markers"]["F1"] == pytest.approx(1.0)
    assert perfect_all["inflection"]["R"] == pytest.approx(1.0)


def test_holm_adjust_preserves_nan_and_bounds():
    adj = holm_adjust([0.002, float("nan"), 0.02, 0.5])
    assert math.isnan(adj[1])
    assert adj[0] == pytest.approx(0.006)
    assert adj[2] == pytest.approx(0.04)
    assert adj[3] == pytest.approx(0.5)


def test_archived_results_csv_integrity():
    expected = {
        "phase1_pos_10seeds.csv": 80,
        "phase1_mt_10seeds.csv": 80,
        "phase2a_glyph_vocab_5seeds.csv": 110,
        "phase2b_determinative_ablation_5seeds.csv": 60,
        "phase2c_glyph_mt_3seeds.csv": 33,
        "phase2d_multimodal_pos_10seeds.csv": 60,
        "phase2d_multimodal_mt_10seeds.csv": 50,
    }
    res_dir = REPO_ROOT / "results"
    for fname, n_rows in expected.items():
        path = res_dir / fname
        assert path.exists(), f"Missing {path}"
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == n_rows, f"{fname}: got {len(rows)} rows, expected {n_rows}"

    # Verify headline 10-seed multimodal POS & MT means
    with (res_dir / "phase2d_multimodal_pos_10seeds.csv").open("r", encoding="utf-8") as f:
        mm_pos = [float(r["acc"]) for r in csv.DictReader(f) if r["system"] == "MM: translit (WP2k) + final sign"]
    assert len(mm_pos) == 10
    assert sum(mm_pos) / len(mm_pos) == pytest.approx(0.9234, abs=1e-3)

    with (res_dir / "phase2d_multimodal_mt_10seeds.csv").open("r", encoding="utf-8") as f:
        mm_mt = [float(r["chrF"]) for r in csv.DictReader(f) if r["system"] == "MM: translit (WP2k) + glyphs (WP4k)"]
    assert len(mm_mt) == 10
    assert sum(mm_mt) / len(mm_mt) == pytest.approx(32.12, abs=0.05)
