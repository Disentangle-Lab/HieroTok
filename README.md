# HieroTok

[![CI](https://github.com/Disentangle-Lab/HieroTok/actions/workflows/ci.yml/badge.svg)](https://github.com/Disentangle-Lab/HieroTok/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24618798.svg)](https://doi.org/10.5281/zenodo.24618798)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-475569.svg)](LICENSE)

**Morphological & Multimodal Hieroglyphic Tokenization Benchmark for Earlier Egyptian**

**Author:** Maria Contreras ([Disentangle Lab](https://github.com/Disentangle-Lab)) ([@macmaky](https://www.kaggle.com/macmaky))  
**Companion work:** [QuechuaTok](https://github.com/Disentangle-Lab/QuechuaTok) ([arXiv:2606.23943](https://arxiv.org/abs/2606.23943))  
**Dataset:** [`thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium`](https://huggingface.co/datasets/thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium) (CC-BY-SA 4.0 — 12,773 Old/Middle Kingdom sentences, 70,267 word tokens, 8,868 unique de-notated source sentences for MT, 1,337 distinct hieroglyphic signs)

---

## Key Findings

Extending the [QuechuaTok](https://github.com/Disentangle-Lab/QuechuaTok) framework to **Earlier Egyptian** across intrinsic morphological boundary recovery, **POS tagging (`UPOS`)**, and **Earlier Egyptian → German Machine Translation** (validated across **10 matched seeds** with Holm-Bonferroni corrected paired t-tests and Wilcoxon signed-rank tests), HieroTok establishes three main results:

1. **Intrinsic boundary accuracy does not predict downstream performance on bare consonantal transliteration.**  
   On de-notated TLA text (`.` / `=` / `.PL` / `.DU` removed), rule-based **`PRPE v4 + roots`** dominates intrinsic segmentation (**F1 = `0.894`** vs. `0.189` for `WordPiece 2000`), yet lags on both POS and MT (`F1` vs. OOV POS acc: Spearman $\rho = 0.27, p = 0.358$). What drives OOV POS accuracy is **subword piece coverage** (`oov words with an unseen piece`: **$\rho = -0.75, p = 0.002$**): pure PRPE leaves `60.8%` of OOV words with an `<unk>` stem.
2. **Solving PRPE's OOV bottleneck rescues most of the gap, but still does not beat data-driven subwords.**  
   Chaining `WordPiece 2000` inside PRPE chunks (**`PRPE v4 + roots -> WP 2000`**) preserves `F1_all = 0.844`, cuts unseen OOV pieces from `60.8% → 2.5%`, and rescues **`+6.74 pp` OOV POS accuracy** ($p_{\text{Wilcoxon-Holm}} = 0.0117$) and **`+1.12 chrF` unseen-word MT** ($p_{\text{Wilcoxon-Holm}} = 0.0156$). Even after equalizing OOV coverage, however, pure `WordPiece 2000` (POS) and `Morfessor` (MT) remain ahead on unimodal transliteration.
3. **The real leap is multimodal — bringing in the hieroglyphic script.**  
   - **Causal double dissociation in hieroglyphs:** Unimodal hieroglyphs already outperform transliteration on OOV POS (`+3.04 pp`, 10/10 seeds, $p_{\text{Wilcoxon-Holm}} = 0.0098$). Mechanistic ablations prove why: dropping the *first* (phonetic) sign hurts overall accuracy more (`0.816` vs. `0.835`), whereas dropping the *last* (determinative) sign crashes OOV accuracy by **`-8.29 pp`** ($p_{\text{Holm}} = 0.0228$) — worse than feeding **only the final sign** (`0.625`, which by itself achieves `0.687` on OOV `PROPN` vs. `0.658` for full glyphs). Removing cartouches does *not* hurt OOV accuracy (`0.692`).
   - **Multimodal fusion wins 10/10 seeds across every POS and MT metric ($p_{\text{Wilcoxon-Holm}} \le 0.0098$):**
     - **POS:** Adding just **one token** — the word-final hieroglyphic sign (**`MM: translit (WP2k) + final sign`**) — jumps overall accuracy to **`0.9234`** (**`+1.14 pp`**) and OOV accuracy to **`0.7274`** (**`+6.32 pp`**); full `MM: translit (WP2k) + glyphs (Uni2k)` reaches **`0.7353`** (**`+7.10 pp`** OOV).
     - **MT:** **`MM: translit (WP2k) + glyphs (WP4k)`** reaches **`32.12 chrF`** (**`+1.77`**, **`11.11 BLEU`** vs. `9.39`) and **`26.84` unseen-word chrF** (**`+1.40`**), beating `+ final sign` (`31.07`) by another `+1.05 chrF` as internal logograms disambiguate vowel-less consonantal homophones.

---

## Results Summary

### Phase 1 — Transliteration Tokenizers & Hybrid Ablation (10 Seeds, De-notated)

| System (`n = 10` seeds) | Intrinsic `F1_all` | OOV Unseen Piece | POS `acc` | POS `oov_acc` | MT `chrF` | MT `chrF unseen` |
|---|---:|---:|---:|---:|---:|---:|
| **`WordPiece 2000`** | `0.189` | `1.9%` | **`0.9098 ± 0.0039`** | **`0.6585 ± 0.0221`** | `30.26 ± 0.88` | `25.24 ± 0.99` |
| **`Morfessor`** | `0.319` | `1.4%` | `0.9065 ± 0.0038` | `0.6436 ± 0.0237` | **`30.68 ± 0.62`** | **`25.55 ± 0.94`** |
| `PRPE v4 + roots -> WP 2000` *(hybrid)* | `0.844` | `2.5%` | `0.9031 ± 0.0040` | `0.6478 ± 0.0205` | `29.76 ± 0.57` | `24.68 ± 0.65` |
| `Unigram 500` | `0.341` | `0.4%` | `0.8725 ± 0.0044` | `0.6558 ± 0.0223` | `29.16 ± 0.70` | `24.63 ± 0.96` |
| `Word (no split)` | `0.000` | `100.0%` | `0.9049 ± 0.0031` | `0.5472 ± 0.0493` | `29.93 ± 0.80` | `23.56 ± 1.28` |
| `PRPE v4 + roots` | **`0.894`** | `60.8%` | `0.9013 ± 0.0026` | `0.5805 ± 0.0379` | `29.43 ± 0.51` | `23.56 ± 0.67` |
| `PRPE v4` | `0.609` | `58.5%` | `0.8882 ± 0.0040` | `0.5984 ± 0.0304` | `28.83 ± 0.78` | `23.37 ± 1.07` |

### Phase 2B — Mechanistic Determinative & Cartouche Ablation (5 Seeds, `glyphs | Unigram 2000`)

| Ablation | Overall POS `acc` | OOV `unseen translit` | $\Delta$ OOV (`p_ttest_holm`) | `NOUN` OOV | `PROPN` OOV | `VERB` OOV |
|---|---:|---:|---:|---:|---:|---:|
| `Full glyphs` | `0.8828` | `0.6877` | — | `0.768` | `0.658` | `0.705` |
| `No cartouches` | `0.8853` | **`0.6915`** | `+0.37 pp` (`0.569`) | `0.766` | `0.666` | `0.707` |
| `No empirical determinatives` (77 train signs) | `0.8770` | `0.6694` | `-1.83 pp` (`0.509`) | `0.772` | `0.606` | `0.692` |
| `Drop first sign (len>=2)` *(positional control)* | **`0.8162`** | `0.6563` | `-3.14 pp` (`0.280`) | `0.757` | `0.602` | `0.680` |
| `Drop last sign (len>=2)` | `0.8353` | **`0.6048`** | **`-8.29 pp` (`0.0228`)** | `0.727` | `0.540` | `0.601` |
| `Final sign only` | `0.7887` | `0.6248` | `-6.29 pp` (`0.0228`) | `0.720` | **`0.687`** | `0.539` |

![Phase 2A Glyph Vocab Sweep](figures/phase2a_glyph_vocab_sweep.png)
![Phase 2B Determinative Ablation](figures/phase2b_determinative_ablation.png)

### Phase 2D — Multimodal Fusion Confirmation (10 Seeds, Mean $\pm$ 95% CI)

**POS Tagging (`UPOS`, vs. `Unimodal: translit (WP2k)`):**

| System | Overall `acc` | $\Delta$ acc (`p_wilc_holm`) | OOV `unseen translit` | $\Delta$ OOV (`p_wilc_holm`) | `OOV both` |
|---|---:|---:|---:|---:|---:|
| **`MM: translit (WP2k) + final sign`** | **`0.9234 ± 0.0015`** | **`+1.14 pp` (`0.0098`)** | `0.7274 ± 0.0139` | **`+6.32 pp` (`0.0098`)** | `0.7239` |
| **`MM: translit (WP2k) + glyphs (Uni2k)`** | `0.9218 ± 0.0018` | **`+0.97 pp` (`0.0098`)** | **`0.7353 ± 0.0223`** | **`+7.10 pp` (`0.0098`)** | **`0.7339`** |
| `MM: translit (WP2k) + glyphs (WP4k)` | `0.9219 ± 0.0021` | **`+0.98 pp` (`0.0098`)** | `0.7253 ± 0.0135` | **`+6.10 pp` (`0.0098`)** | `0.7214` |
| `Unimodal: glyphs (Uni2k)` | `0.8831 ± 0.0024` | `-2.90 pp` (`0.0098`) | `0.6947 ± 0.0099` | **`+3.04 pp` (`0.0098`)** | `0.6941` |
| `Unimodal: glyphs (WP4k)` | `0.8914 ± 0.0020` | `-2.07 pp` (`0.0098`) | `0.6910 ± 0.0093` | `+2.67 pp` (`0.0137`) | `0.6902` |
| `Unimodal: translit (WP2k)` | `0.9121 ± 0.0027` | — | `0.6643 ± 0.0137` | — | `0.6614` |

**Machine Translation (Earlier Egyptian → German, 8,868 unique sources):**

| System | `chrF` | $\Delta$ chrF (`p_wilc_holm`) | `BLEU` | `chrF unseen` | $\Delta$ unseen (`p_wilc_holm`) |
|---|---:|---:|---:|---:|---:|
| **`MM: translit (WP2k) + glyphs (WP4k)`** | **`32.12 ± 0.65`** | **`+1.77` (`0.0078`)** | **`11.11`** | **`26.84 ± 1.01`** | **`+1.40` (`0.0078`)** |
| **`MM: translit (WP2k) + glyphs (Uni2k)`** | `31.72 ± 0.56` | **`+1.37` (`0.0078`)** | `10.25` | `26.47 ± 0.72` | **`+1.04` (`0.0078`)** |
| **`MM: translit (WP2k) + final sign`** | `31.07 ± 0.70` | **`+0.72` (`0.0195`)** | `10.13` | `26.09 ± 0.59` | **`+0.65` (`0.0371`)** |
| `Unimodal: translit (WP2k)` | `30.35 ± 0.45` | — | `9.39` | `25.44 ± 0.64` | — |
| `Unimodal: glyphs (WP4k)` | `29.36 ± 0.39` | `-0.99` (`0.0078`) | `8.89` | `24.38 ± 0.53` | `-1.06` (`0.0078`) |

![Phase 2D Multimodal 10-Seed Confirmation](figures/phase2d_multimodal_10seed.png)

---

## Install & Quickstart

Base install is pure Python with zero heavy dependencies:

```bash
pip install "git+https://github.com/Disentangle-Lab/HieroTok.git"
```

For running full training & evaluation experiments (`torch`, `tokenizers`, `morfessor`, `sacrebleu`, `datasets`, `scipy`):

```bash
pip install -e ".[experiments]"
```

```python
from hierotok import PRPETokenizer, SignEncoder, denotate

# Morphological PRPE tokenization (TLA v4 orthography)
tok = PRPETokenizer()
tok.tokenize("ḥnq.t sḏm.n =f")
# ['ḥnq', '.t', 'sḏm', '.n', '=f']

# Bijective 1-char-per-sign encoding for Unicode + <g>CODE</g> hieroglyphs
enc = SignEncoder()
encoded = enc.encode_word("<g>M12B</g> 𓅓 𓏐𓏒")
assert enc.decode_word(encoded) == "<g>M12B</g> 𓅓 𓏐𓏒"
```

---

## Repository Structure

```text
HieroTok/
├── hierotok/                                   # Reusable Python package
│   ├── orthography.py                          # TLA de-notation, PUA SignEncoder, determinative ablations
│   ├── prpe.py                                 # PRPE v4 lexicon, root-lexicon PRPE, hybrid PRPE->subword
│   ├── metrics.py                              # De-notated gold tiers, boundary P/R/F1, Holm-Bonferroni
│   └── models.py                               # Multimodal SubwordTagger (POS) & Seq2Seq Transformer (MT)
├── notebooks/                                  # Executed end-to-end notebooks with saved outputs
│   ├── 01_phase0_phase1_transliteration.ipynb  # EDA, MBA, de-notated benchmark, POS/MT & OOV coverage
│   ├── 02_phase2_hieroglyphs_multimodal.ipynb  # Exp 2A (vocab sweep), 2B (ablations), 2C (glyph MT), 2D
│   └── 03_final_10seed_confirmation.ipynb      # 10-seed Phase 1 hybrid/core & Phase 2 multimodal + stats
├── results/                                    # Per-seed CSV tables (473 total runs across Phases 1–2)
│   ├── phase1_pos_10seeds.csv                  # 80 runs (7 core × 10 seeds + 2 extra hybrids × 5 seeds)
│   ├── phase1_mt_10seeds.csv                   # 80 runs (7 core × 10 seeds + 2 extra hybrids × 5 seeds)
│   ├── phase2a_glyph_vocab_5seeds.csv          # 110 runs (vocab sweep 1500–8000)
│   ├── phase2b_determinative_ablation_5seeds.csv # 60 runs (6 ablations × 2 tokenizers × 5 seeds)
│   ├── phase2c_glyph_mt_3seeds.csv             # 33 runs (unimodal glyph vs translit MT)
│   ├── phase2d_multimodal_pos_10seeds.csv      # 60 runs (multimodal POS, 10 seeds)
│   └── phase2d_multimodal_mt_10seeds.csv       # 50 runs (multimodal MT, 10 seeds)
├── tests/
│   └── test_hierotok.py                        # Unit tests for orthography, PRPE, metrics & results CSVs
├── figures/                                    # Exported PNG figures from executed notebooks
├── .github/workflows/ci.yml                    # GitHub Actions CI (Python 3.10 & 3.12)
├── CITATION.cff
├── LICENSE                                     # Apache-2.0
├── pyproject.toml
└── requirements.txt
```

---

## Citation & License

Code and benchmark artifacts are released under the **Apache License 2.0**. The underlying Earlier Egyptian corpus is from the *Thesaurus Linguae Aegyptiae* (`thesaurus-linguae-aegyptiae/tla-Earlier_Egyptian_original-v18-premium`, CC-BY-SA 4.0).

```bibtex
@software{contreras2026hierotok,
  author       = {Contreras, Maria},
  title        = {{HieroTok}: Morphological and Multimodal Hieroglyphic Tokenization Benchmark for Earlier Egyptian},
  version      = {1.0.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24618798},
  url          = {https://doi.org/10.5281/zenodo.24618798}
}
```
