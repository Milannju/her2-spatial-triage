# HER2-Spatial-Triage

Reproducible code, harmonized statistical tables, and publication figures for:

> **Genome-Wide Spatial Reproducibility and Single-Biopsy 17q12 Stratification for De-Escalated Anti-HER2 ADC Therapy Across Six Clinical Trials**  
> Lan Mi (Independent Researcher, Suzhou, China)

## Overview

We harmonized pre-treatment tumor transcriptomes across **689 HER2-positive breast cancer patients from six independent neoadjuvant clinical cohorts spanning four expression platforms**:

| Cohort | GEO Accession | Platform | HER2+ (*n*) | pCR (*n*, %) | Design |
|---|---|---|---:|---:|---|
| I-SPY2 | `GSE194040` | Agilent 44K | 245 | 113 (46.1%) | 6 randomized anti-HER2 arms (incl. taxane-sparing T-DM1+P→AC vs THP→AC) |
| NCT02326974 | `GSE243375` | Illumina RNA-seq (TMM) | 129 | 64 (49.6%) | Chemo-free T-DM1+P ×6 (**108 paired multi-region pre-tx tumors**) |
| transNOAH | `GSE50948` | Affymetrix GPL570 | 114 | 44 (38.6%) | Randomized CT+Trastuzumab (*n*=63) vs CT alone (*n*=51) |
| CHER-LOB | `GSE66305` | Affymetrix GPL570 | 88 | 27 (30.7%) | Randomized H vs L vs H+L |
| Multi-Center NAC | `GSE163882` | Illumina RNA-seq (TPM) | 63 | 29 (46.0%) | Multi-center neoadjuvant biopsy cohort |
| HTIC | `GSE37946` | Affymetrix GPL96 | 50 | 27 (54.0%) | Neoadjuvant Trastuzumab + chemotherapy |

### Key Findings
- **Genome-wide spatial fragility**: Across 108 paired multi-region tumors, 81.9% of 11,541 common genes show poor spatial concordance (*r* < 0.70; median *r* = 0.562), explaining why 200-gene ML models suffer a 23.1% clinical flip rate and inferior cross-trial generalization (*P* = 0.009).
- **Module-level HER2DX audit & SpaHER2**: HER2DX Proliferation is spatially noisy (ICC = 0.560) and directionally inverted under chemo-free T-DM1+P (AUROC = 0.371). Pruning proliferation yields **SpaHER2** (ICC = 0.871, flip rate 13.0%, 33% smaller site-to-site AUROC swing, pooled LOTO AUROC = 0.7028 across *n* = 638).
- **Single-biopsy virtual heterogeneity rule-out**: A 6-gene *17q12* amplicon score detects pathological spatial HER2 heterogeneity (0/14 pCR) from a single biopsy core (Site 1 AUROC = 0.943; Site 2 = 0.882; 100% sensitivity and 100% NPV at the bottom-33% cutoff) and identifies ~67% of HER2+ patients achieving equivalent pCR under taxane-sparing T-DM1+P (77.1%) versus THP (76.9%) in randomized I-SPY2.
- **Public dataset QC alert**: Documents a library-preparation housekeeping shift (*ACTB* +4.08, *GAPDH* +3.34 log₂-CPM) between pre- and post-treatment columns in public `GSE243375`.

## Repository Structure

```text
├── src/
│   ├── download_geo_data.sh          # Sequentially download & gzip-verify all 6 public GEO cohorts
│   ├── run_full_clinical_study.py    # End-to-end harmonization, spatial atlas, LOTO, interactions & DCA
│   └── generate_clinical_figures.py  # Regenerate all 4 publication figures (300 DPI PNG + vector PDF)
├── results/                          # Exact harmonized statistical tables backing the manuscript
└── figures/                          # Publication-ready figures (fig1–fig4 in PNG & PDF)
```

## Quick Reproduction

```bash
# 1. Install dependencies (Python >= 3.11)
uv sync   # or: pip install -e .

# 2. Download public GEO clinical datasets (~180 MB total, no controlled access required)
bash src/download_geo_data.sh

# 3. Run full 6-cohort statistical pipeline (n = 689)
uv run python src/run_full_clinical_study.py

# 4. Regenerate all 4 figures (PNG + PDF)
uv run python src/generate_clinical_figures.py
```

## License

MIT License. See [LICENSE](LICENSE).
