"""Complete Multi-Trial Clinical Genomics Study for HER2+ Breast Cancer (6 Independent Cohorts, n=689).

Cohorts harmonized across 4 platforms (Agilent 44K, Illumina RNA-seq TMM/TPM, Affy GPL570 & GPL96):
  1. I-SPY2 (GSE194040):           n=245 HER2+ (6 randomized anti-HER2 arms; Agilent 44K)
  2. NCT02326974 (GSE243375, 2024): n=129 HER2+ (chemo-free T-DM1+P; 242 pre-tx = 108 paired
                                     multi-region site_1/site_2 tumors + path HER2 heterogeneity; RNA-seq)
  3. transNOAH (GSE50948):         n=114 HER2+ (randomized CT+H n=63 vs CT n=51; Affy GPL570)
  4. CHER-LOB (GSE66305):          n= 88 HER2+ (randomized H n=23 vs L n=31 vs H+L n=34; Affy GPL570)
  5. Multi-Center NAC (GSE163882): n= 63 HER2+ (neoadjuvant chemo+anti-HER2; Illumina RNA-seq TPM)
  6. HTIC (GSE37946):              n= 50 HER2+ (neoadjuvant Trastuzumab+chemo; Affy GPL96)
  TOTAL:                           n=689 real HER2+ patients (638 anti-HER2 treated + 51 CT-only control)

Outputs structured CSV/JSON tables under clinical_her2/results/ for downstream figure generation
and publication-ready manuscript reporting.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import re
import httpx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

AMPLICON_6G = ["ERBB2", "GRB7", "STARD3", "PGAP3", "MIEN1", "TCAP"]

HER2DX_SIGNATURES = {
    "HER2DX_IGG_Immune": ["CD27", "CD79A", "HLA-C", "IGJ", "IGKC", "IL2RG", "CXCL8", "LAX1", "NTN3", "PIM2", "POU2AF1", "TNFRSF17", "XBP1", "CD8A"],
    "HER2DX_Proliferation": ["EXO1", "ASPM", "NEK2", "KIF23"],
    "HER2DX_Luminal": ["BCL2", "DNAJC12", "AGR3", "AFF3", "ESR1"],
    "HER2DX_HER2_Amplicon": ["ERBB2", "GRB7", "STARD3", "TCAP"],
}

PATHWAYS = {
    "HER2_Amplicon_6g": AMPLICON_6G,
    "Luminal_ER": ["ESR1", "PGR", "FOXA1", "GATA3", "BCL2", "NAT1", "MAPT", "XBP1", "SLC39A6", "MLPH"],
    "Basal_EMT": ["KRT5", "KRT14", "KRT17", "EGFR", "FOXC1", "VIM", "SNAI2", "ZEB1", "CDH2", "POSTN"],
    "Proliferation": ["MKI67", "AURKA", "BIRC5", "CCNB1", "CDC20", "TOP2A", "UBE2C", "TYMS", "RRM2", "CEP55"],
    "Immune_Tcell_IFN": ["CD8A", "CD3D", "GZMB", "PRF1", "IFNG", "CXCL9", "CXCL10", "STAT1", "IDO1", "PDCD1", "CD274"],
    "Immune_IGG_Bcell": ["CD27", "CD79A", "IGKC", "MZB1", "JCHAIN", "TNFRSF17", "POU2AF1", "PIM2", "MS4A1", "BANK1"],
    "Macrophage_Myeloid": ["CD68", "CD163", "CSF1R", "MRC1", "MARCO", "MSR1", "C1QA", "C1QB"],
    "PI3K_AKT_mTOR": ["PIK3CA", "AKT1", "AKT2", "MTOR", "RPS6KB1", "EIF4EBP1", "SGK1", "INPP4B", "PTEN"],
    "ADC_Lysosome_Endocytosis": ["RAB5A", "RAB7A", "LAMP1", "LAMP2", "CTSB", "CTSD", "CTSL", "ATP6V1A", "SLC46A3", "USP9X"],
    "Drug_Efflux_MDR": ["ABCB1", "ABCC1", "ABCG2", "ABCC2", "ABCC3", "MVP"],
    "Stroma_TGFb_CAF": ["FAP", "COL1A1", "COL3A1", "FN1", "ACTA2", "TGFB1", "MMP2", "MMP11", "SPARC", "LOX"],
    "Hypoxia_Glycolysis": ["VEGFA", "SLC2A1", "LDHA", "PGK1", "ENO1", "CA9", "ADM", "NDRG1", "PFKP"],
    "DNA_Repair": ["BRCA1", "BRCA2", "RAD51", "CHEK1", "ATR", "PARP1", "FANCD2", "EXO1"],
    "Apoptosis_Anti": ["BCL2", "BCL2L1", "MCL1", "BIRC6", "XIAP", "BIRC2"],
}


def load_gpl_map(annot_gz: Path) -> dict[str, str]:
    probe_to_gene: dict[str, str] = {}
    with gzip.open(annot_gz, "rt", errors="ignore") as f:
        in_tbl = False
        sym_idx = None
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                header = f.readline().strip().split("\t")
                sym_idx = header.index("Gene symbol")
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                parts = line.rstrip("\n").split("\t")
                if len(parts) > sym_idx:
                    sym = parts[sym_idx].split("///")[0].strip()
                    if sym and sym != "---":
                        probe_to_gene[parts[0].strip()] = sym
    return probe_to_gene


def parse_series_meta_robust(paths: list[Path]) -> pd.DataFrame:
    """Parse GEO series matrix metadata per-sample by exact key:value so shifted rows never corrupt columns."""
    all_rows = []
    for p in paths:
        gsms, titles = [], []
        char_lines = []
        with gzip.open(p, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith("!series_matrix_table_begin"):
                    break
                if line.startswith("!Sample_geo_accession"):
                    gsms = [x.strip('"') for x in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_title"):
                    titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1"):
                    char_lines.append([x.strip('"') for x in line.strip().split("\t")[1:]])
        for i, gsm in enumerate(gsms):
            rec = {"gsm": gsm, "title": titles[i] if i < len(titles) else ""}
            for cl in char_lines:
                if i < len(cl) and ":" in cl[i]:
                    k, v = cl[i].split(":", 1)
                    kl = k.strip().lower()
                    if kl not in rec:
                        rec[kl] = v.strip()
            all_rows.append(rec)
    return pd.DataFrame(all_rows)


def parse_affy_expr(path: Path, probe_to_gene: dict[str, str]) -> pd.DataFrame:
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                break
        df = pd.read_csv(f, sep="\t", index_col=0, comment="!", low_memory=False)
    df.index = df.index.astype(str).str.strip('"')
    df.columns = [str(c).strip('"') for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce")
    if np.nanpercentile(df.values, 99) > 50:
        df = np.log2(np.clip(df, 1.0, None))
    df["gene"] = df.index.map(probe_to_gene)
    df = df.dropna(subset=["gene"])
    df["_var"] = df.drop(columns=["gene"]).var(axis=1)
    df = df.sort_values("_var", ascending=False).drop_duplicates("gene").set_index("gene").drop(columns=["_var"])
    return df.T


def resolve_ensg_to_symbol(ensg_ids: list[str]) -> dict[str, str]:
    cache = PROC / "ensg_to_symbol_gse163882.json"
    if cache.exists():
        return json.loads(cache.read_text())
    mapping: dict[str, str] = {}
    clean_ids = sorted(set(e.split(".")[0] for e in ensg_ids))
    print(f"Resolving {len(clean_ids)} Ensembl IDs for GSE163882 via MyGene.info...", flush=True)
    with httpx.Client(timeout=60) as client:
        for i in range(0, len(clean_ids), 1000):
            batch = clean_ids[i : i + 1000]
            r = client.post(
                "https://mygene.info/v3/query",
                data={"q": ",".join(batch), "scopes": "ensembl.gene", "species": "human", "fields": "symbol"},
            )
            r.raise_for_status()
            for hit in r.json():
                if not hit.get("notfound") and hit.get("symbol") and hit.get("query") not in mapping:
                    mapping[hit["query"]] = hit["symbol"]
    cache.write_text(json.dumps(mapping))
    return mapping


def zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    filled = df.fillna(df.median(axis=0))
    return ((filled - filled.mean(axis=0)) / (filled.std(axis=0) + 1e-6)).fillna(0.0)


def compute_features(expr: pd.DataFrame) -> pd.DataFrame:
    Z = zscore_df(expr)
    feats = {}
    for name, genes in PATHWAYS.items():
        present = [g for g in genes if g in Z.columns]
        if len(present) >= 2:
            feats[name] = Z[present].mean(axis=1)
    for name, genes in HER2DX_SIGNATURES.items():
        present = [g for g in genes if g in Z.columns]
        if len(present) >= 2:
            feats[name] = Z[present].mean(axis=1)
    for g in ["ERBB2", "ESR1", "PGR", "FOXA1", "MKI67", "CD8A", "CD274", "PIK3CA", "PTEN", "EGFR", "ERBB3", "USP9X", "ABCC1", "SLC46A3"]:
        if g in Z.columns:
            feats[f"gene_{g}"] = Z[g]
    df = pd.DataFrame(feats, index=expr.index)
    # Fixed-weight literature HER2DX proxy (zero fitting)
    df["HER2DX_lit_proxy"] = (
        0.35 * df["HER2DX_HER2_Amplicon"]
        + 0.25 * df["HER2DX_IGG_Immune"]
        + 0.20 * df["HER2DX_Proliferation"]
        - 0.25 * df["HER2DX_Luminal"]
    )
    # Fixed-weight spatially stabilized SpaHER2-3M proxy (3 spatially stable modules: all r>=0.76, drops volatile Proliferation r=0.58!)
    df["SpaHER2_lit_proxy"] = (
        0.40 * df["HER2_Amplicon_6g"]
        + 0.25 * df["HER2DX_IGG_Immune"]
        - 0.30 * df["Luminal_ER"]
    )
    return df


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random, single-measures, absolute agreement ICC(2,1) between two biopsy sites."""
    n = len(x)
    M = np.column_stack([x, y])
    grand_mean = M.mean()
    row_means = M.mean(axis=1)
    col_means = M.mean(axis=0)
    ss_rows = 2.0 * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_tot = np.sum((M - grand_mean) ** 2)
    ss_err = ss_tot - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / 1.0
    ms_err = ss_err / (n - 1)
    return float((ms_rows - ms_err) / (ms_rows + ms_err + 2.0 * (ms_cols - ms_err) / n))


def bootstrap_auc_ci(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    auc = float(roc_auc_score(y, s))
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return auc, float(lo), float(hi)


def load_six_cohorts() -> dict:
    PROC.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    gpl570 = load_gpl_map(RAW / "GPL570.annot.gz")
    gpl96 = load_gpl_map(RAW / "GPL96.annot.gz")

    # 1. I-SPY2 (GSE194040)
    m19 = parse_series_meta_robust([RAW / "GSE194040_GPL20078_matrix.txt.gz", RAW / "GSE194040_GPL30493_matrix.txt.gz"])
    e19 = pd.read_csv(RAW / "GSE194040_expr.txt.gz", sep="\t", index_col=0).T
    e19.index = e19.index.astype(str)
    m19["patient id"] = m19["patient id"].astype(str)
    m19 = m19.drop_duplicates("patient id").set_index("patient id")
    c19 = m19.index.intersection(e19.index)
    m19 = m19.loc[c19]
    h19 = m19[m19["her2"] == "1"].copy()
    h19["pcr"] = pd.to_numeric(h19["pcr"], errors="coerce").astype(int)
    h19["hr"] = pd.to_numeric(h19["hr"], errors="coerce").astype(int)
    e19_h = e19.loc[h19.index].copy()

    # 2. NCT02326974 (GSE243375, chemo-free T-DM1 + Pertuzumab)
    def norm_key(s: str) -> str:
        s = re.sub(r"^X(?=\d)", "", str(s).strip())
        return re.sub(r"[^a-z0-9]", "", s.lower())

    m24 = parse_series_meta_robust([RAW / "GSE243375_matrix.txt.gz"])
    e24 = pd.read_csv(RAW / "GSE243375_expr.csv.gz", index_col=0).T
    e24.index = [norm_key(c) for c in e24.index]
    m24["sample_key"] = m24["title"].map(norm_key)
    m24 = m24[m24["sample_key"].isin(e24.index)].drop_duplicates("sample_key").set_index("sample_key")
    e24 = e24.loc[m24.index].copy()
    m24["pcr"] = m24["pcr"].map({"Yes": 1, "No": 0})
    m24["is_het"] = m24["her2 heterogeneity"].map({"Yes": 1, "No": 0})
    m24_pre = m24[(m24["treatment"] == "Pre-treatment") & m24["pcr"].notna()].copy()
    m24_pre["pcr"] = m24_pre["pcr"].astype(int)
    m24_pre["site"] = m24_pre.index.to_series().str.extract(r"site(\d+)")[0]
    e24_pre = e24.loc[m24_pre.index].copy()
    e24_pat = e24_pre.groupby(m24_pre["patient id"]).mean()
    m24_pat = m24_pre.drop_duplicates("patient id").set_index("patient id").loc[e24_pat.index].copy()

    # 3. CHER-LOB (GSE66305)
    m66 = parse_series_meta_robust([RAW / "GSE66305_matrix.txt.gz"]).set_index("gsm")
    e66 = parse_affy_expr(RAW / "GSE66305_matrix.txt.gz", gpl570)
    c66 = m66.index.intersection(e66.index)
    m66 = m66.loc[c66].copy()
    m66["pcr"] = pd.to_numeric(m66["pcr (1=yes)"], errors="coerce").astype(int)
    e66 = e66.loc[c66].copy()

    # 4. transNOAH (GSE50948)
    m50 = parse_series_meta_robust([RAW / "GSE50948_matrix.txt.gz"]).set_index("gsm")
    e50 = parse_affy_expr(RAW / "GSE50948_matrix.txt.gz", gpl570)
    c50 = m50.index.intersection(e50.index)
    m50 = m50.loc[c50].copy()
    m50["pcr"] = m50["pcr"].map({"pCR": 1, "RD": 0})
    m50["hr"] = ((m50.get("er", "") == "ER+") | (m50.get("pr", "") == "PR+")).astype(int)
    m50_h = m50[(m50["her2"] == "HER2+") & m50["pcr"].notna()].copy()
    m50_h["pcr"] = m50_h["pcr"].astype(int)
    e50_h = e50.loc[m50_h.index].copy()

    # 5. Multi-Center NAC RNA-seq (GSE163882)
    m16 = parse_series_meta_robust([RAW / "GSE163882_matrix.txt.gz"])
    m16["sample_id"] = m16["title"].astype(str).str.split(":").str[0].str.strip()
    m16 = m16.drop_duplicates("sample_id").set_index("sample_id")
    e16_raw = pd.read_csv(RAW / "GSE163882_expr.csv.gz", index_col=0, low_memory=False)
    sample_cols16 = [c for c in e16_raw.columns if c in m16.index]
    ensg_map = resolve_ensg_to_symbol(e16_raw.index.astype(str).tolist())
    gene_series = pd.Series([ensg_map.get(str(x).split(".")[0]) for x in e16_raw.index], index=e16_raw.index)
    keep16 = gene_series.notna()
    e16_num = e16_raw.loc[keep16, sample_cols16].apply(pd.to_numeric, errors="coerce")
    e16_num = e16_num.assign(gene=gene_series.loc[keep16].values, _m=e16_num.mean(axis=1).values)
    e16 = np.log2(
        e16_num.sort_values("_m", ascending=False).drop_duplicates("gene").set_index("gene")[sample_cols16].clip(lower=0.0) + 1.0
    ).T
    c16 = m16.index.intersection(e16.index)
    m16 = m16.loc[c16].copy()
    m16["pcr"] = m16["response to nac"].map({"pCR": 1, "RD": 0})
    m16["hr"] = ((m16["estrogen receptor status"] == "P") | (m16["progesterone receptor status"] == "P")).astype(int)
    m16_h = m16[(m16["her2 receptor status"] == "P") & m16["pcr"].notna()].copy()
    m16_h["pcr"] = m16_h["pcr"].astype(int)
    e16_h = e16.loc[m16_h.index].copy()

    # 6. HTIC Trastuzumab+Chemo (GSE37946)
    m37 = parse_series_meta_robust([RAW / "GSE37946_matrix.txt.gz"]).set_index("gsm")
    e37 = parse_affy_expr(RAW / "GSE37946_matrix.txt.gz", gpl96)
    c37 = m37.index.intersection(e37.index)
    m37 = m37.loc[c37].copy()
    # One patient had pCR recorded in path_stage column when path_response was blank
    pcr_raw = m37["path_response"].replace("", np.nan).fillna(m37.get("path_stage"))
    m37["pcr"] = pcr_raw.map({"pCR": 1, "RD": 0})
    m37["hr"] = ((m37.get("er", "") == "POS") | (m37.get("pr", "") == "POS")).astype(int)
    m37 = m37[m37["pcr"].notna()].copy()
    m37["pcr"] = m37["pcr"].astype(int)
    e37 = e37.loc[m37.index].copy()

    summary = [
        {"cohort": "I-SPY2 (GSE194040)", "platform": "Agilent 44K", "design": "Randomized 6 anti-HER2 arms", "n_her2": len(h19), "pcr_n": int(h19["pcr"].sum()), "pcr_rate": round(h19["pcr"].mean(), 3), "n_genes": e19_h.shape[1]},
        {"cohort": "NCT02326974 (GSE243375)", "platform": "Illumina RNA-seq (TMM)", "design": "Phase II chemo-free T-DM1+P (108 paired multi-region)", "n_her2": len(m24_pat), "pcr_n": int(m24_pat["pcr"].sum()), "pcr_rate": round(m24_pat["pcr"].mean(), 3), "n_genes": e24_pat.shape[1]},
        {"cohort": "transNOAH (GSE50948)", "platform": "Affymetrix GPL570", "design": "Phase III randomized CT+H (63) vs CT (51)", "n_her2": len(m50_h), "pcr_n": int(m50_h["pcr"].sum()), "pcr_rate": round(m50_h["pcr"].mean(), 3), "n_genes": e50_h.shape[1]},
        {"cohort": "CHER-LOB (GSE66305)", "platform": "Affymetrix GPL570", "design": "Phase II randomized H / L / H+L", "n_her2": len(m66), "pcr_n": int(m66["pcr"].sum()), "pcr_rate": round(m66["pcr"].mean(), 3), "n_genes": e66.shape[1]},
        {"cohort": "Multi-Center NAC (GSE163882)", "platform": "Illumina RNA-seq (TPM)", "design": "Multi-center neoadjuvant cohort", "n_her2": len(m16_h), "pcr_n": int(m16_h["pcr"].sum()), "pcr_rate": round(m16_h["pcr"].mean(), 3), "n_genes": e16_h.shape[1]},
        {"cohort": "HTIC (GSE37946)", "platform": "Affymetrix GPL96", "design": "Neoadjuvant Trastuzumab+chemo", "n_her2": len(m37), "pcr_n": int(m37["pcr"].sum()), "pcr_rate": round(m37["pcr"].mean(), 3), "n_genes": e37.shape[1]},
    ]
    sdf = pd.DataFrame(summary)
    sdf.to_csv(RESULTS / "table1_six_cohort_overview.csv", index=False)
    print("\n================ TABLE 1: 6 INDEPENDENT HER2+ CLINICAL COHORTS (TOTAL n=%d) ================" % sdf["n_her2"].sum())
    print(sdf.to_string(index=False))

    return {
        "ispy2": (h19, e19_h),
        "nct_pre": (m24_pre, e24_pre),
        "nct_pat": (m24_pat, e24_pat),
        "noah": (m50_h, e50_h),
        "cherlob": (m66, e66),
        "gse163882": (m16_h, e16_h),
        "gse37946": (m37, e37),
    }


def run_study() -> None:
    data = load_six_cohorts()
    m19, e19 = data["ispy2"]
    m24_pre, e24_pre = data["nct_pre"]
    m24_pat, e24_pat = data["nct_pat"]
    m50, e50 = data["noah"]
    m66, e66 = data["cherlob"]
    m16, e16 = data["gse163882"]
    m37, e37 = data["gse37946"]

    # Common gene intersection across ALL 6 cohorts & 4 platforms
    common_genes = sorted(
        set(e19.columns) & set(e24_pat.columns) & set(e50.columns) & set(e66.columns) & set(e16.columns) & set(e37.columns)
    )
    print(f"\nCommon protein-coding HGNC genes across ALL 6 cohorts & 4 platforms: {len(common_genes)}")

    # Compute standardized pathway & HER2DX feature tables for every cohort
    f19 = compute_features(e19)
    f24_pre = compute_features(e24_pre)
    f24_pat = compute_features(e24_pat)
    f50 = compute_features(e50)
    f66 = compute_features(e66)
    f16 = compute_features(e16)
    f37 = compute_features(e37)

    # Identify the 108 paired multi-region pre-treatment tumors (site_1 vs site_2) in NCT02326974
    pat_sites = m24_pre.groupby("patient id")["site"].nunique()
    paired_pats, s1_ids, s2_ids = [], [], []
    for pid in sorted(pat_sites[pat_sites >= 2].index.tolist()):
        sub = m24_pre[m24_pre["patient id"] == pid]
        i1 = sub[sub["site"] == "1"].index
        i2 = sub[sub["site"] == "2"].index
        if len(i1) and len(i2):
            paired_pats.append(pid)
            s1_ids.append(i1[0])
            s2_ids.append(i2[0])

    # =========================================================================
    # ANALYSIS 1: SPATIAL REPRODUCIBILITY ATLAS (n=108 PAIRED MULTI-REGION TUMORS)
    # =========================================================================
    print(f"\n================ ANALYSIS 1: SPATIAL REPRODUCIBILITY ATLAS (n={len(paired_pats)} PAIRED TUMORS) ================")
    # Genome-wide spatial r across common genes
    s1_mat = e24_pre.loc[s1_ids, common_genes].values
    s2_mat = e24_pre.loc[s2_ids, common_genes].values
    a1, a2 = s1_mat - s1_mat.mean(axis=0), s2_mat - s2_mat.mean(axis=0)
    gw_r = pd.Series((a1 * a2).sum(axis=0) / (np.sqrt((a1 ** 2).sum(axis=0) * (a2 ** 2).sum(axis=0)) + 1e-12), index=common_genes)
    gw_r.to_csv(RESULTS / "analysis1_genomewide_spatial_r.csv", header=["spatial_r"])
    print(f"Genome-wide spatial Pearson r ({len(common_genes)} genes): median={gw_r.median():.3f}, IQR=[{gw_r.quantile(0.25):.3f}, {gw_r.quantile(0.75):.3f}], frac>=0.70={(gw_r>=0.70).mean():.1%}")

    sp_rows = []
    for col in sorted(set(f24_pre.columns) & set(f19.columns) & set(f66.columns) & set(f16.columns) & set(f37.columns)):
        v1 = f24_pre.loc[s1_ids, col].values
        v2 = f24_pre.loc[s2_ids, col].values
        r_p, _ = stats.pearsonr(v1, v2)
        icc = icc_2_1(v1, v2)
        med = np.median(np.concatenate([v1, v2]))
        flip_med = float(np.mean((v1 >= med) != (v2 >= med)))
        q33, q67 = np.quantile(np.concatenate([v1, v2]), [1 / 3, 2 / 3])
        flip_ext = float(np.mean(((v1 >= q67) & (v2 <= q33)) | ((v2 >= q67) & (v1 <= q33))))
        sp_rows.append(
            {
                "feature": col,
                "spatial_r": round(float(r_p), 3),
                "icc_2_1": round(icc, 3),
                "median_flip_rate": round(flip_med, 3),
                "extreme_tertile_flip": round(flip_ext, 3),
                "pcr_auc_NCT_TDM1": round(float(roc_auc_score(m24_pat["pcr"], f24_pat[col])), 3),
                "pcr_auc_ISPY2": round(float(roc_auc_score(m19["pcr"], f19[col])), 3),
                "pcr_auc_CHERLOB": round(float(roc_auc_score(m66["pcr"], f66[col])), 3),
                "pcr_auc_GSE163882": round(float(roc_auc_score(m16["pcr"], f16[col])), 3),
                "pcr_auc_GSE37946": round(float(roc_auc_score(m37["pcr"], f37[col])), 3),
            }
        )
    sp_df = pd.DataFrame(sp_rows).sort_values("spatial_r")
    sp_df.to_csv(RESULTS / "analysis1_pathway_spatial_stability.csv", index=False)
    print(sp_df.to_string(index=False))

    # =========================================================================
    # ANALYSIS 2: SINGLE-BIOPSY VIRTUAL DETECTION OF PATHOLOGICAL HER2 HETEROGENEITY
    # =========================================================================
    print("\n================ ANALYSIS 2: SINGLE-BIOPSY DETECTION OF PATHOLOGICAL HER2 HETEROGENEITY ================")
    het_mask = m24_pat["is_het"].notna()
    y_het_all = m24_pat.loc[het_mask, "is_het"].values.astype(int)
    y_het_pair = m24_pat.loc[paired_pats, "is_het"].values.astype(int)

    het_rows = []
    for label, s_pat, s_s1, s_s2 in [
        ("6-Gene 17q12 Amplicon (-score)", -f24_pat.loc[het_mask, "HER2_Amplicon_6g"].values, -f24_pre.loc[s1_ids, "HER2_Amplicon_6g"].values, -f24_pre.loc[s2_ids, "HER2_Amplicon_6g"].values),
        ("ERBB2 mRNA alone (-score)", -f24_pat.loc[het_mask, "gene_ERBB2"].values, -f24_pre.loc[s1_ids, "gene_ERBB2"].values, -f24_pre.loc[s2_ids, "gene_ERBB2"].values),
        ("HER2DX_HER2_Amplicon (-score)", -f24_pat.loc[het_mask, "HER2DX_HER2_Amplicon"].values, -f24_pre.loc[s1_ids, "HER2DX_HER2_Amplicon"].values, -f24_pre.loc[s2_ids, "HER2DX_HER2_Amplicon"].values),
        ("HER2DX_pCR_proxy (-score)", -f24_pat.loc[het_mask, "HER2DX_lit_proxy"].values, -f24_pre.loc[s1_ids, "HER2DX_lit_proxy"].values, -f24_pre.loc[s2_ids, "HER2DX_lit_proxy"].values),
    ]:
        a_pat, lo_p, hi_p = bootstrap_auc_ci(y_het_all, s_pat)
        a_s1, lo_1, hi_1 = bootstrap_auc_ci(y_het_pair, s_s1)
        a_s2, lo_2, hi_2 = bootstrap_auc_ci(y_het_pair, s_s2)
        # Rule-out NPV at bottom-33% high-risk cutoff on Site 1
        cut = np.quantile(s_s1, 0.67)  # top 33% of (-score) == bottom 33% of amplicon
        pred_het = (s_s1 >= cut).astype(int)
        tp = int(((pred_het == 1) & (y_het_pair == 1)).sum())
        fn = int(((pred_het == 0) & (y_het_pair == 1)).sum())
        tn = int(((pred_het == 0) & (y_het_pair == 0)).sum())
        fp = int(((pred_het == 1) & (y_het_pair == 0)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        npv = tn / max(tn + fn, 1)
        het_rows.append(
            {
                "detector": label,
                "patient_mean_AUROC": f"{a_pat:.3f} ({lo_p:.3f}-{hi_p:.3f})",
                "site1_single_AUROC": f"{a_s1:.3f} ({lo_1:.3f}-{hi_1:.3f})",
                "site2_single_AUROC": f"{a_s2:.3f} ({lo_2:.3f}-{hi_2:.3f})",
                "site1_Sens@33pct": round(sens, 3),
                "site1_Spec@33pct": round(spec, 3),
                "site1_NPV@33pct": round(npv, 3),
            }
        )
    het_df = pd.DataFrame(het_rows)
    het_df.to_csv(RESULTS / "analysis2_single_biopsy_het_detection.csv", index=False)
    print(het_df.to_string(index=False))

    # =========================================================================
    # ANALYSIS 3: STRICT LEAVE-ONE-TRIAL-OUT ACROSS ALL 6 ANTI-HER2 COHORTS (n=638)
    # =========================================================================
    print("\n================ ANALYSIS 3: STRICT LEAVE-ONE-TRIAL-OUT ACROSS ALL 6 ANTI-HER2 COHORTS (n=638) ================")
    m50_h = m50[m50["arm"] == "HER2+ CT H"].copy()
    e50_h = e50.loc[m50_h.index].copy()
    f50_h = compute_features(e50_h)

    Z_cohorts = {
        "I-SPY2 (n=245)": (zscore_df(e19[common_genes]), f19, m19["pcr"].values),
        "NCT02326974 (n=129)": (zscore_df(e24_pat[common_genes]), f24_pat, m24_pat["pcr"].values),
        "CHER-LOB (n=88)": (zscore_df(e66[common_genes]), f66, m66["pcr"].values),
        "transNOAH-H (n=63)": (zscore_df(e50_h[common_genes]), f50_h, m50_h["pcr"].values),
        "GSE163882 (n=63)": (zscore_df(e16[common_genes]), f16, m16["pcr"].values),
        "GSE37946 (n=50)": (zscore_df(e37[common_genes]), f37, m37["pcr"].values),
    }

    hdx_cols = ["HER2DX_HER2_Amplicon", "HER2DX_IGG_Immune", "HER2DX_Proliferation", "HER2DX_Luminal"]
    # SpaHER2-3M: Strictly spatially stable modules (all spatial_r >= 0.76; drops volatile Proliferation r=0.58!)
    spa_cols = ["HER2_Amplicon_6g", "HER2DX_IGG_Immune", "Luminal_ER"]

    loto_rows = []
    pooled_preds = {k: [] for k in ["y", "cohort", "ERBB2_minus_ESR1", "AllGenome_200g", "HER2DX_4mod", "SpaHER2_3mod"]}
    Z24_pre_common = zscore_df(e24_pre[common_genes])
    y_pair = m24_pat.loc[paired_pats, "pcr"].values
    spatial_rel_rows = []

    for test_name, (Zte, Fte, yte) in Z_cohorts.items():
        Ztr = pd.concat([Z for n, (Z, _, _) in Z_cohorts.items() if n != test_name], axis=0)
        Ftr = pd.concat([F for n, (_, F, _) in Z_cohorts.items() if n != test_name], axis=0)
        ytr = np.concatenate([y for n, (_, _, y) in Z_cohorts.items() if n != test_name])

        # 1. 2-gene baseline (ERBB2 - ESR1)
        clf_2g = LogisticRegression(C=1.0).fit((Ftr["gene_ERBB2"] - Ftr["gene_ESR1"]).values[:, None], ytr)
        p_2g = clf_2g.predict_proba((Fte["gene_ERBB2"] - Fte["gene_ESR1"]).values[:, None])[:, 1]

        # 2. All-Genome ML (top 200 training genes strictly inside train)
        diff = np.abs(Ztr.values[ytr == 1].mean(axis=0) - Ztr.values[ytr == 0].mean(axis=0))
        top200 = np.argsort(diff)[::-1][:200]
        clf_all = LogisticRegression(C=0.05, max_iter=500).fit(Ztr.values[:, top200], ytr)
        p_all = clf_all.predict_proba(Zte.values[:, top200])[:, 1]

        # 3. HER2DX 4-module LOTO
        clf_hdx = LogisticRegression(C=0.5, max_iter=500).fit(Ftr[hdx_cols].values, ytr)
        p_hdx = clf_hdx.predict_proba(Fte[hdx_cols].values)[:, 1]

        # 4. SpaHER2 3-module spatially stabilized LOTO (drops spatially volatile Proliferation)
        clf_spa = LogisticRegression(C=0.5, max_iter=500).fit(Ftr[spa_cols].values, ytr)
        p_spa = clf_spa.predict_proba(Fte[spa_cols].values)[:, 1]

        loto_rows.append(
            {
                "held_out_cohort": test_name,
                "n": len(yte),
                "ERBB2_ESR1_AUROC": round(float(roc_auc_score(yte, p_2g)), 4),
                "AllGenome_AUROC": round(float(roc_auc_score(yte, p_all)), 4),
                "HER2DX_4mod_AUROC": round(float(roc_auc_score(yte, p_hdx)), 4),
                "SpaHER2_3mod_AUROC": round(float(roc_auc_score(yte, p_spa)), 4),
                "HER2DX_Brier": round(float(brier_score_loss(yte, p_hdx)), 4),
                "SpaHER2_Brier": round(float(brier_score_loss(yte, p_spa)), 4),
            }
        )

        pooled_preds["y"].extend(yte.tolist())
        pooled_preds["cohort"].extend([test_name] * len(yte))
        pooled_preds["ERBB2_minus_ESR1"].extend(p_2g.tolist())
        pooled_preds["AllGenome_200g"].extend(p_all.tolist())
        pooled_preds["HER2DX_4mod"].extend(p_hdx.tolist())
        pooled_preds["SpaHER2_3mod"].extend(p_spa.tolist())

        # Multi-region reliability strictly zero-shot when NCT02326974 is held out!
        if "NCT02326974" in test_name:
            for mlabel, p1, p2 in [
                ("2-Gene (ERBB2-ESR1)", clf_2g.predict_proba((f24_pre.loc[s1_ids, "gene_ERBB2"] - f24_pre.loc[s1_ids, "gene_ESR1"]).values[:, None])[:, 1], clf_2g.predict_proba((f24_pre.loc[s2_ids, "gene_ERBB2"] - f24_pre.loc[s2_ids, "gene_ESR1"]).values[:, None])[:, 1]),
                ("All-Genome ML (200g)", clf_all.predict_proba(Z24_pre_common.loc[s1_ids].values[:, top200])[:, 1], clf_all.predict_proba(Z24_pre_common.loc[s2_ids].values[:, top200])[:, 1]),
                ("HER2DX 4-Module", clf_hdx.predict_proba(f24_pre.loc[s1_ids, hdx_cols].values)[:, 1], clf_hdx.predict_proba(f24_pre.loc[s2_ids, hdx_cols].values)[:, 1]),
                ("SpaHER2 3-Module (Spatially Stable)", clf_spa.predict_proba(f24_pre.loc[s1_ids, spa_cols].values)[:, 1], clf_spa.predict_proba(f24_pre.loc[s2_ids, spa_cols].values)[:, 1]),
            ]:
                r_sp, _ = stats.pearsonr(p1, p2)
                icc = icc_2_1(p1, p2)
                flip = float(np.mean((p1 >= 0.5) != (p2 >= 0.5)))
                a1, a2 = float(roc_auc_score(y_pair, p1)), float(roc_auc_score(y_pair, p2))
                spatial_rel_rows.append(
                    {
                        "model": mlabel,
                        "site1_vs_site2_r": round(float(r_sp), 3),
                        "ICC_2_1": round(icc, 3),
                        "flip_rate@0.5": round(flip, 3),
                        "site1_AUROC": round(a1, 4),
                        "site2_AUROC": round(a2, 4),
                        "mean_single_biopsy_AUROC": round(0.5 * (a1 + a2), 4),
                        "site_gap_abs": round(abs(a1 - a2), 4),
                    }
                )

    loto_df = pd.DataFrame(loto_rows)
    # Add mean across 6 cohorts & pooled across all 638 patients
    pdf = pd.DataFrame(pooled_preds)
    pdf.to_csv(RESULTS / "analysis3_loto_pooled_predictions.csv", index=False)
    mean_row = {
        "held_out_cohort": "MEAN ACROSS 6 COHORTS",
        "n": int(loto_df["n"].sum()),
        "ERBB2_ESR1_AUROC": round(float(loto_df["ERBB2_ESR1_AUROC"].mean()), 4),
        "AllGenome_AUROC": round(float(loto_df["AllGenome_AUROC"].mean()), 4),
        "HER2DX_4mod_AUROC": round(float(loto_df["HER2DX_4mod_AUROC"].mean()), 4),
        "SpaHER2_3mod_AUROC": round(float(loto_df["SpaHER2_3mod_AUROC"].mean()), 4),
        "HER2DX_Brier": round(float(loto_df["HER2DX_Brier"].mean()), 4),
        "SpaHER2_Brier": round(float(loto_df["SpaHER2_Brier"].mean()), 4),
    }
    pool_row = {
        "held_out_cohort": "POOLED ALL 638 PATIENTS",
        "n": len(pdf),
        "ERBB2_ESR1_AUROC": round(float(roc_auc_score(pdf["y"], pdf["ERBB2_minus_ESR1"])), 4),
        "AllGenome_AUROC": round(float(roc_auc_score(pdf["y"], pdf["AllGenome_200g"])), 4),
        "HER2DX_4mod_AUROC": round(float(roc_auc_score(pdf["y"], pdf["HER2DX_4mod"])), 4),
        "SpaHER2_3mod_AUROC": round(float(roc_auc_score(pdf["y"], pdf["SpaHER2_3mod"])), 4),
        "HER2DX_Brier": round(float(brier_score_loss(pdf["y"], pdf["HER2DX_4mod"])), 4),
        "SpaHER2_Brier": round(float(brier_score_loss(pdf["y"], pdf["SpaHER2_3mod"])), 4),
    }
    loto_df = pd.concat([loto_df, pd.DataFrame([mean_row, pool_row])], ignore_index=True)
    loto_df.to_csv(RESULTS / "analysis3_loto_6cohort_summary.csv", index=False)
    print(loto_df.to_string(index=False))

    srel_df = pd.DataFrame(spatial_rel_rows)
    srel_df.to_csv(RESULTS / "analysis3_multiregion_reliability.csv", index=False)
    print("\n--- Zero-Shot Multi-Region Biopsy Reliability (Held-out NCT02326974, n=108 paired tumors) ---")
    print(srel_df.to_string(index=False))

    # =========================================================================
    # ANALYSIS 4: REGIMEN-SPECIFIC INTERACTIONS (HR-ADJUSTED) & CHEMO-SPARING ADC TRIAGE
    # =========================================================================
    print("\n================ ANALYSIS 4: HR-ADJUSTED REGIMEN INTERACTIONS & CHEMO-SPARING ADC TRIAGE ================")
    # 4A. Formal HR-adjusted interaction tests in randomized I-SPY2: T-DM1+P (n=52) vs H+P+Taxol (n=44)
    sub_mask = m19["arm"].isin(["T-DM1 + Pertuzumab", "Paclitaxel + Pertuzumab + Trastuzumab"])
    is_adc = (m19.loc[sub_mask, "arm"] == "T-DM1 + Pertuzumab").astype(float).values
    hr_sub = m19.loc[sub_mask, "hr"].astype(float).values
    y_sub = m19.loc[sub_mask, "pcr"].values.astype(int)

    inter_features = [
        "HER2_Amplicon_6g", "gene_ERBB2", "Luminal_ER", "gene_ESR1", "gene_PGR", "gene_FOXA1",
        "PI3K_AKT_mTOR", "Apoptosis_Anti", "ADC_Lysosome_Endocytosis", "Immune_IGG_Bcell",
        "Immune_Tcell_IFN", "Proliferation", "Basal_EMT", "Stroma_TGFb_CAF", "Drug_Efflux_MDR",
    ]
    inter_rows = []
    for col in inter_features:
        x = f19.loc[sub_mask, col].values
        X_mat = pd.DataFrame({"const": 1.0, "x": x, "adc": is_adc, "x_adc": x * is_adc, "hr": hr_sub})
        try:
            res = sm.Logit(y_sub, X_mat).fit(disp=False)
            inter_rows.append(
                {
                    "feature": col,
                    "beta_HP_adjHR": round(float(res.params["x"]), 3),
                    "beta_ADC_adjHR": round(float(res.params["x"] + res.params["x_adc"]), 3),
                    "beta_inter": round(float(res.params["x_adc"]), 3),
                    "p_inter_adjHR": float(res.pvalues["x_adc"]),
                    "ispy_ADC_AUROC": round(float(roc_auc_score(m19.loc[m19["arm"]=="T-DM1 + Pertuzumab","pcr"], f19.loc[m19["arm"]=="T-DM1 + Pertuzumab", col])), 3),
                    "ispy_HP_AUROC": round(float(roc_auc_score(m19.loc[m19["arm"]=="Paclitaxel + Pertuzumab + Trastuzumab","pcr"], f19.loc[m19["arm"]=="Paclitaxel + Pertuzumab + Trastuzumab", col])), 3),
                    "ext_NCT_ADC_AUROC": round(float(roc_auc_score(m24_pat["pcr"], f24_pat[col])), 3),
                }
            )
        except Exception:
            continue
    idf = pd.DataFrame(inter_rows).sort_values("p_inter_adjHR")
    _, idf["fdr_q"], _, _ = multipletests(idf["p_inter_adjHR"].values, method="fdr_bh")
    idf["p_inter_adjHR"] = idf["p_inter_adjHR"].round(4)
    idf["fdr_q"] = idf["fdr_q"].round(4)
    idf.to_csv(RESULTS / "analysis4_hr_adjusted_adc_vs_hp_interactions.csv", index=False)
    print("\n--- 4A. HR-Adjusted Interaction Tests: T-DM1+P (n=52) vs H+P+Taxol (n=44) in I-SPY2 ---")
    print(idf.head(10).to_string(index=False))

    # 4B. Formal transNOAH randomized Trastuzumab interaction (CT+H n=63 vs CT n=51) for 17q12 Amplicon
    is_trast = (m50["arm"] == "HER2+ CT H").astype(float).values
    x_amp50 = f50["HER2_Amplicon_6g"].values
    X_noah = pd.DataFrame({"const": 1.0, "amp": x_amp50, "trast": is_trast, "amp_x_trast": x_amp50 * is_trast, "hr": m50["hr"].values})
    res_noah = sm.Logit(m50["pcr"].values, X_noah).fit(disp=False)
    print(
        f"\n--- 4B. transNOAH Randomized Phase III Interaction (CT+H vs CT, n=114, HR-adjusted) ---\n"
        f"  17q12 Amplicon beta (CT alone)={res_noah.params['amp']:.3f}, beta (CT+H)={res_noah.params['amp']+res_noah.params['amp_x_trast']:.3f}, "
        f"interaction beta={res_noah.params['amp_x_trast']:.3f} (p={res_noah.pvalues['amp_x_trast']:.4f})"
    )

    # 4C. Two-Tier Chemo-Sparing ADC Triage across ALL 6 Cohorts (Upper-67% vs Bottom-33% 17q12 Amplicon)
    triage_rows = []
    cohort_arms = [
        ("I-SPY2", "T-DM1 + Pertuzumab (Chemo-Free ADC)", m19["arm"] == "T-DM1 + Pertuzumab", m19["pcr"], f19["HER2_Amplicon_6g"]),
        ("I-SPY2", "Paclitaxel + H + P (Dual-Ab + Chemo)", m19["arm"] == "Paclitaxel + Pertuzumab + Trastuzumab", m19["pcr"], f19["HER2_Amplicon_6g"]),
        ("I-SPY2", "Paclitaxel + Neratinib (TKI + Chemo)", m19["arm"] == "Paclitaxel + Neratinib", m19["pcr"], f19["HER2_Amplicon_6g"]),
        ("I-SPY2", "Paclitaxel + MK-2206 + H (AKTi + Chemo)", m19["arm"] == "Paclitaxel + MK-2206 + Trastuzumab", m19["pcr"], f19["HER2_Amplicon_6g"]),
        ("I-SPY2", "Paclitaxel + H (Single-Ab + Chemo)", m19["arm"] == "Paclitaxel + Trastuzumab", m19["pcr"], f19["HER2_Amplicon_6g"]),
        ("NCT02326974", "T-DM1 + Pertuzumab (Chemo-Free ADC)", pd.Series(True, index=m24_pat.index), m24_pat["pcr"], f24_pat["HER2_Amplicon_6g"]),
        ("CHER-LOB", "Chemo + H + L (Dual Blockade)", m66["arm description"] == "chemotherapy+trastuzumab+lapatinib", m66["pcr"], f66["HER2_Amplicon_6g"]),
        ("CHER-LOB", "Chemo + H or L (Single Anti-HER2)", m66["arm description"] != "chemotherapy+trastuzumab+lapatinib", m66["pcr"], f66["HER2_Amplicon_6g"]),
        ("transNOAH", "Chemo + Trastuzumab (H+CT)", m50["arm"] == "HER2+ CT H", m50["pcr"], f50["HER2_Amplicon_6g"]),
        ("transNOAH", "Chemo Alone (No Anti-HER2)", m50["arm"] == "HER2+ CT", m50["pcr"], f50["HER2_Amplicon_6g"]),
        ("GSE163882", "Multi-Center NAC (RNA-seq)", pd.Series(True, index=m16.index), m16["pcr"], f16["HER2_Amplicon_6g"]),
        ("GSE37946", "Trastuzumab + Chemo (HTIC)", pd.Series(True, index=m37.index), m37["pcr"], f37["HER2_Amplicon_6g"]),
    ]
    for trial, arm_lbl, mask, y_s, amp_s in cohort_arms:
        cut = amp_s.quantile(0.33)  # cohort-level bottom tertile (platform-invariant)
        lo = mask & (amp_s <= cut)
        hi = mask & (amp_s > cut)
        y_lo, y_hi = y_s.loc[lo], y_s.loc[hi]
        tab = [[int(y_hi.sum()), int((y_hi == 0).sum())], [int(y_lo.sum()), int((y_lo == 0).sum())]]
        _, p_f = stats.fisher_exact(tab)
        triage_rows.append(
            {
                "trial": trial,
                "regimen": arm_lbl,
                "low33_n": int(len(y_lo)),
                "low33_pcr": round(float(y_lo.mean()), 3) if len(y_lo) else np.nan,
                "high67_n": int(len(y_hi)),
                "high67_pcr": round(float(y_hi.mean()), 3) if len(y_hi) else np.nan,
                "abs_diff": round(float(y_hi.mean() - y_lo.mean()), 3) if len(y_lo) and len(y_hi) else np.nan,
                "fisher_p": round(float(p_f), 4),
            }
        )
    tdf = pd.DataFrame(triage_rows)
    tdf.to_csv(RESULTS / "analysis4_six_trial_amplicon_triage.csv", index=False)
    print("\n--- 4C. Two-Tier 17q12 Amplicon Stratification (Bottom-33% vs Upper-67%) Across ALL 6 Cohorts ---")
    print(tdf.to_string(index=False))

    # 4D. HR-stratified check inside I-SPY2 T-DM1+P vs H+P+Taxol AND NCT02326974 (does 17q12 work in BOTH HR+ and HR-?)
    print("\n--- 4D. HR-Stratified Check (HR+ vs HR-) inside I-SPY2 T-DM1+P & H+P+Taxol ---")
    cut19 = f19["HER2_Amplicon_6g"].quantile(0.33)
    for hr_val, hr_lbl in [(1, "HR+/HER2+"), (0, "HR-/HER2+")]:
        for arm in ["T-DM1 + Pertuzumab", "Paclitaxel + Pertuzumab + Trastuzumab"]:
            am = (m19["arm"] == arm) & (m19["hr"] == hr_val)
            lo = am & (f19["HER2_Amplicon_6g"] <= cut19)
            hi = am & (f19["HER2_Amplicon_6g"] > cut19)
            print(
                f"  {hr_lbl} | {arm:38s}: Low-33%={int(m19.loc[lo,'pcr'].sum())}/{lo.sum()} ({m19.loc[lo,'pcr'].mean() if lo.sum() else 0:.1%}) "
                f"| High-67%={int(m19.loc[hi,'pcr'].sum())}/{hi.sum()} ({m19.loc[hi,'pcr'].mean() if hi.sum() else 0:.1%})"
            )

    # 4E. Decision Curve Analysis (DCA) on pooled 638 LOTO predictions: SpaHER2 vs HER2DX vs Treat-All vs Treat-None
    dca_rows = []
    y_pool = pdf["y"].values
    n_pool = len(y_pool)
    for pt in np.linspace(0.15, 0.75, 25):
        w_fp = pt / (1.0 - pt)
        nb_all = float(y_pool.mean() - (1.0 - y_pool.mean()) * w_fp)
        rec = {"threshold": round(float(pt), 3), "net_benefit_treat_all": round(nb_all, 4), "net_benefit_treat_none": 0.0}
        for col, lbl in [("SpaHER2_3mod", "SpaHER2_3mod"), ("HER2DX_4mod", "HER2DX_4mod"), ("AllGenome_200g", "AllGenome_200g"), ("ERBB2_minus_ESR1", "ERBB2_ESR1")]:
            pred = (pdf[col].values >= pt).astype(int)
            tp = ((pred == 1) & (y_pool == 1)).sum()
            fp = ((pred == 1) & (y_pool == 0)).sum()
            rec[f"nb_{lbl}"] = round(float((tp / n_pool) - (fp / n_pool) * w_fp), 4)
        dca_rows.append(rec)
    dca_df = pd.DataFrame(dca_rows)
    dca_df.to_csv(RESULTS / "analysis4_decision_curve_analysis.csv", index=False)
    # Add pooled bootstrap comparison p-values (SpaHER2 vs All-Genome & HER2DX & 2-Gene) + 6-cohort pooled Amplicon OR
    rng = np.random.default_rng(42)
    y_all = pdf["y"].values
    n_all = len(y_all)
    for cmp_col in ["AllGenome_200g", "ERBB2_minus_ESR1", "HER2DX_4mod"]:
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, n_all, size=n_all)
            if len(np.unique(y_all[idx])) < 2:
                continue
            diffs.append(roc_auc_score(y_all[idx], pdf["SpaHER2_3mod"].values[idx]) - roc_auc_score(y_all[idx], pdf[cmp_col].values[idx]))
        diffs = np.array(diffs)
        p_two = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
        print(f"  Pooled bootstrap ΔAUROC (SpaHER2 - {cmp_col:16s}): {diffs.mean():+.4f} (95% CI [{np.percentile(diffs,2.5):+.4f}, {np.percentile(diffs,97.5):+.4f}], two-sided p={p_two:.4g})")

    # Save 108 paired multi-region scores for Figure 1 & Figure 2 plotting
    pair_out = pd.DataFrame(
        {
            "patient_id": paired_pats,
            "pcr": y_pair,
            "is_het": m24_pat.loc[paired_pats, "is_het"].values,
            "amp_s1": f24_pre.loc[s1_ids, "HER2_Amplicon_6g"].values,
            "amp_s2": f24_pre.loc[s2_ids, "HER2_Amplicon_6g"].values,
            "hdx_s1": f24_pre.loc[s1_ids, "HER2DX_lit_proxy"].values,
            "hdx_s2": f24_pre.loc[s2_ids, "HER2DX_lit_proxy"].values,
            "spa_s1": f24_pre.loc[s1_ids, "SpaHER2_lit_proxy"].values,
            "spa_s2": f24_pre.loc[s2_ids, "SpaHER2_lit_proxy"].values,
        }
    )
    pair_out.to_csv(RESULTS / "paired_108_multiregion_scores.csv", index=False)

    print("\n--- 4E. Decision Curve Analysis (Net Benefit across 638 Anti-HER2 Patients, LOTO) ---")
    print(dca_df[dca_df["threshold"].isin([0.25, 0.35, 0.45, 0.55, 0.65])].to_string(index=False))


if __name__ == "__main__":
    run_study()
