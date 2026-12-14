#!/usr/bin/env bash
# Download and gzip-verify all 6 public NCBI GEO HER2+ neoadjuvant clinical cohorts
# plus Affymetrix GPL570 and GPL96 probe-to-gene annotations (~180 MB total).
set -euo pipefail

RAW_DIR="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW_DIR"

dl() {
  local url="$1"
  local out="$RAW_DIR/$2"
  echo "Downloading $2..."
  curl -sSfL --retry 3 "$url" -o "$out"
  gzip -t "$out"
  echo "  OK: $2 ($(du -h "$out" | cut -f1))"
}

# 1. I-SPY2 (GSE194040)
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/suppl/GSE194040_ISPY2ResID_AgilentGeneExp_990_FrshFrzn_meanCol_geneLevel_n988.txt.gz" "GSE194040_expr.txt.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/matrix/GSE194040-GPL20078_series_matrix.txt.gz" "GSE194040_GPL20078_matrix.txt.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE194nnn/GSE194040/matrix/GSE194040-GPL30493_series_matrix.txt.gz" "GSE194040_GPL30493_matrix.txt.gz"

# 2. NCT02326974 (GSE243375)
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243375/suppl/GSE243375_All_Samples_TMM_log2_CPM.csv.gz" "GSE243375_expr.csv.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE243nnn/GSE243375/matrix/GSE243375_series_matrix.txt.gz" "GSE243375_matrix.txt.gz"

# 3. CHER-LOB (GSE66305) & 4. transNOAH (GSE50948)
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE66nnn/GSE66305/matrix/GSE66305_series_matrix.txt.gz" "GSE66305_matrix.txt.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50948/matrix/GSE50948_series_matrix.txt.gz" "GSE50948_matrix.txt.gz"

# 5. Multi-Center NAC RNA-seq (GSE163882)
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163882/matrix/GSE163882_series_matrix.txt.gz" "GSE163882_matrix.txt.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE163nnn/GSE163882/suppl/GSE163882_all.data.tpms_222Samples.csv.gz" "GSE163882_expr.csv.gz"

# 6. HTIC (GSE37946)
dl "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE37nnn/GSE37946/matrix/GSE37946_series_matrix.txt.gz" "GSE37946_matrix.txt.gz"

# Affymetrix GPL570 & GPL96 annotations
dl "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL570/annot/GPL570.annot.gz" "GPL570.annot.gz"
dl "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL96/annot/GPL96.annot.gz" "GPL96.annot.gz"

echo "All 6 cohorts downloaded and verified in $RAW_DIR."
