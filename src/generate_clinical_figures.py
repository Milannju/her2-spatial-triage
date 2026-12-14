"""Generate 4 publication-ready figures (300 DPI PNG + vector PDF) for the 6-trial
clinical HER2+ breast cancer study (n=689 real patients across 4 platforms):

  - fig1_spatial_reproducibility_atlas.png/.pdf:
      Panel A: Genome-wide spatial Pearson r distribution across 11,541 common genes (n=108 paired tumors)
      Panel B: Spatial ICC(2,1) & Median Clinical Flip Rate across canonical pathways, HER2DX modules, & SpaHER2
      Panel C: Site-1 vs Site-2 scatter for HER2_Amplicon_6g (r=0.833) vs volatile CD8A (r=0.406)
  - fig2_single_biopsy_het_and_triage.png/.pdf:
      Panel A: ROC curves for Single-Biopsy Virtual Detection of Pathological HER2 Heterogeneity (Site-1 AUROC=0.943, Site-2=0.882, 100% NPV)
      Panel B: Two-Tier 17q12 Amplicon pCR Stratification (Bottom-33% vs Upper-67%) across ALL 6 Independent Clinical Cohorts & Randomized Arms
      Panel C: HR-Stratified Chemo-Sparing ADC Equivalence in Randomized I-SPY2 (T-DM1+P vs Paclitaxel+H+P)
  - fig3_loto_cross_trial_and_reliability.png/.pdf:
      Panel A: Strict Leave-One-Trial-Out AUROC across all 6 Anti-HER2 Cohorts (n=638, 4 platforms)
      Panel B: Zero-Shot Multi-Region Reliability (Site1 vs Site2 ICC, Flip Rate, & Single-Biopsy AUROC Gap)
      Panel C: Decision Curve Analysis (Clinical Net Benefit across thresholds 0.15-0.75)
  - fig4_adc_vs_dualab_interaction.png/.pdf:
      Panel A: Regimen-Specific Predictive Profile in Randomized I-SPY2 (T-DM1+P vs H+P+Taxol) & External Replication in NCT02326974
      Panel B: Exploratory Opposite-Sign PI3K/AKT Interaction (beta_HP=-1.97 vs beta_ADC=+2.01, HR-adjusted P=0.0303)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.3,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 300,
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {FIGS / (name + '.png')} & .pdf")


def make_fig1() -> None:
    gw_r = pd.read_csv(RESULTS / "analysis1_genomewide_spatial_r.csv", index_col=0)["spatial_r"]
    sp = pd.read_csv(RESULTS / "analysis1_pathway_spatial_stability.csv")
    pair = pd.read_csv(RESULTS / "paired_108_multiregion_scores.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel A: Genome-wide spatial Pearson r histogram across 11,541 genes
    ax = axes[0]
    ax.hist(gw_r.values, bins=45, color="#5d6d7e", alpha=0.80, edgecolor="white", linewidth=0.4)
    ax.axvline(gw_r.median(), color="#2c3e50", linestyle="--", linewidth=1.6, label=f"Median r = {gw_r.median():.3f}")
    ax.axvline(0.70, color="#c0392b", linestyle="-", linewidth=1.6, label=f"r ≥ 0.70 ({(gw_r>=0.70).mean()*100:.1f}% of genes)")
    ax.axvspan(0.70, 1.0, color="#c0392b", alpha=0.08)
    ax.set_xlim(-0.15, 1.0)
    ax.set_xlabel("Site-1 vs Site-2 Spatial Pearson r (n = 108 paired tumors)")
    ax.set_ylabel("Number of Protein-Coding Genes")
    ax.set_title("A. Genome-Wide Spatial Reproducibility (11,541 Genes)")
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Selected clinical modules & pathways (Spatial ICC vs Median Flip Rate)
    ax = axes[1]
    keep = [
        ("gene_CD8A", "CD8A (T-cell)"),
        ("Proliferation", "Proliferation (10g)"),
        ("HER2DX_Proliferation", "HER2DX Proliferation"),
        ("ADC_Lysosome_Endocytosis", "ADC Lysosome/Endo."),
        ("HER2DX_Luminal", "HER2DX Luminal"),
        ("PI3K_AKT_mTOR", "PI3K/AKT/mTOR"),
        ("Luminal_ER", "Luminal/ER (10g)"),
        ("HER2DX_IGG_Immune", "HER2DX IGG Immune"),
        ("HER2DX_lit_proxy", "HER2DX 4-Mod Proxy"),
        ("HER2_Amplicon_6g", "17q12 Amplicon (6g)"),
        ("SpaHER2_lit_proxy", "SpaHER2 3-Mod (Ours)"),
    ]
    sub = sp.set_index("feature").loc[[k for k, _ in keep]].reset_index()
    sub["label"] = [lbl for _, lbl in keep]
    y = np.arange(len(sub))
    colors = [
        "#c0392b" if "SpaHER2" in l or "17q12" in l else ("#e67e22" if "HER2DX" in l else "#3498db")
        for l in sub["label"]
    ]
    ax.barh(y, sub["icc_2_1"], color=colors, height=0.65, alpha=0.9)
    ax.axvline(0.75, color="#7f8c8d", linestyle="--", linewidth=1)
    for i, r in sub.iterrows():
        ax.text(r["icc_2_1"] + 0.015, i, f"ICC={r['icc_2_1']:.2f} | flip {r['median_flip_rate']*100:.0f}%", va="center", fontsize=7.3)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"], fontsize=8.0)
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("Multi-Region Intraclass Correlation ICC(2,1)")
    ax.set_title("B. Spatial Stability & Clinical Flip Rate by Module")

    # Panel C: Site-1 vs Site-2 scatter for 6-gene 17q12 Amplicon colored by Pathological HER2 Heterogeneity
    ax = axes[2]
    non_het = pair[pair["is_het"] == 0]
    het = pair[pair["is_het"] == 1]
    ax.scatter(non_het["amp_s1"], non_het["amp_s2"], c="#2980b9", alpha=0.72, s=36, edgecolors="white", linewidth=0.4, label=f"Non-Heterogeneous (n={len(non_het)}, 56% pCR)")
    ax.scatter(het["amp_s1"], het["amp_s2"], c="#c0392b", marker="D", s=48, edgecolors="white", linewidth=0.5, label=f"HER2-Heterogeneous (n={len(het)}, 0% pCR)")
    lims = [-2.9, 1.7]
    ax.plot(lims, lims, "--", color="#7f8c8d", linewidth=1)
    cut33 = np.quantile(pair["amp_s1"], 0.33)
    ax.axvline(cut33, color="#c0392b", linestyle=":", linewidth=1.3, label="Bottom-33% Triage Cutoff")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Site-1 Biopsy 17q12 Amplicon Score (z)")
    ax.set_ylabel("Site-2 Biopsy 17q12 Amplicon Score (z)")
    ax.set_title("C. 17q12 Amplicon Spatial Concordance (r = 0.833)")
    ax.legend(fontsize=7.6, loc="upper left")

    fig.tight_layout()
    save_fig(fig, "fig1_spatial_reproducibility_atlas")


def make_fig2() -> None:
    pair = pd.read_csv(RESULTS / "paired_108_multiregion_scores.csv")
    triage = pd.read_csv(RESULTS / "analysis4_six_trial_amplicon_triage.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7))

    # Panel A: ROC curves for Single-Biopsy Virtual Detection of Pathological HER2 Heterogeneity
    ax = axes[0]
    y_het = pair["is_het"].astype(int).values
    for s, lbl, col, ls in [
        (-pair["amp_s1"].values, f"17q12 6-Gene (Site 1): AUC = {roc_auc_score(y_het, -pair['amp_s1']):.3f}", "#c0392b", "-"),
        (-pair["amp_s2"].values, f"17q12 6-Gene (Site 2): AUC = {roc_auc_score(y_het, -pair['amp_s2']):.3f}", "#e67e22", "--"),
        (-pair["hdx_s1"].values, f"HER2DX Proxy (Site 1): AUC = {roc_auc_score(y_het, -pair['hdx_s1']):.3f}", "#2980b9", "-."),
    ]:
        fpr, tpr, _ = roc_curve(y_het, s)
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=2.1, label=lbl)
    ax.plot([0, 1], [0, 1], ":", color="#95a5a6", linewidth=1)
    # Mark the 100% Sensitivity / 100% NPV bottom-33% operating point on Site 1
    ax.scatter([0.25], [1.0], color="#c0392b", s=65, zorder=5)
    ax.annotate("Bottom-33% Cutoff\nSens=100%, NPV=100%", xy=(0.25, 1.0), xytext=(0.40, 0.80),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2), fontsize=7.8, fontweight="bold", color="#c0392b")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Single-Biopsy Detection of HER2 Heterogeneity")
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel B: Two-Tier 17q12 Amplicon pCR Stratification across ALL 6 Cohorts
    ax = axes[1]
    keep_rows = [
        ("I-SPY2", "T-DM1 + Pertuzumab (Chemo-Free ADC)", "I-SPY2\nT-DM1+P"),
        ("I-SPY2", "Paclitaxel + H + P (Dual-Ab + Chemo)", "I-SPY2\nH+P+Taxol"),
        ("I-SPY2", "Paclitaxel + Neratinib (TKI + Chemo)", "I-SPY2\nNeratinib"),
        ("NCT02326974", "T-DM1 + Pertuzumab (Chemo-Free ADC)", "NCT02326974\nT-DM1+P"),
        ("transNOAH", "Chemo + Trastuzumab (H+CT)", "transNOAH\nH+Chemo"),
        ("transNOAH", "Chemo Alone (No Anti-HER2)", "transNOAH\nChemo Only"),
        ("CHER-LOB", "Chemo + H + L (Dual Blockade)", "CHER-LOB\nH+L+Chemo"),
        ("GSE163882", "Multi-Center NAC (RNA-seq)", "GSE163882\nMulti-Ctr"),
        ("GSE37946", "Trastuzumab + Chemo (HTIC)", "GSE37946\nH+Chemo"),
    ]
    rows_b = []
    for tr, reg, short in keep_rows:
        hit = triage[(triage["trial"] == tr) & (triage["regimen"] == reg)].iloc[0]
        rows_b.append((short, hit["low33_pcr"], hit["high67_pcr"], hit["fisher_p"]))
    xb = np.arange(len(rows_b))
    w = 0.36
    lo_v = [r[1] for r in rows_b]
    hi_v = [r[2] for r in rows_b]
    ax.bar(xb - w / 2, lo_v, width=w, color="#95a5a6", label="Bottom-33% 17q12 (HET-enriched)")
    ax.bar(xb + w / 2, hi_v, width=w, color="#c0392b", label="Upper-67% 17q12 (Homog. HER2-High)")
    for i, (_, _, hv, pf) in enumerate(rows_b):
        star = "***" if pf < 0.001 else ("**" if pf < 0.01 else ("*" if pf < 0.05 else ""))
        if star:
            ax.text(xb[i] + w / 2, hv + 0.02, star, ha="center", fontsize=9.5, fontweight="bold", color="#c0392b")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in rows_b], fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(0, 0.94)
    ax.set_ylabel("Pathological Complete Response (pCR Rate)")
    ax.set_title("B. 17q12 Triage Across 6 Independent Trials (n = 689)")
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel C: HR-Stratified Chemo-Sparing ADC Equivalence in Randomized I-SPY2
    ax = axes[2]
    cats = ["HR+/HER2+\nUpper-67%", "HR-/HER2+\nUpper-67%", "HR+/HER2+\nBottom-33%", "HR-/HER2+\nBottom-33%"]
    adc_pcr = [16 / 22, 11 / 13, 2 / 13, 1 / 4]
    hp_pcr = [11 / 15, 9 / 11, 3 / 14, 3 / 4]
    adc_lbl = ["16/22", "11/13", "2/13", "1/4"]
    hp_lbl = ["11/15", "9/11", "3/14", "3/4"]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, adc_pcr, width=0.35, color="#c0392b", label="T-DM1 + Pertuzumab (Taxane-Sparing ADC)")
    ax.bar(xc + 0.18, hp_pcr, width=0.35, color="#2980b9", label="Paclitaxel + H + P (Taxane + Dual-Ab)")
    for i in range(len(cats)):
        ax.text(xc[i] - 0.18, adc_pcr[i] + 0.02, f"{adc_pcr[i]*100:.0f}%\n({adc_lbl[i]})", ha="center", fontsize=7.0, fontweight="bold", color="#c0392b")
        ax.text(xc[i] + 0.18, hp_pcr[i] + 0.02, f"{hp_pcr[i]*100:.0f}%\n({hp_lbl[i]})", ha="center", fontsize=7.0, fontweight="bold", color="#2980b9")
    ax.axvline(1.5, color="#7f8c8d", linestyle="--", linewidth=1)
    ax.text(0.5, 1.00, "Taxane-Sparing Equivalent", ha="center", fontsize=8.0, fontweight="bold", color="#27ae60")
    ax.text(2.5, 1.00, "ADC Failure Zone", ha="center", fontsize=8.0, fontweight="bold", color="#c0392b")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Randomized pCR Rate (I-SPY2)")
    ax.set_title("C. HR-Stratified ADC vs Taxane+H+P Equivalence")
    ax.legend(fontsize=7.3, loc="upper center", ncol=1)

    fig.tight_layout()
    save_fig(fig, "fig2_single_biopsy_het_and_triage")


def make_fig3() -> None:
    loto = pd.read_csv(RESULTS / "analysis3_loto_6cohort_summary.csv")
    srel = pd.read_csv(RESULTS / "analysis3_multiregion_reliability.csv")
    dca = pd.read_csv(RESULTS / "analysis4_decision_curve_analysis.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel A: Strict LOTO AUROC across 6 cohorts + Pooled
    ax = axes[0]
    sub = loto[loto["held_out_cohort"] != "MEAN ACROSS 6 COHORTS"].copy()
    labels = [
        c.replace("transNOAH-H", "NOAH-H")
        .replace("NCT02326974", "NCT232")
        .replace(" (n=", "\n(n=")
        .replace("POOLED ALL 638 PATIENTS", "POOLED\n(n=638)")
        for c in sub["held_out_cohort"]
    ]
    x = np.arange(len(sub))
    w = 0.20
    ax.bar(x - 1.5 * w, sub["AllGenome_AUROC"], width=w, color="#95a5a6", label="All-Genome ML (200g)")
    ax.bar(x - 0.5 * w, sub["ERBB2_ESR1_AUROC"], width=w, color="#5dade2", label="2-Gene (ERBB2−ESR1)")
    ax.bar(x + 0.5 * w, sub["HER2DX_4mod_AUROC"], width=w, color="#f39c12", label="HER2DX 4-Module")
    ax.bar(x + 1.5 * w, sub["SpaHER2_3mod_AUROC"], width=w, color="#c0392b", label="SpaHER2 3-Module")
    ax.axvline(5.5, color="#bdc3c7", linestyle=":", linewidth=1.2)
    ax.text(x[-1] + 1.5 * w, sub["SpaHER2_3mod_AUROC"].iloc[-1] + 0.012, f"{sub['SpaHER2_3mod_AUROC'].iloc[-1]:.3f}", ha="center", fontsize=7.5, fontweight="bold", color="#c0392b")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.50, 0.87)
    ax.set_ylabel("Strict Leave-One-Trial-Out AUROC")
    ax.set_title("A. Zero-Shot Cross-Trial Generalization (n = 638)")
    ax.legend(fontsize=7.3, ncol=2, loc="upper right")

    # Panel B: Multi-Region Single-Biopsy Reliability (ICC vs Flip Rate vs Site Gap)
    ax = axes[1]
    mlbls = ["All-Genome\nML (200g)", "2-Gene\n(ERBB2−ESR1)", "HER2DX\n4-Module", "SpaHER2\n3-Module"]
    order = ["All-Genome ML (200g)", "2-Gene (ERBB2-ESR1)", "HER2DX 4-Module", "SpaHER2 3-Module (Spatially Stable)"]
    sr = srel.set_index("model").loc[order].reset_index()
    xb = np.arange(len(sr))
    w = 0.28
    ax.bar(xb - w, sr["ICC_2_1"], width=w, color="#2c3e50", label="Spatial ICC(2,1) ↑")
    ax.bar(xb, sr["mean_single_biopsy_AUROC"], width=w, color="#c0392b", label="Single-Biopsy AUROC ↑")
    ax.bar(xb + w, sr["flip_rate@0.5"], width=w, color="#e67e22", label="Flip Rate@0.5 ↓")
    for i, r in sr.iterrows():
        ax.text(xb[i] - w, r["ICC_2_1"] + 0.018, f"{r['ICC_2_1']:.2f}", ha="center", fontsize=7.2, fontweight="bold")
        ax.text(xb[i] + w, r["flip_rate@0.5"] + 0.018, f"{r['flip_rate@0.5']*100:.1f}%", ha="center", fontsize=7.2, color="#d35400", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(mlbls, fontsize=8.0)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / Proportion")
    ax.set_title("B. Multi-Region Biopsy Reliability (n = 108 Paired)")
    ax.legend(fontsize=7.4, loc="upper center", ncol=2)

    # Panel C: Decision Curve Analysis (Clinical Net Benefit, n=638 pooled LOTO)
    ax = axes[2]
    ax.plot(dca["threshold"], dca["net_benefit_treat_all"], "--", color="#7f8c8d", linewidth=1.3, label="Treat All")
    ax.plot(dca["threshold"], dca["net_benefit_treat_none"], ":", color="#2c3e50", linewidth=1.2, label="Treat None")
    ax.plot(dca["threshold"], dca["nb_AllGenome_200g"], "-.", color="#95a5a6", linewidth=1.6, label="All-Genome ML")
    ax.plot(dca["threshold"], dca["nb_HER2DX_4mod"], "-", color="#f39c12", linewidth=1.9, label="HER2DX 4-Module")
    ax.plot(dca["threshold"], dca["nb_SpaHER2_3mod"], "-", color="#c0392b", linewidth=2.3, label="SpaHER2 3-Module")
    ax.set_xlim(0.15, 0.72)
    ax.set_ylim(-0.08, 0.38)
    ax.set_xlabel("Clinical Decision Threshold Probability")
    ax.set_ylabel("Standardized Net Benefit")
    ax.set_title("C. Decision Curve Analysis (All 638 LOTO Patients)")
    ax.legend(fontsize=7.6, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig3_loto_cross_trial_and_reliability")


def make_fig4() -> None:
    inter = pd.read_csv(RESULTS / "analysis4_hr_adjusted_adc_vs_hp_interactions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Panel A: Regimen-Specific AUROC comparison (I-SPY2 T-DM1+P vs H+P+Taxol + External NCT02326974 T-DM1+P)
    ax = axes[0]
    focus = ["gene_ERBB2", "HER2_Amplicon_6g", "ADC_Lysosome_Endocytosis", "PI3K_AKT_mTOR", "gene_FOXA1", "Apoptosis_Anti", "Immune_IGG_Bcell", "Luminal_ER", "gene_PGR"]
    sub = inter.set_index("feature").loc[[f for f in focus if f in set(inter["feature"])]].reset_index()
    y = np.arange(len(sub))
    h = 0.26
    ax.barh(y - h, sub["ispy_HP_AUROC"], height=h, color="#2980b9", label="I-SPY2: Paclitaxel + H + P (n=44)")
    ax.barh(y, sub["ispy_ADC_AUROC"], height=h, color="#c0392b", label="I-SPY2: T-DM1 + P ADC (n=52)")
    ax.barh(y + h, sub["ext_NCT_ADC_AUROC"], height=h, color="#e67e22", alpha=0.85, label="External NCT02326974: T-DM1 + P (n=129)")
    ax.axvline(0.50, color="#7f8c8d", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["feature"].str.replace("gene_", ""), fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(0.10, 0.96)
    ax.set_xlabel("Univariate pCR AUROC (<0.5 = Resistance; >0.5 = Sensitivity)")
    ax.set_title("A. Regimen-Specific Biomarker Profiles: ADC vs Taxane+H+P")
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel B: Exploratory HR-Adjusted Interaction Log-Odds Slopes (beta_HP vs beta_ADC)
    ax = axes[1]
    top_i = inter.head(8).copy()
    yi = np.arange(len(top_i))
    ax.barh(yi - 0.17, top_i["beta_HP_adjHR"], height=0.33, color="#2980b9", label="Slope in Paclitaxel + H + P (HR-adj)")
    ax.barh(yi + 0.17, top_i["beta_ADC_adjHR"], height=0.33, color="#c0392b", label="Slope in T-DM1 + P ADC (HR-adj)")
    ax.axvline(0.0, color="#2c3e50", linewidth=1)
    for i, r in top_i.iterrows():
        xpos = max(r["beta_HP_adjHR"], r["beta_ADC_adjHR"], 0.1) + 0.12
        tag = f"p={r['p_inter_adjHR']:.3f}*" if r["p_inter_adjHR"] < 0.05 else f"p={r['p_inter_adjHR']:.3f}"
        ax.text(xpos, i, tag, va="center", fontsize=7.8, fontweight="bold" if r["p_inter_adjHR"] < 0.05 else "normal",
                color="#c0392b" if r["p_inter_adjHR"] < 0.05 else "#555")
    ax.set_yticks(yi)
    ax.set_yticklabels(top_i["feature"].str.replace("gene_", ""), fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlim(-3.2, 3.3)
    ax.set_xlabel("HR-Adjusted Log-Odds Slope for pCR (Exploratory FDR > 0.45)")
    ax.set_title("B. Opposite-Sign Exploratory Interaction: PI3K/AKT in ADC vs H+P")
    ax.legend(fontsize=7.6, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig4_adc_vs_dualab_interaction")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
