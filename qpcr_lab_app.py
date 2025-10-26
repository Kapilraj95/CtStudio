import io
import re
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import median_abs_deviation
import matplotlib.pyplot as plt
import seaborn as sns  # styling

# ---------------------------------------------
# Page config FIRST
# ---------------------------------------------
st.set_page_config(page_title="CtStudio", page_icon="🧪", layout="wide")

# ---------------------------------------------
# Global styling + premium minimal sidebar
# ---------------------------------------------
st.markdown("""
<style>

/* === Base typography & layout === */
html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
  font-size: 15px;
  background: #f8fafc; /* soft light gray background */
  color: #1f2937;
}

/* === Headers === */
h1, h2, h3 {
  font-weight: 700;
  color: #111827;
}
h2, h3 {
  border-left: 4px solid #3b82f6;
  padding-left: 10px;
}

/* === Buttons === */
div.stButton>button {
  background: linear-gradient(90deg, #2563eb, #3b82f6);
  color: white;
  border-radius: 8px;
  border: none;
  font-weight: 600;
  transition: 0.2s ease;
}
div.stButton>button:hover {
  background: linear-gradient(90deg, #1e40af, #2563eb);
  transform: translateY(-1px);
}
.stDownloadButton button {
  background: linear-gradient(90deg, #10b981, #34d399);
  color: white;
  border-radius: 8px;
  border: none;
  font-weight: 600;
  transition: 0.2s ease;
}
.stDownloadButton button:hover {
  background: linear-gradient(90deg, #059669, #10b981);
  transform: translateY(-1px);
}

/* === DataFrames & expanders === */
.stDataFrame {
  border: 1px solid #e5e7eb;
  border-radius: 10px;
  background: white;
}
[data-testid="stExpander"] {
  background: white !important;
  border-radius: 10px !important;
  border: 1px solid #e5e7eb !important;
  box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}

/* ==== sidebar styling ==== */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #fafcff 0%, #f0f4ff 100%) !important;
  box-shadow: 2px 0 8px rgba(0,0,0,0.05);
  border-right: 1px solid #e5e7eb;
  padding: 20px 12px 40px 12px;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] select {
  border-radius: 6px !important;
  border: 1px solid #d1d5db !important;
  background-color: #ffffff !important;
}
[data-testid="stSidebar"] input:hover,
[data-testid="stSidebar"] select:hover {
  border-color: #2563eb !important;
}

/* === Section spacing (safe) === */
.block-container {
  padding-top: 1.25rem !important;   /* give the header some room */
  padding-bottom: 2rem !important;
  margin-top: 0 !important;           /* no negative margins */
}

/* Optional: slightly reduce the default Streamlit top padding */
section.main > div.block-container {
  padding-top: 1.25rem !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------
# Premium Header with logo and gradient title
# ---------------------------------------------
st.markdown("""
<div style="
  display:flex;
  align-items:center;
  justify-content:center;
  margin-top:8px;
  margin-bottom:25px;">
  <div style="
      background:linear-gradient(135deg,#2563eb,#3b82f6,#10b981);
      -webkit-background-clip:text;
      -webkit-text-fill-color:transparent;
      font-size:42px;
      font-weight:800;
      letter-spacing:-0.5px;
      display:flex;
      align-items:center;">
      🧪 CtStudio
  </div>
</div>
""", unsafe_allow_html=True)

# --- Optional white container card ---
st.markdown("""
<div style="
  background:white;
  padding:24px;
  border-radius:14px;
  box-shadow:0 2px 8px rgba(0,0,0,0.05);
  margin-bottom:20px;">
""", unsafe_allow_html=True)


# =====================================================
# Helpers
# =====================================================
def find_results_header_row(df_headerless: pd.DataFrame) -> Optional[int]:
    """Scan QuantStudio 'Results' sheet for the header row."""
    for i in range(min(400, len(df_headerless))):
        row = df_headerless.iloc[i].astype(str).str.strip().tolist()
        low = [c.lower() for c in row]
        if len(row) >= 5 and low[0] == "well" and "sample name" in low and "target name" in low:
            return i
    return None


def read_quantstudio_results(upload, sheet_name="Results") -> pd.DataFrame:
    """Return tidy CT table: Sample, Gene, Ct, (Well), File, Replicate."""
    raw = pd.read_excel(upload, sheet_name=sheet_name, header=None, engine="openpyxl")
    header_idx = find_results_header_row(raw)
    if header_idx is None:
        raise ValueError("Could not locate the 'Results' header row in sheet 'Results'.")
    df = pd.read_excel(upload, sheet_name=sheet_name, header=header_idx, engine="openpyxl")

    cols = {str(c).strip(): c for c in df.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        lower = {str(c).strip().lower(): c for c in df.columns}
        for n in names:
            if n.lower() in lower:
                return lower[n.lower()]
        return None

    well = pick("Well", "Well Position")
    sample = pick("Sample Name", "Sample")
    gene = pick("Target Name", "Target", "Assay Name", "Gene")
    ct = pick("CT", "Ct", "Cq", "Ct Mean", "Cq Mean")

    if not (sample and gene and ct):
        raise ValueError("Missing required columns in 'Results' (need Sample Name, Target Name, CT/Ct/Cq).")

    keep = [x for x in [sample, gene, ct, well] if x]
    out = df[keep].copy()
    out.columns = ["Sample", "Gene", "Ct", "Well"][: len(keep)]
    out["Ct"] = pd.to_numeric(out["Ct"], errors="coerce")
    out = out.dropna(subset=["Ct"])

    out["File"] = getattr(upload, "name", "uploaded.xlsx")

    sort_cols = ["File", "Sample", "Gene"]
    if "Well" in out.columns:
        sort_cols.append("Well")
    out = out.sort_values(sort_cols)
    out["Replicate"] = out.groupby(["File", "Sample", "Gene"]).cumcount() + 1
    return out


def clean_gene_names(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """Rename genes using a user-provided mapping (case-insensitive on keys)."""
    if not mapping:
        return df
    d = {k: v for k, v in mapping.items() if v}
    if not d:
        return df
    df = df.copy()
    d_norm = {k.lower(): v for k, v in d.items()}
    df["Gene"] = df["Gene"].apply(lambda g: d_norm.get(str(g).lower(), g))
    return df


def assign_groups_blockwise(
    df: pd.DataFrame, reps_per_sample: int, samples_per_group: int, group_names: List[str]
) -> pd.DataFrame:
    """
    When Sample names are useless (e.g., all 'Sample 1'), assign groups by block.
    For each File+Gene, sort by Well/Replicate order, chunk by reps_per_sample -> samples,
    then assign groups in order.
    """
    df = df.copy()
    df["__order__"] = np.arange(len(df))  # fallback

    if "Well" in df.columns:
        df = df.sort_values(["File", "Gene", "Well", "Replicate", "__order__"])
    else:
        df = df.sort_values(["File", "Gene", "Sample", "Replicate", "__order__"])

    df["SampleIdx"] = df.groupby(["File", "Gene"]).cumcount() // reps_per_sample

    def idx_to_group(i):
        block = i // samples_per_group
        return group_names[block] if block < len(group_names) else f"Group_{block+1}"

    df["Group"] = df["SampleIdx"].apply(idx_to_group)
    return df.drop(columns=["__order__"])


def qc_flags_per_triplicate(df: pd.DataFrame, reps_per_sample: int, sd_cut: float = 0.25):
    """Add per-triplicate SD & flag to each replicate row; also return per-triplicate stats."""
    x = df.copy()
    stats = x.groupby(["File", "Gene", "SampleIdx"])["Ct"].agg(["mean", "std", "count"]).reset_index()
    stats["Flag_SD>cut"] = (stats["std"] > sd_cut)
    x = x.merge(
        stats[["File", "Gene", "SampleIdx", "std", "Flag_SD>cut"]],
        on=["File", "Gene", "SampleIdx"],
        how="left",
    )
    return x, stats


def aggregate_mean_after_manual_exclusion(df: pd.DataFrame, exclude_mask_col: str):
    """Mean Ct per (File, Gene, SampleIdx, Group) using only non-excluded replicates."""
    x = df[~df[exclude_mask_col]].copy()
    agg = x.groupby(["File", "Gene", "SampleIdx", "Group"], as_index=False)["Ct"].mean()
    agg = agg.rename(columns={"Ct": "Ct_agg"})
    return agg


# =====================================================
# SMART ΔΔCt: same-file HK preferred, cross-file HK fallback
# =====================================================
def ddct_pipeline(agg: pd.DataFrame, ref_gene: Optional[str], calibrator_mode: str, calibrator_value: str):
    """
    Computes ΔCt and ΔΔCt with smart HK handling:
      1) Prefer housekeeping from the SAME (File, Group, SampleIdx) as the target.
      2) If missing, fall back to pooled housekeeping across files matched by (Group, SampleIdx).
    Accepts calibrator either as "File | Group | SampleIdx" or "Group | SampleIdx".
    """
    if ref_gene is None or ref_gene.strip() == "":
        raise ValueError("No housekeeping gene selected. Please choose one in the main panel.")

    # Housekeeping rows
    hk = agg[agg["Gene"] == ref_gene].rename(columns={"Ct_agg": "Ct_ref"})

    # (A) same-file HK
    ref_same = hk[["File", "Group", "SampleIdx", "Ct_ref"]].copy()

    # (B) pooled HK across files
    ref_pooled = (
        hk.groupby(["Group", "SampleIdx"], as_index=False)["Ct_ref"]
          .mean()
          .rename(columns={"Ct_ref": "Ct_ref_pooled"})
    )

    # Targets
    tgt = agg[agg["Gene"] != ref_gene].rename(columns={"Ct_agg": "Ct_tgt"}).copy()

    # try same-file HK first
    m = tgt.merge(ref_same, on=["File", "Group", "SampleIdx"], how="left")

    # fill from pooled HK where missing
    m = m.merge(ref_pooled, on=["Group", "SampleIdx"], how="left")
    m["Ct_ref"] = m["Ct_ref"].where(m["Ct_ref"].notna(), m["Ct_ref_pooled"])
    m = m.drop(columns=["Ct_ref_pooled"])

    m["dCt"] = m["Ct_tgt"] - m["Ct_ref"]

    # Calibrator
    if calibrator_mode == "By group mean":
        cal_group = calibrator_value
        ctrl = m[m["Group"] == cal_group].groupby(["Gene"], as_index=False)["dCt"].mean()
        ctrl = ctrl.rename(columns={"dCt": "dCt_cal"})
        out = m.merge(ctrl, on="Gene", how="left")
    else:
        parts = [p.strip() for p in calibrator_value.split("|")]
        if len(parts) == 3:
            _, g, idx = parts
        elif len(parts) == 2:
            g, idx = parts
        else:
            raise ValueError("Calibrator should be 'File | Group | SampleIdx' or 'Group | SampleIdx'.")
        idx = int(idx)
        ctrl = m[(m["Group"] == g) & (m["SampleIdx"] == idx)][["Gene", "dCt"]]
        ctrl = ctrl.rename(columns={"dCt": "dCt_cal"})
        out = m.merge(ctrl, on="Gene", how="left")

    out["ddCt"] = out["dCt"] - out["dCt_cal"]
    out["FoldChange"] = np.power(2.0, -out["ddCt"])
    return out[["File", "Group", "SampleIdx", "Gene", "Ct_ref", "Ct_tgt", "dCt", "dCt_cal", "ddCt", "FoldChange"]] \
             .sort_values(["Gene", "Group", "SampleIdx", "File"])


def df_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, index=False, sheet_name=name[:31])
    buf.seek(0)
    return buf.getvalue()

# =====================================================
# Sidebar: minimal premium controls (NO section titles)
# =====================================================
with st.sidebar:
    uploads = st.file_uploader("📂 Upload one or more .xlsx exports", type=["xlsx"], accept_multiple_files=True)

    st.divider()

    reps_per_sample = st.number_input("🔬 Replicates per sample", min_value=2, max_value=10, value=3, step=1)
    samples_per_group = st.number_input("🧫 Samples per group (block size)", min_value=1, max_value=100, value=3, step=1)
    group_names_text = st.text_area("🧪 Group names (one per line, in order)", value="Control\nTreatment1\nTreatment2")

    st.divider()

    sd_cut = st.number_input("📏 Triplicate SD threshold (flag if > this)", min_value=0.0, value=0.25, step=0.05)
    manual_exclusion = st.checkbox("🖐️ Enable manual per-replicate exclusion", value=True)

    st.divider()

    calib_mode = st.selectbox("⚖️ Calibrator mode", ["By group mean", "By sample"])
    calib_group = st.text_input("If 'By group mean', which group?", value="Control")

# Parse group names from textarea
group_names = [g.strip() for g in group_names_text.splitlines() if g.strip()]

# If you want gene name normalization but no sidebar control, set default here:
normalize_gene_case = True  # change to False if you want raw casing

# =====================================================
# Pipeline
# =====================================================
if uploads:
    # Load all files -> tidy CT
    tidies = []
    errors = []
    for up in uploads:
        try:
            t = read_quantstudio_results(up, sheet_name="Results")
            tidies.append(t)
        except Exception as e:
            errors.append(f"{getattr(up,'name','file')}: {e}")
    if errors:
        st.warning("Some files could not be read:\n- " + "\n- ".join(errors))
    if not tidies:
        st.stop()

    tidy = pd.concat(tidies, ignore_index=True)

    # --- Short file labels (robust) ---
    def _shorten(fname: str) -> str:
        s = re.sub(r"\.xlsx$", "", str(fname), flags=re.I)          # drop extension
        s = re.sub(r"_QuantStudio.*$", "", s)                        # drop QuantStudio suffix
        return (s[:40] + "…") if len(s) > 41 else s                  # truncate nicely

    file_short = {f: _shorten(f) for f in tidy["File"].unique()}
    tidy["FileLabel"] = tidy["File"].map(file_short)

    # Optional normalization of gene case
    if normalize_gene_case:
        tidy["Gene"] = tidy["Gene"].astype(str).str.strip()
        tidy["Gene"] = tidy["Gene"].str.lower().str.title()

    # ---------------------------
    # 📄 Raw CT
    # ---------------------------
    with st.expander("📄 Raw CT (tidy across files)", expanded=False):
        show_cols = [c for c in ["FileLabel", "Sample", "Gene", "Well", "Replicate", "Ct"] if c in tidy.columns]
        st.dataframe(tidy[show_cols].head(100), use_container_width=True)

    # ---------------------------
    # 🧹 Gene name cleanup
    # ---------------------------
    with st.expander("🧹 Gene name cleanup / renaming", expanded=False):
        genes_unique = sorted(tidy["Gene"].astype(str).unique())
        rename_df = pd.DataFrame({"Detected": genes_unique, "RenameTo": genes_unique})
        rename_df = st.data_editor(rename_df, num_rows="dynamic", use_container_width=True)
        rename_map = {row["Detected"]: row["RenameTo"] for _, row in rename_df.iterrows()
                      if row["Detected"] != row["RenameTo"]}
        tidy = clean_gene_names(tidy, rename_map)
        st.markdown('<div class="section-note">Renaming applies immediately throughout the pipeline.</div>', unsafe_allow_html=True)

    # Group assignment
    tidy = assign_groups_blockwise(
        tidy,
        reps_per_sample=reps_per_sample,
        samples_per_group=samples_per_group,
        group_names=group_names,
    )

    # QC flags
    qc_df, trip_stats = qc_flags_per_triplicate(tidy, reps_per_sample=reps_per_sample, sd_cut=sd_cut)

    # ---------------------------
    # 🧪 Replicates with QC flags
    # ---------------------------
    with st.expander("🧪 Replicates with QC flags", expanded=True):
        if manual_exclusion:
            qc_df["Exclude"] = False

            # auto-suggest exclusion: farthest from mean if SD flagged
            def suggest_exclude(group):
                if pd.isna(group["std"].iloc[0]) or not bool(group["Flag_SD>cut"].iloc[0]):
                    return group
                m = group["Ct"].mean()
                idx = (group["Ct"] - m).abs().idxmax()
                group.loc[idx, "Exclude"] = True
                return group

            qc_df = qc_df.groupby(["File", "Gene", "SampleIdx"], group_keys=False).apply(suggest_exclude)

            qcd_disp = qc_df.copy()
            qcd_disp["FileLabel"] = qcd_disp["File"].map(file_short)
            qcd_disp = qcd_disp[["FileLabel", "Gene", "Group", "SampleIdx", "Replicate", "Ct", "std", "Flag_SD>cut", "Exclude"]]
            qc_df = st.data_editor(qcd_disp, use_container_width=True)

            # If File got replaced by FileLabel from editor, recover File
            if "File" not in qc_df.columns and "FileLabel" in qc_df.columns:
                inv = {v: k for k, v in file_short.items()}
                qc_df["File"] = qc_df["FileLabel"].map(inv)
        else:
            qc_df["Exclude"] = False
            qcd_disp = qc_df.copy()
            qcd_disp["FileLabel"] = qcd_disp["File"].map(file_short)
            st.dataframe(
                qcd_disp[["FileLabel", "Gene", "Group", "SampleIdx", "Replicate", "Ct", "std", "Flag_SD>cut"]],
                use_container_width=True,
            )

    # Aggregate (internal, not displayed)
    agg = aggregate_mean_after_manual_exclusion(qc_df, exclude_mask_col="Exclude")

    # Housekeeping selection (ONLY here; no sidebar HK)
    genes_now = sorted(agg["Gene"].unique())
    if len(genes_now) == 0:
        st.error("No genes detected. Check your uploads/renaming.")
        st.stop()
    default_gene = "EF1A" if "EF1A" in genes_now else genes_now[0]
    hk = st.selectbox(
        "Housekeeping gene (post-renaming)",
        options=genes_now,
        index=genes_now.index(default_gene),
    )

    # Calibrator
    if calib_mode == "By group mean":
        calibrator_value = calib_group
    else:
        # unique per Group|SampleIdx (file-agnostic for smart HK)
        choices = (
            agg.sort_values(["Group", "SampleIdx"])[["Group", "SampleIdx"]]
               .drop_duplicates()
               .to_dict("records")
        )
        if not choices:
            st.error("No samples found to choose as calibrator. Check grouping settings.")
            st.stop()

        def _fmt(rec): return f"{rec['Group']} | {int(rec['SampleIdx'])}"
        sel = st.selectbox("Choose calibrator sample", options=choices, format_func=_fmt)
        calibrator_value = f"{sel['Group']} | {int(sel['SampleIdx'])}"

    # ΔCt, ΔΔCt, 2^-ΔΔCt
    ddct = ddct_pipeline(agg, ref_gene=hk, calibrator_mode=calib_mode, calibrator_value=calibrator_value)

    # ---------------------------
    # 📈 ΔCt / ΔΔCt / FoldChange
    # ---------------------------
    with st.expander("📈 ΔCt / ΔΔCt / FoldChange", expanded=False):
        ddct_disp = ddct.copy()
        ddct_disp["FileLabel"] = ddct_disp["File"].map(file_short)
        st.dataframe(
            ddct_disp[["FileLabel", "Group", "SampleIdx", "Gene", "Ct_ref", "Ct_tgt", "dCt", "dCt_cal", "ddCt", "FoldChange"]].head(400),
            use_container_width=True,
        )

    # ==============================
    # 📊 Visualization (mean ± SEM)
    # ==============================
    with st.expander("📊 Visualization (mean ± SEM)", expanded=False):
        plot_gene = st.selectbox("Gene to plot", options=sorted(ddct["Gene"].unique()), key="plot_gene_select")

        # Subset & outlier editor
        sub = ddct[ddct["Gene"] == plot_gene].copy()
        st.markdown("**Optional: Exclude outlier samples before averaging groups**")
        sample_table = (
            sub[["File", "Group", "SampleIdx", "FoldChange"]]
            .sort_values(["Group", "File", "SampleIdx"])
            .reset_index(drop=True)
        )
        sample_table["Exclude"] = False
        excl_key = f"sample_exclude_{plot_gene}_{st.session_state['_nonce']}"
        edited_samples = st.data_editor(sample_table, use_container_width=True, num_rows="dynamic", key=excl_key)

        # Filter out excluded samples
        sub_filtered = edited_samples[edited_samples["Exclude"] == False].copy()

        # Stats
        summary = sub_filtered.groupby("Group")["FoldChange"].agg(["mean", "std", "count"]).reset_index()
        order = [g for g in group_names if g in summary["Group"].values]
        summary["Group"] = pd.Categorical(summary["Group"], categories=order, ordered=True)
        summary = summary.sort_values("Group")
        summary["SEM"] = summary["std"] / np.sqrt(summary["count"])

        # Reference group
        if calib_mode == "By group mean" and calib_group in summary["Group"].astype(str).values:
            default_ref = calib_group
        elif "Control" in summary["Group"].astype(str).values:
            default_ref = "Control"
        else:
            default_ref = str(summary["Group"].iloc[0])

        group_labels = list(summary["Group"].astype(str))
        ref_group = st.selectbox("Reference group (set to 1.0)", options=group_labels,
                                 index=group_labels.index(str(default_ref)), key="ref_group_select")

        ref_mean = float(summary.loc[summary["Group"].astype(str) == ref_group, "mean"].iloc[0])
        summary["RelMean"] = summary["mean"] / ref_mean
        summary["RelSEM"] = summary["SEM"] / ref_mean

        # Plot: absolute
        sns.set_theme(style="whitegrid")
        fig, ax = plt.subplots(figsize=(8, 5))
        palette = sns.color_palette("Set2", n_colors=len(summary))
        bars = ax.bar(summary["Group"].astype(str), summary["mean"], yerr=summary["SEM"], capsize=6,
                      color=palette, edgecolor="black")
        ax.axhline(1.0, linestyle="--", linewidth=1, color="gray", alpha=0.7)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05 * max(1, h), f"{h:.2f}",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Fold Change (2⁻ΔΔCt)")
        ax.set_xlabel("Group")
        ax.set_title(f"{plot_gene} — normalized to {hk}\nCalibrator: {calib_mode} = {calibrator_value}",
                     fontsize=13, fontweight="bold", pad=12)
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        st.pyplot(fig)

        # Plot: relative
        fig_rel, ax_rel = plt.subplots(figsize=(8, 5))
        bars_rel = ax_rel.bar(summary["Group"].astype(str), summary["RelMean"], yerr=summary["RelSEM"],
                              capsize=6, color=palette, edgecolor="black")
        ax_rel.axhline(1.0, linestyle="--", linewidth=1)
        ax_rel.set_ylabel("Relative Expression (vs. reference = 1)")
        ax_rel.set_xlabel("Group")
        ax_rel.set_title(f"{plot_gene} — normalized to {hk} | Relative to: {ref_group}")
        plt.xticks(rotation=25, ha="right")
        for b in bars_rel:
            h = b.get_height()
            ax_rel.text(b.get_x() + b.get_width()/2, h + 0.05 * max(1, h), f"{h:.2f}",
                        ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_rel)

# ==============================
# 🧫 Prism-ready table (per-sample values)
# ==============================
with st.expander("🧫 Prism-ready table (per-sample values)", expanded=False):
    ps = (
        ddct[ddct["Gene"] == plot_gene][["File", "Group", "SampleIdx", "FoldChange"]]
        .reset_index(drop=True)
    )
    ps["Group"] = pd.Categorical(ps["Group"], categories=group_names, ordered=True)
    ps = ps.sort_values(["Group", "File", "SampleIdx"]).reset_index(drop=True)
    ps["FileLabel"] = ps["File"].map(file_short)
    ps[f"Relative (/{ref_group})"] = ps["FoldChange"] / ref_mean

    # ---- Tabs ----
    tab1, tab2 = st.tabs(["📋 Detailed per-sample table", "📊 Prism matrix view"])

    # === Tab 1: Regular per-sample table ===
    with tab1:
        ps_display = ps[["FileLabel", "Group", "SampleIdx", "FoldChange", f"Relative (/{ref_group})"]]
        st.dataframe(ps_display, use_container_width=True)

    # === Tab 2: Prism-format table ===
    with tab2:
        # Pivot groups as columns for Prism
        prism_wide = ps.pivot_table(
            index="SampleIdx",
            columns="Group",
            values="FoldChange",
            aggfunc="mean"
        )
        prism_wide = prism_wide[group_names]  # maintain user order
        st.dataframe(prism_wide, use_container_width=True)

    # ---- Prepare CSVs ----
    ps_csv = ps.to_csv(index=False).encode("utf-8")
    prism_csv = prism_wide.to_csv(index=True).encode("utf-8")

# ---- Download Prism CSV (outside expander, above final Excel) ----
st.download_button(
    "⬇️ Download Prism table (CSV)",
    data=prism_csv,
    file_name=f"prism_matrix_{plot_gene}.csv",
    mime="text/csv",
)

# ---------------------------------------------
# Download bundle
# ---------------------------------------------
out_xlsx = df_to_excel_bytes(
    {
        "CT_tidy": tidy,
        "Replicates_QC": qc_df,
        "Triplicate_stats": trip_stats,  # kept in export only
        "Ct_means": agg,
        "DDCt": ddct,
    }
)
st.download_button(
    "⬇️ Download results (Excel)",
    data=out_xlsx,
    file_name="qpcr_lab_results.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)

# --- close the main container ---
st.markdown("</div>", unsafe_allow_html=True)

# Show message when no files are uploaded
else:
    st.info("Upload one or more **QuantStudio Results** .xlsx exports to begin.")