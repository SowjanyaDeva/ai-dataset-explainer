import streamlit as st
import pandas as pd
import numpy as np
import ollama
import json
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dataset Explainer",
    page_icon="🔍",
    layout="wide",
)

# ── Minimal custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background: #0f1117; }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 10px;
    }
    .section-header {
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6b7280;
        margin: 24px 0 12px;
    }
    .ai-insight {
        background: #111827;
        border-left: 3px solid #6366f1;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin: 8px 0;
        font-size: 14px;
        line-height: 1.7;
        color: #d1d5db;
    }
    .col-card {
        background: #1a1d27;
        border: 1px solid #2a2d3a;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 12px;
        transition: border-color 0.2s;
    }
    .col-name {
        font-size: 15px;
        font-weight: 600;
        color: #f9fafb;
        margin-bottom: 4px;
    }
    .col-type {
        font-size: 11px;
        background: #1e2030;
        color: #818cf8;
        border: 1px solid #3730a3;
        border-radius: 12px;
        padding: 2px 10px;
        display: inline-block;
        margin-bottom: 10px;
    }
    .stat-row {
        display: flex;
        justify-content: space-between;
        font-size: 12px;
        color: #9ca3af;
        padding: 3px 0;
        border-bottom: 1px solid #1f2937;
    }
    .stat-val { color: #e5e7eb; font-weight: 500; }
    .warn-pill {
        font-size: 11px;
        background: #451a03;
        color: #fb923c;
        border-radius: 12px;
        padding: 2px 10px;
        display: inline-block;
        margin: 4px 4px 0 0;
    }
    .good-pill {
        font-size: 11px;
        background: #052e16;
        color: #4ade80;
        border-radius: 12px;
        padding: 2px 10px;
        display: inline-block;
        margin: 4px 4px 0 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def profile_dataframe(df: pd.DataFrame) -> dict:
    """Build a structured profile of the dataframe."""
    profile = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": {},
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(df.isnull().sum().sum()),
    }

    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        nulls = int(series.isnull().sum())
        null_pct = round(nulls / len(df) * 100, 1)

        col_info = {
            "dtype": dtype,
            "nulls": nulls,
            "null_pct": null_pct,
            "unique": int(series.nunique()),
            "unique_pct": round(series.nunique() / len(df) * 100, 1),
        }

        if pd.api.types.is_numeric_dtype(series):
            col_info.update({
                "min": round(float(series.min()), 4) if not series.isnull().all() else None,
                "max": round(float(series.max()), 4) if not series.isnull().all() else None,
                "mean": round(float(series.mean()), 4) if not series.isnull().all() else None,
                "median": round(float(series.median()), 4) if not series.isnull().all() else None,
                "std": round(float(series.std()), 4) if not series.isnull().all() else None,
                "zeros": int((series == 0).sum()),
                "negatives": int((series < 0).sum()),
            })
            # Outlier detection using IQR
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
            col_info["outliers_iqr"] = outliers

        elif pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            top_vals = series.value_counts().head(5).to_dict()
            col_info["top_values"] = {str(k): int(v) for k, v in top_vals.items()}
            col_info["avg_length"] = round(series.dropna().astype(str).str.len().mean(), 1)

        elif pd.api.types.is_datetime64_any_dtype(series):
            col_info["min_date"] = str(series.min())
            col_info["max_date"] = str(series.max())
            col_info["date_range_days"] = (series.max() - series.min()).days if not series.isnull().all() else None

        profile["columns"][col] = col_info

    return profile


def ask_ollama(prompt: str, model: str) -> str:
    """Send a prompt to Ollama and return the response text."""
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"]
    except Exception as e:
        return f"⚠️ Ollama error: {str(e)}\n\nMake sure Ollama is running (`ollama serve`) and the model is pulled."


def build_overview_prompt(profile: dict, filename: str) -> str:
    return f"""You are a senior data analyst. A data engineer has uploaded a CSV file called "{filename}".
Here is a statistical profile of the dataset:

- Rows: {profile['shape']['rows']:,}
- Columns: {profile['shape']['columns']}
- Duplicate rows: {profile['duplicate_rows']}
- Total missing cells: {profile['total_missing_cells']}
- Column names and types: {', '.join([f"{c} ({v['dtype']})" for c, v in profile['columns'].items()])}

In 3-5 sentences, write a plain English overview of what this dataset likely contains, what it could be used for, and the most important things a data engineer should know about it. Be specific and practical. Do not use bullet points — write as flowing sentences."""


def build_column_prompt(col_name: str, col_info: dict, total_rows: int) -> str:
    return f"""You are a data analyst. Analyse this single column from a dataset and write 2-3 sentences of plain English insight.

Column name: "{col_name}"
Data type: {col_info['dtype']}
Total rows: {total_rows:,}
Missing values: {col_info['nulls']} ({col_info['null_pct']}%)
Unique values: {col_info['unique']} ({col_info['unique_pct']}%)
Additional stats: {json.dumps({k: v for k, v in col_info.items() if k not in ['dtype', 'nulls', 'null_pct', 'unique', 'unique_pct']}, default=str)}

Focus on: what this column probably represents, data quality issues, and one specific thing a data engineer should watch out for. Be concise and practical. No bullet points."""


def build_questions_prompt(profile: dict, filename: str) -> str:
    cols = list(profile["columns"].keys())
    return f"""You are a senior data analyst reviewing a dataset called "{filename}" with {profile['shape']['rows']:,} rows and columns: {', '.join(cols)}.

Write exactly 5 interesting analytical questions someone could investigate using this data. Make them specific to the actual column names. Format as a numbered list only, no extra text."""


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    model_name = st.text_input(
        "Ollama model",
        value="llama3.2",
        help="Must be pulled first: ollama pull llama3.2"
    )
    st.markdown("---")
    st.markdown("**How to run Ollama:**")
    st.code("ollama pull llama3.2\nollama serve", language="bash")
    st.markdown("---")
    analyze_all = st.checkbox("Analyse every column with AI", value=False,
                               help="Slower but more thorough. Uncheck to only run overview.")
    st.markdown("---")
    st.markdown("**About this app**")
    st.caption("Upload any CSV → get an AI-powered plain-English report. Built with Ollama + Streamlit. No API keys. Free forever.")


# ── Main UI ────────────────────────────────────────────────────────────────────
st.title("🔍 AI Dataset Explainer")
st.caption("Drop in any CSV file and get a full AI-powered explanation of your data.")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is None:
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📊 What it does**")
        st.caption("Profiles every column — nulls, types, distributions, outliers, top values")
    with col2:
        st.markdown("**🤖 AI insights**")
        st.caption("Local AI writes plain-English explanations of what each column means and what to watch out for")
    with col3:
        st.markdown("**💡 Suggested questions**")
        st.caption("AI generates 5 analytical questions you could investigate with this dataset")
    st.info("👆 Upload a CSV to get started. Try a dataset from [Kaggle](https://www.kaggle.com/datasets) — any CSV works.")
    st.stop()


# ── Load + Profile ─────────────────────────────────────────────────────────────
try:
    df = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

filename = uploaded_file.name
profile = profile_dataframe(df)

# ── Top metrics ────────────────────────────────────────────────────────────────
st.markdown(f"### `{filename}`")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rows", f"{profile['shape']['rows']:,}")
m2.metric("Columns", profile['shape']['columns'])
m3.metric("Missing cells", f"{profile['total_missing_cells']:,}")
m4.metric("Duplicate rows", f"{profile['duplicate_rows']:,}")

# ── Data preview ───────────────────────────────────────────────────────────────
with st.expander("📋 Preview first 10 rows", expanded=False):
    st.dataframe(df.head(10), use_container_width=True)

st.markdown("---")

# ── AI Overview ────────────────────────────────────────────────────────────────
st.markdown("### 🤖 AI Overview")
with st.spinner(f"Asking {model_name} to explain your dataset..."):
    overview = ask_ollama(build_overview_prompt(profile, filename), model_name)

st.markdown(f'<div class="ai-insight">{overview}</div>', unsafe_allow_html=True)

# ── AI Questions ───────────────────────────────────────────────────────────────
st.markdown("### 💡 Suggested questions to investigate")
with st.spinner("Generating analytical questions..."):
    questions = ask_ollama(build_questions_prompt(profile, filename), model_name)
st.markdown(f'<div class="ai-insight">{questions}</div>', unsafe_allow_html=True)

# ── Column-by-column breakdown ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📊 Column breakdown")

for col_name, col_info in profile["columns"].items():
    with st.container():
        st.markdown(f'<div class="col-card">', unsafe_allow_html=True)

        left, right = st.columns([1, 1])

        with left:
            st.markdown(f'<div class="col-name">{col_name}</div>', unsafe_allow_html=True)
            st.markdown(f'<span class="col-type">{col_info["dtype"]}</span>', unsafe_allow_html=True)

            # Null warning pill
            if col_info["null_pct"] > 20:
                st.markdown(f'<span class="warn-pill">⚠ {col_info["null_pct"]}% missing</span>', unsafe_allow_html=True)
            elif col_info["null_pct"] > 0:
                st.markdown(f'<span class="warn-pill">{col_info["null_pct"]}% missing</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="good-pill">✓ No nulls</span>', unsafe_allow_html=True)

            # Numeric outlier warning
            if "outliers_iqr" in col_info and col_info["outliers_iqr"] > 0:
                st.markdown(f'<span class="warn-pill">⚠ {col_info["outliers_iqr"]} outliers</span>', unsafe_allow_html=True)

            # High cardinality
            if col_info["unique_pct"] == 100:
                st.markdown('<span class="good-pill">Likely ID column</span>', unsafe_allow_html=True)
            elif col_info["unique_pct"] > 90:
                st.markdown('<span class="warn-pill">Very high cardinality</span>', unsafe_allow_html=True)

        with right:
            # Stats table
            stats_html = '<div class="stat-row"><span>Unique values</span><span class="stat-val">{:,} ({}%)</span></div>'.format(
                col_info["unique"], col_info["unique_pct"])

            if "mean" in col_info:
                stats_html += '<div class="stat-row"><span>Mean</span><span class="stat-val">{}</span></div>'.format(col_info["mean"])
                stats_html += '<div class="stat-row"><span>Min / Max</span><span class="stat-val">{} / {}</span></div>'.format(col_info["min"], col_info["max"])
                if col_info.get("negatives", 0) > 0:
                    stats_html += '<div class="stat-row"><span>Negative values</span><span class="stat-val">{}</span></div>'.format(col_info["negatives"])

            elif "top_values" in col_info:
                top = list(col_info["top_values"].items())[:3]
                for k, v in top:
                    stats_html += '<div class="stat-row"><span>"{}"</span><span class="stat-val">{:,}×</span></div>'.format(
                        str(k)[:25], v)

            elif "min_date" in col_info:
                stats_html += '<div class="stat-row"><span>Date range</span><span class="stat-val">{} days</span></div>'.format(
                    col_info.get("date_range_days", "?"))

            st.markdown(stats_html, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        # AI column insight
        if analyze_all:
            with st.spinner(f"AI analysing '{col_name}'..."):
                insight = ask_ollama(build_column_prompt(col_name, col_info, profile["shape"]["rows"]), model_name)
            st.markdown(f'<div class="ai-insight" style="margin:0 0 16px">{insight}</div>', unsafe_allow_html=True)


# ── Download report ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 📥 Download report")

report_lines = [
    f"# AI Dataset Report: {filename}",
    f"Generated by AI Dataset Explainer\n",
    f"## Summary",
    f"- Rows: {profile['shape']['rows']:,}",
    f"- Columns: {profile['shape']['columns']}",
    f"- Missing cells: {profile['total_missing_cells']:,}",
    f"- Duplicate rows: {profile['duplicate_rows']:,}\n",
    f"## AI Overview\n{overview}\n",
    f"## Suggested Questions\n{questions}\n",
    f"## Column Details",
]

for col_name, col_info in profile["columns"].items():
    report_lines.append(f"\n### {col_name}")
    report_lines.append(f"- Type: {col_info['dtype']}")
    report_lines.append(f"- Missing: {col_info['nulls']} ({col_info['null_pct']}%)")
    report_lines.append(f"- Unique values: {col_info['unique']} ({col_info['unique_pct']}%)")
    if "mean" in col_info:
        report_lines.append(f"- Mean: {col_info['mean']}, Min: {col_info['min']}, Max: {col_info['max']}")
        report_lines.append(f"- Outliers (IQR): {col_info['outliers_iqr']}")
    if "top_values" in col_info:
        top_str = ", ".join([f'"{k}" ({v}x)' for k, v in list(col_info["top_values"].items())[:3]])
        report_lines.append(f"- Top values: {top_str}")

report_text = "\n".join(report_lines)

st.download_button(
    label="⬇️ Download Markdown Report",
    data=report_text,
    file_name=f"{filename.replace('.csv', '')}_ai_report.md",
    mime="text/markdown",
)