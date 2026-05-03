"""
eda_agent.py
------------
Exploratory Data Analysis agent.
Produces statistical summaries, correlation analysis, and Plotly figures.
All outputs are stored in a structured result dict consumed by ReportBuilder.
"""
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class EDAAgent:
    """
    Worker Agent #2 — Exploratory Data Analysis

    Produces:
      - Basic statistics (describe)
      - Missing value summary (pre-clean)
      - Correlation heatmap (Plotly)
      - Distribution plots for numeric columns (Plotly)
      - Class balance chart for classification targets
      - Key text insights (top correlations, anomalies)
    """

    def run(self, raw_df: pd.DataFrame, clean_df: pd.DataFrame, target_col: str = None) -> dict:
        """
        Runs the full EDA suite.
        raw_df  : original uploaded dataframe (before preprocessing)
        clean_df: cleaned dataframe (after preprocessing)
        Returns a dict with keys: stats, insights, figures
        """
        result = {
            "stats": {},
            "insights": [],
            "figures": {},
        }

        result["stats"]["shape"]       = raw_df.shape
        result["stats"]["describe"]    = raw_df.describe(include="all").to_dict()
        result["stats"]["missing"]     = raw_df.isnull().sum().to_dict()
        result["stats"]["dtypes"]      = raw_df.dtypes.astype(str).to_dict()
        result["stats"]["n_duplicates"]= int(raw_df.duplicated().sum())

        # ---- Figures ----
        result["figures"]["correlation_heatmap"] = self._correlation_heatmap(clean_df, target_col)
        result["figures"]["distributions"]       = self._distribution_plots(raw_df)
        result["figures"]["missing_bar"]         = self._missing_bar(raw_df)

        if target_col and target_col in raw_df.columns:
            result["figures"]["target_dist"] = self._target_distribution(raw_df, target_col)

        # ---- Insights ----
        result["insights"] = self._generate_insights(raw_df, clean_df, target_col)

        return result

    # ------------------------------------------------------------------
    # Figure builders
    # ------------------------------------------------------------------

    def _correlation_heatmap(self, df: pd.DataFrame, target_col: str = None) -> go.Figure:
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] < 2:
            fig = go.Figure()
            fig.update_layout(title="Not enough numeric columns for correlation")
            return fig

        corr = num_df.corr()
        fig = px.imshow(
            corr,
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            title="📊 Feature Correlation Heatmap",
            aspect="auto",
            text_auto=".2f",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#0f1117",
            font=dict(color="#e0e0e0"),
            title_font_size=16,
        )
        return fig

    def _distribution_plots(self, df: pd.DataFrame) -> go.Figure:
        num_cols = df.select_dtypes(include="number").columns.tolist()[:8]  # max 8
        if not num_cols:
            return go.Figure()

        n_cols = min(3, len(num_cols))
        n_rows = (len(num_cols) + n_cols - 1) // n_cols

        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=[f"📈 {c}" for c in num_cols],
        )

        for i, col in enumerate(num_cols):
            row = i // n_cols + 1
            col_idx = i % n_cols + 1
            data = df[col].dropna()
            fig.add_trace(
                go.Histogram(
                    x=data,
                    name=col,
                    marker_color="#7c3aed",
                    opacity=0.8,
                    showlegend=False,
                ),
                row=row, col=col_idx,
            )

        fig.update_layout(
            title="📉 Feature Distributions",
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#1a1a2e",
            font=dict(color="#e0e0e0"),
            height=300 * n_rows,
        )
        return fig

    def _missing_bar(self, df: pd.DataFrame) -> go.Figure:
        miss = df.isnull().mean().sort_values(ascending=False)
        miss = miss[miss > 0]

        if miss.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="✅ No missing values found!",
                xref="paper", yref="paper", x=0.5, y=0.5,
                showarrow=False, font=dict(size=18, color="#22c55e"),
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0f1117")
            return fig

        fig = px.bar(
            x=miss.index, y=miss.values * 100,
            title="🕳️ Missing Value % per Column",
            labels={"x": "Column", "y": "Missing (%)"},
            color=miss.values,
            color_continuous_scale="Reds",
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#1a1a2e",
            font=dict(color="#e0e0e0"),
            showlegend=False,
        )
        return fig

    def _target_distribution(self, df: pd.DataFrame, target_col: str) -> go.Figure:
        target = df[target_col].dropna()
        if target.dtype == "object" or target.nunique() <= 20:
            counts = target.value_counts()
            fig = px.pie(
                values=counts.values,
                names=counts.index.astype(str),
                title=f"🎯 Target Distribution: {target_col}",
                hole=0.4,
                color_discrete_sequence=px.colors.sequential.Plasma_r,
            )
        else:
            fig = px.histogram(
                df, x=target_col,
                title=f"🎯 Target Distribution: {target_col}",
                nbins=40,
                color_discrete_sequence=["#7c3aed"],
            )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            font=dict(color="#e0e0e0"),
        )
        return fig

    # ------------------------------------------------------------------
    # Text insight generation
    # ------------------------------------------------------------------

    def _generate_insights(self, raw_df: pd.DataFrame, clean_df: pd.DataFrame, target_col: str) -> list[str]:
        insights = []

        # Duplicate rows
        dupes = raw_df.duplicated().sum()
        if dupes > 0:
            insights.append(f"⚠️ Found **{dupes}** duplicate rows in the dataset.")
        else:
            insights.append("✅ No duplicate rows detected.")

        # Missing values
        miss_cols = raw_df.isnull().sum()
        miss_cols = miss_cols[miss_cols > 0]
        if not miss_cols.empty:
            worst = miss_cols.idxmax()
            insights.append(
                f"🕳️ Highest missing rate: **{worst}** ({miss_cols[worst]/len(raw_df)*100:.1f}% missing)."
            )

        # Top correlations
        num_df = raw_df.select_dtypes(include="number")
        if num_df.shape[1] >= 2:
            corr = num_df.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            if not upper.stack().empty:
                top_pair = upper.stack().idxmax()
                top_val  = upper.stack().max()
                insights.append(
                    f"🔗 Strongest correlation: **{top_pair[0]}** ↔ **{top_pair[1]}** "
                    f"(|r| = {top_val:.3f})."
                )

        # Target insight
        if target_col and target_col in raw_df.columns:
            target = raw_df[target_col].dropna()
            if target.dtype == "object" or target.nunique() <= 20:
                vc = target.value_counts(normalize=True)
                majority = vc.iloc[0]
                insights.append(
                    f"🎯 Target **{target_col}**: {target.nunique()} class(es). "
                    f"Majority class = {majority*100:.1f}% "
                    f"({'imbalanced' if majority > 0.70 else 'balanced'})."
                )
            else:
                insights.append(
                    f"🎯 Target **{target_col}**: min={target.min():.2f}, "
                    f"max={target.max():.2f}, mean={target.mean():.2f}."
                )

        # Feature count change after preprocessing
        raw_feat = raw_df.shape[1] - (1 if target_col in raw_df.columns else 0)
        clean_feat = clean_df.shape[1] - (1 if target_col in clean_df.columns else 0)
        insights.append(
            f"🛠️ Preprocessing reduced features from **{raw_feat}** → **{clean_feat}** "
            f"({raw_feat - clean_feat} dropped)."
        )

        return insights
