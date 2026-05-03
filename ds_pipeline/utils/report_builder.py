"""
report_builder.py
-----------------
Assembles the final human-readable markdown report from PipelineResult.
Also used by the Streamlit app to render the downloadable PDF-style report.
"""
import time
from agents.schema import PipelineResult


class ReportBuilder:
    """Converts a PipelineResult into a structured markdown report string."""

    def build(self, result: PipelineResult, dataset_name: str = "Dataset") -> str:
        sections = []

        # ── Header ────────────────────────────────────────────────────
        sections.append(f"""# 🤖 AutoML Pipeline Report
**Dataset:** {dataset_name}
**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}
**Task Type:** {result.strategy.get('task_type', 'Unknown').upper()}
**Memory Source:** {'✅ Retrieved from Memory' if result.strategy.get('source') == 'memory' else '🧠 LLM-Generated Strategy'}

---""")

        # ── 1. Data Health Summary ─────────────────────────────────────
        fp = result.fingerprint
        sections.append(f"""## 1. 📊 Data Health Summary

| Property | Value |
|---|---|
| Shape | {fp.get('n_rows', '?')} rows × {fp.get('n_cols', '?')} columns |
| Numeric Features | {fp.get('n_numeric', 0)} |
| Categorical Features | {fp.get('n_categorical', 0)} |
| Boolean Features | {fp.get('n_bool', 0)} |
| Global Missing Rate | {fp.get('global_missing_ratio', 0)*100:.2f}% |
| Columns with Missing | {fp.get('cols_with_missing', 0)} |
| Avg Numeric Skewness | {fp.get('numeric_skew_avg', 'N/A')} |
| Task Type | {fp.get('task_type', 'Unknown')} |
""")

        # ── 2. Preprocessing Pipeline ──────────────────────────────────
        steps = result.preprocessing.get("steps", [])
        clean_df = result.preprocessing.get("clean_df")
        step_lines = "\n".join(f"- {s}" for s in steps) if steps else "- No transformations applied."
        clean_shape = f"{clean_df.shape[0]} × {clean_df.shape[1]}" if clean_df is not None else "N/A"

        sections.append(f"""## 2. 🛠️ Preprocessing Pipeline

**Final Shape after Cleaning:** `{clean_shape}`

**Transformations Applied:**
{step_lines}
""")

        # ── 3. EDA Insights ────────────────────────────────────────────
        insights = result.eda.get("insights", [])
        insight_lines = "\n".join(f"- {i}" for i in insights) if insights else "- No insights generated."
        sections.append(f"""## 3. 🔍 EDA Insights

{insight_lines}
""")

        # ── 4. Strategy ────────────────────────────────────────────────
        strategy = result.strategy
        model_rows = ""
        for m in strategy.get("recommended_models", []):
            hp_str = ", ".join(f"{k}={v}" for k, v in m.get("hyperparams", {}).items())
            model_rows += f"| {m['name']} | {m.get('reason', '')} | `{hp_str}` |\n"

        sections.append(f"""## 4. 🧠 Model Selection Strategy

**Source:** `{strategy.get('source', 'N/A').upper()}`
{f"**Memory Similarity:** {result.memory_matches[0]['similarity']:.2%}" if result.memory_matches else ""}

{strategy.get('strategy_summary', '')}

| Model | Rationale | Hyperparameters |
|---|---|---|
{model_rows}""")

        # ── 5. Model Performance ───────────────────────────────────────
        training = result.training
        if training:
            winner = training.get("winner", {})
            all_res = training.get("all_results", [])

            perf_rows = ""
            for r in all_res:
                metrics_str = " | ".join(f"{k}={v}" for k, v in r.get("metrics", {}).items() if k != "error")
                cv = f"{r.get('cv_mean', 0):.4f} ± {r.get('cv_std', 0):.4f}"
                marker = "🏆 " if r["name"] == winner.get("name") else ""
                perf_rows += f"| {marker}{r['name']} | {cv} | {metrics_str} |\n"

            winner_metrics = " | ".join(f"**{k}={v}**" for k, v in winner.get("metrics", {}).items())
            sections.append(f"""## 5. 🏆 Model Performance

| Model | CV Score (mean ± std) | Final Metrics |
|---|---|---|
{perf_rows}
**Winner: {winner.get('name', 'N/A')}** → {winner_metrics}
""")

        # ── 6. Recommendations ─────────────────────────────────────────
        winner_name = training.get("winner", {}).get("name", "the selected model") if training else "the selected model"
        sections.append(f"""## 6. 💡 Recommendations

- **Winning Model**: Use `{winner_name}` for deployment.
- **Data Quality**: Address any remaining missing values before production use.
- **Feature Engineering**: Consider domain-specific feature creation for further improvement.
- **Monitoring**: Track model performance drift after deployment.
- **Memory**: Strategy has been {'✅ saved to persistent memory' if result.memory_saved else '⚠️ NOT saved'} for future reuse.
""")

        # ── 7. Memory Persistence ──────────────────────────────────────
        if result.memory_saved:
            sections.append(f"""## 7. 💾 Memory Persistence

✅ **Strategy saved to memory** (Key: `{result.memory_key}`)

The following will be retrieved on similar future datasets:
- Preprocessing pipeline ({len(steps)} step(s))
- Winning model: `{training.get('winner', {}).get('name', 'N/A')}`
- Best metrics: `{training.get('winner', {}).get('metrics', {})}`
""")

        # ── Errors (if any) ────────────────────────────────────────────
        if result.errors:
            err_lines = "\n".join(f"- ⚠️ {e}" for e in result.errors)
            sections.append(f"""## ⚠️ Pipeline Warnings

{err_lines}
""")

        return "\n".join(sections)
