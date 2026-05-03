"""
root_agent.py
-------------
Orchestrator / Manager Agent.
Coordinates the full pipeline:
  Fingerprint → Memory Lookup → Preprocessing → EDA → Strategy → Training → Memory Save → Report
"""
import pandas as pd
from memory.fingerprint import DataFingerprinter
from memory.memory_store import MemoryStore
from agents.preprocessing_agent import PreprocessingAgent
from agents.eda_agent import EDAAgent
from agents.strategy_brain import StrategyBrain
from agents.model_trainer import ModelTrainer
from agents.schema import PipelineResult


class RootAgent:
    """
    Manager Agent — Event-driven orchestration of all worker agents.

    Usage:
        agent = RootAgent()
        result = agent.run(df, target_col="Survived", user_query="Predict survival")
    """

    def __init__(self):
        self._fingerprinter  = DataFingerprinter()
        self._memory         = MemoryStore()
        self._preprocessor   = PreprocessingAgent()
        self._eda            = EDAAgent()
        self._strategy       = StrategyBrain()
        self._trainer        = ModelTrainer()

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        df: pd.DataFrame,
        target_col: str,
        user_query: str = "",
        status_callback=None,   # callable(step_name, message) for UI updates
    ) -> PipelineResult:
        """
        Run the full autonomous pipeline.
        status_callback(step, msg) is called at each stage for live UI updates.
        """
        result = PipelineResult()

        def _update(step: str, msg: str):
            result.add_log(f"[{step}] {msg}")
            if status_callback:
                status_callback(step, msg)

        # ── Step 1: Fingerprint ────────────────────────────────────────
        _update("Fingerprint", "Extracting dataset fingerprint...")
        try:
            fp = self._fingerprinter.extract(df, target_col=target_col)
            result.fingerprint = fp
            _update("Fingerprint", f"✅ Fingerprint extracted — task: {fp.get('task_type')}, "
                    f"shape: {fp['n_rows']}×{fp['n_cols']}")
        except Exception as e:
            result.errors.append(f"Fingerprinting failed: {e}")
            _update("Fingerprint", f"❌ Failed: {e}")
            return result

        # ── Step 2: Memory Lookup ──────────────────────────────────────
        _update("Memory", f"Querying memory ({self._memory.count()} stored strategies)...")
        try:
            matches = self._memory.search(fp, top_k=1)
            result.memory_matches = matches
            if matches:
                sim = matches[0]["similarity"]
                hint = matches[0]["entry"].get("dataset_hint", "")
                _update("Memory", f"✅ Found memory match (similarity={sim:.2%}) — '{hint}'")
            else:
                _update("Memory", "ℹ️ No relevant memory found — cold start.")
        except Exception as e:
            result.errors.append(f"Memory lookup failed: {e}")
            _update("Memory", f"⚠️ Memory lookup error (continuing): {e}")

        # ── Step 3: Preprocessing ──────────────────────────────────────
        _update("Preprocessing", "Running autonomous data cleaning...")
        try:
            clean_df, steps = self._preprocessor.run(df, target_col=target_col)
            result.preprocessing = {"clean_df": clean_df, "steps": steps}
            _update("Preprocessing", f"✅ Cleaned — {len(steps)} transformation(s) applied. "
                    f"Shape: {clean_df.shape}")
        except Exception as e:
            result.errors.append(f"Preprocessing failed: {e}")
            _update("Preprocessing", f"❌ Failed: {e}")
            return result

        # ── Step 4: EDA ────────────────────────────────────────────────
        _update("EDA", "Running exploratory data analysis...")
        try:
            eda_result = self._eda.run(df, clean_df, target_col=target_col)
            result.eda = eda_result
            _update("EDA", f"✅ EDA complete — {len(eda_result['insights'])} insights generated.")
        except Exception as e:
            result.errors.append(f"EDA failed: {e}")
            _update("EDA", f"⚠️ EDA error (continuing): {e}")
            result.eda = {"stats": {}, "insights": [f"EDA error: {e}"], "figures": {}}

        # ── Step 5: Strategy Brain ─────────────────────────────────────
        _update("Strategy", "Consulting Strategy Brain (Groq LLM)...")
        try:
            strategy = self._strategy.run(fp, user_query=user_query)
            result.strategy = strategy
            source = strategy.get("source", "llm")
            models = [m["name"] for m in strategy.get("recommended_models", [])]
            _update("Strategy", f"✅ Strategy from [{source.upper()}] — candidates: {models}")
        except Exception as e:
            result.errors.append(f"Strategy Brain failed: {e}")
            _update("Strategy", f"⚠️ Strategy error — using defaults: {e}")
            task = fp.get("task_type", "classification")
            result.strategy = {
                "source": "fallback",
                "task_type": task,
                "recommended_models": [
                    {"name": "RandomForest", "reason": "Default fallback",
                     "hyperparams": {"n_estimators": 100}},
                ],
                "strategy_summary": "Fallback strategy used due to LLM error.",
            }

        # ── Step 6: Model Training ─────────────────────────────────────
        _update("Training", "Training and evaluating candidate models (5-fold CV)...")
        try:
            task_type = result.strategy.get("task_type", fp.get("task_type", "classification"))
            models    = result.strategy.get("recommended_models", [])
            training  = self._trainer.run(clean_df, target_col, task_type, models)
            result.training = training
            winner = training["winner"]
            _update(
                "Training",
                f"✅ Winner: **{winner['name']}** | "
                f"CV={winner['cv_mean']:.4f} ± {winner['cv_std']:.4f} | "
                f"Metrics: {winner['metrics']}"
            )
        except Exception as e:
            result.errors.append(f"Model training failed: {e}")
            _update("Training", f"❌ Training failed: {e}")
            return result

        # ── Step 7: Feedback Loop — Save to Memory ─────────────────────
        _update("Memory", "Saving winning strategy to memory (feedback loop)...")
        try:
            winner   = result.training["winner"]
            hint     = self._build_dataset_hint(fp, user_query)
            mem_key  = self._memory.save(
                fingerprint=fp,
                preprocessing_steps=result.preprocessing["steps"],
                model_name=winner["name"],
                hyperparams=winner.get("hyperparams", {}),
                metrics=winner["metrics"],
                dataset_hint=hint,
            )
            result.memory_saved = True
            result.memory_key   = mem_key
            _update("Memory", f"✅ Strategy saved to memory (key={mem_key}) — '{hint}'")
        except Exception as e:
            result.errors.append(f"Memory save failed: {e}")
            _update("Memory", f"⚠️ Could not save to memory: {e}")

        _update("Done", "🎉 Pipeline complete!")
        return result

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _build_dataset_hint(self, fp: dict, user_query: str) -> str:
        rows = fp.get("n_rows", "?")
        cols = fp.get("n_cols", "?")
        task = fp.get("task_type", "unknown")
        base = f"{task.capitalize()} task | {rows}×{cols}"
        if user_query:
            short_q = user_query[:60].strip()
            return f"{base} | Query: '{short_q}'"
        return base
