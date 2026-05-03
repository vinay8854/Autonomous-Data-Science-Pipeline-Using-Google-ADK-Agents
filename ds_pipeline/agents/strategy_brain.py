"""
strategy_brain.py
-----------------
LLM-powered model selection agent using Groq (Llama-3).
Queries memory for historical strategies first, then uses the LLM to select
2-3 candidate models with rationale, based on dataset fingerprint.
"""
import json
from utils.groq_client import GroqClient
from memory.memory_store import MemoryStore

SYSTEM_PROMPT = """You are an expert Machine Learning Engineer and AutoML system.
Your job is to recommend the best ML models for a given dataset based on its characteristics.

Given a dataset fingerprint (metadata), you will:
1. Analyze the data characteristics carefully
2. Recommend exactly 2-3 ML model candidates (from: XGBoost, RandomForest, SVM, LogisticRegression, Ridge, Lasso, GradientBoosting)
3. For each model, provide specific hyperparameter suggestions
4. Explain your reasoning briefly

Always respond with a valid JSON object matching this exact schema:
{
  "task_type": "classification" | "regression",
  "recommended_models": [
    {
      "name": "<model_name>",
      "reason": "<one sentence rationale>",
      "hyperparams": { "<param>": <value>, ... }
    }
  ],
  "strategy_summary": "<2-3 sentence overall recommendation>"
}"""


# Canonical model name → sklearn identifier
MODEL_REGISTRY = {
    "XGBoost":           "XGBoost",
    "RandomForest":      "RandomForest",
    "SVM":               "SVM",
    "LogisticRegression":"LogisticRegression",
    "Ridge":             "Ridge",
    "Lasso":             "Lasso",
    "GradientBoosting":  "GradientBoosting",
}


class StrategyBrain:
    """
    Worker Agent #3 — Model Selection Intelligence

    Workflow:
      1. Query MemoryStore for historical strategies matching the fingerprint
      2. If strong match found (similarity ≥ 0.85): reuse stored strategy
      3. Otherwise: call Groq LLM to reason through model selection
      4. Return structured strategy dict
    """

    MEMORY_REUSE_THRESHOLD = 0.85

    def __init__(self):
        self._groq = GroqClient()
        self._memory = MemoryStore()

    def run(self, fingerprint: dict, user_query: str = "") -> dict:
        """
        Main entry point. Returns a strategy dict:
        {
          "source": "memory" | "llm",
          "similarity": float | None,
          "task_type": str,
          "recommended_models": [...],
          "strategy_summary": str,
          "memory_hint": str | None,
        }
        """
        # --- Step 1: Memory lookup ---
        matches = self._memory.search(fingerprint, top_k=1)
        if matches and matches[0]["similarity"] >= self.MEMORY_REUSE_THRESHOLD:
            best = matches[0]
            entry = best["entry"]
            return {
                "source": "memory",
                "similarity": best["similarity"],
                "task_type": entry["fingerprint"].get("task_type", "unknown"),
                "recommended_models": [
                    {
                        "name": entry["model_name"],
                        "reason": f"Previously successful on similar data (similarity={best['similarity']:.2%})",
                        "hyperparams": entry.get("hyperparams", {}),
                    }
                ],
                "strategy_summary": (
                    f"Retrieved from memory: '{entry.get('dataset_hint', 'unknown dataset')}'. "
                    f"Previously achieved {entry.get('metrics', {})}. "
                    f"Reusing winning strategy with {entry['model_name']}."
                ),
                "memory_hint": entry.get("dataset_hint", ""),
            }

        # --- Step 2: LLM-based selection ---
        user_prompt = self._build_user_prompt(fingerprint, matches, user_query)
        raw = self._groq.chat_json(SYSTEM_PROMPT, user_prompt)

        # Validate and clean up LLM response
        strategy = self._validate_llm_response(raw, fingerprint)
        strategy["source"] = "llm"
        strategy["similarity"] = matches[0]["similarity"] if matches else None
        strategy["memory_hint"] = None

        return strategy

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_user_prompt(self, fingerprint: dict, memory_matches: list, user_query: str = "") -> str:
        lines = ["**Dataset Fingerprint:**"]
        for k, v in fingerprint.items():
            lines.append(f"  - {k}: {v}")

        if memory_matches:
            best = memory_matches[0]
            lines.append(
                f"\n**Closest memory match** (similarity={best['similarity']:.2%}):\n"
                f"  - Previous model: {best['entry'].get('model_name', 'N/A')}\n"
                f"  - Previous metrics: {best['entry'].get('metrics', {})}\n"
                f"  (Similarity too low to auto-reuse; use as an input hint only)"
            )
        else:
            lines.append("\n**No relevant memory found.** This appears to be a novel dataset type.")

        if user_query:
            lines.append(f"\n**User Instructions/Goal:**\n  \"{user_query}\"")

        lines.append(
            "\nBased on all characteristics above, recommend 2-3 ML models with hyperparameters."
        )
        return "\n".join(lines)

    def _validate_llm_response(self, raw: dict, fingerprint: dict) -> dict:
        """Ensure the LLM response has all required keys; fill defaults if missing."""
        task_type = raw.get("task_type") or fingerprint.get("task_type", "classification")

        models = raw.get("recommended_models", [])
        if not isinstance(models, list) or len(models) == 0:
            # Fallback default strategy
            if task_type == "regression":
                models = [
                    {"name": "XGBoost",     "reason": "Robust for tabular regression.", "hyperparams": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05}},
                    {"name": "RandomForest","reason": "Good baseline ensemble.",         "hyperparams": {"n_estimators": 150, "max_features": "sqrt"}},
                ]
            else:
                models = [
                    {"name": "XGBoost",     "reason": "Robust for tabular classification.", "hyperparams": {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05}},
                    {"name": "RandomForest","reason": "Reliable ensemble classifier.",       "hyperparams": {"n_estimators": 150, "max_features": "sqrt"}},
                ]

        return {
            "task_type": task_type,
            "recommended_models": models[:3],
            "strategy_summary": raw.get(
                "strategy_summary",
                "LLM-selected strategy based on dataset characteristics."
            ),
        }
