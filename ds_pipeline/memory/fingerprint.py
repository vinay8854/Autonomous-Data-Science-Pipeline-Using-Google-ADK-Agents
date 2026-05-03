"""
fingerprint.py
--------------
Extracts a lightweight metadata signature (fingerprint) from a pandas DataFrame.
The fingerprint is used as a key to look up and store strategies in memory.
"""
import hashlib
import json
import numpy as np
import pandas as pd
from typing import Any


class DataFingerprinter:
    """
    Converts a DataFrame into a deterministic fingerprint dict + hash string.
    The fingerprint captures:
      - shape (rows, cols)
      - column dtype categories (numeric / categorical / datetime / bool)
      - missing value ratio per column
      - basic numeric stats (mean, std, skew) for numeric cols
      - cardinality ratio for categorical cols
      - task type hint (classification / regression) if target provided
    """

    def extract(self, df: pd.DataFrame, target_col: str = None) -> dict:
        fingerprint: dict[str, Any] = {}

        # --- Shape ---
        fingerprint["n_rows"] = int(df.shape[0])
        fingerprint["n_cols"] = int(df.shape[1])

        # --- Column type profile ---
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        bool_cols = df.select_dtypes(include="bool").columns.tolist()
        dt_cols = df.select_dtypes(include="datetime").columns.tolist()

        fingerprint["n_numeric"] = len(numeric_cols)
        fingerprint["n_categorical"] = len(cat_cols)
        fingerprint["n_bool"] = len(bool_cols)
        fingerprint["n_datetime"] = len(dt_cols)

        # --- Missing value profile ---
        total_cells = df.shape[0] * df.shape[1]
        fingerprint["global_missing_ratio"] = round(
            float(df.isnull().sum().sum()) / max(total_cells, 1), 4
        )
        fingerprint["cols_with_missing"] = int((df.isnull().sum() > 0).sum())

        # --- Numeric stats (aggregated) ---
        if numeric_cols:
            num_df = df[numeric_cols]
            fingerprint["numeric_mean_avg"] = round(float(num_df.mean().mean()), 4)
            fingerprint["numeric_std_avg"] = round(float(num_df.std().mean()), 4)
            try:
                skews = num_df.skew()
                fingerprint["numeric_skew_avg"] = round(float(skews.mean()), 4)
            except Exception:
                fingerprint["numeric_skew_avg"] = 0.0

        # --- Categorical cardinality profile ---
        if cat_cols:
            card_ratios = [
                df[c].nunique() / max(len(df), 1) for c in cat_cols
            ]
            fingerprint["cat_cardinality_avg"] = round(float(np.mean(card_ratios)), 4)
            fingerprint["high_cardinality_cols"] = int(
                sum(r > 0.5 for r in card_ratios)
            )

        # --- Target / task type ---
        if target_col and target_col in df.columns:
            target = df[target_col].dropna()
            unique_ratio = target.nunique() / max(len(target), 1)
            if target.dtype == "object" or target.nunique() <= 20:
                fingerprint["task_type"] = "classification"
                fingerprint["n_classes"] = int(target.nunique())
            else:
                fingerprint["task_type"] = "regression"
            fingerprint["target_col"] = target_col
        else:
            fingerprint["task_type"] = "unknown"

        return fingerprint

    def to_hash(self, fingerprint: dict) -> str:
        """Produce a stable SHA-256 hash from a fingerprint dict."""
        # Sort keys for determinism
        canonical = json.dumps(fingerprint, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def similarity_score(self, fp1: dict, fp2: dict) -> float:
        """
        Compute a 0-1 similarity score between two fingerprints.
        Uses normalized absolute difference on shared numeric keys.
        """
        numeric_keys = [
            "n_rows", "n_cols", "n_numeric", "n_categorical",
            "global_missing_ratio", "numeric_skew_avg",
        ]
        scores = []
        for k in numeric_keys:
            if k in fp1 and k in fp2:
                v1, v2 = fp1[k], fp2[k]
                denom = max(abs(v1), abs(v2), 1e-6)
                scores.append(1.0 - min(abs(v1 - v2) / denom, 1.0))

        # Task type bonus
        if fp1.get("task_type") == fp2.get("task_type"):
            scores.append(1.0)
        else:
            scores.append(0.0)

        return float(np.mean(scores)) if scores else 0.0
