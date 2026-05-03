"""
preprocessing_agent.py
-----------------------
Autonomous data cleaning and feature engineering agent.
Handles missing values, encoding, scaling, and feature pruning.
Returns a cleaned DataFrame + a list of human-readable steps applied.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler


class PreprocessingAgent:
    """
    Worker Agent #1 — Data Cleaning & Feature Engineering

    Pipeline (in order):
      1. Drop columns with >60% missing values
      2. Impute numeric columns (median)
      3. Impute categorical columns (mode / 'Unknown')
      4. Encode categorical columns (OHE for low-card, LE for high-card)
      5. Correlation-based feature pruning (remove near-zero variance & multicollinear)
      6. Standard-scale numeric features
    """

    MISSING_DROP_THRESHOLD = 0.60   # drop col if >60% values are missing
    HIGH_CARDINALITY_LIMIT  = 10    # OHE if unique values ≤ 10, else LabelEncode
    LOW_VARIANCE_THRESHOLD  = 0.01  # drop feature if variance < this
    CORR_DROP_THRESHOLD     = 0.95  # drop one of pair if correlation > this
    TARGET_CORR_MIN         = 0.03  # drop feature if |corr with target| < this

    def __init__(self):
        self._steps: list[str] = []
        self._encoders: dict = {}
        self._scaler: StandardScaler | None = None
        self._dropped_cols: list[str] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, df: pd.DataFrame, target_col: str = None) -> tuple[pd.DataFrame, list[str]]:
        """
        Clean and engineer the DataFrame.
        Returns (cleaned_df, steps_applied).
        target_col is excluded from transformations where appropriate.
        """
        self._steps = []
        self._encoders = {}
        df = df.copy()

        # Separate target
        target_series = None
        if target_col and target_col in df.columns:
            target_series = df[target_col].copy()
            df = df.drop(columns=[target_col])

        df = self._drop_high_missing(df)
        df = self._impute_numeric(df)
        df = self._impute_categorical(df)
        df = self._encode_categorical(df)
        df = self._drop_low_variance(df)
        df = self._drop_multicollinear(df)
        if target_series is not None:
            df = self._drop_low_target_corr(df, target_series)
        df = self._scale_numeric(df)

        # Re-attach target
        if target_series is not None:
            df[target_col] = target_series.values

        return df, self._steps

    # ------------------------------------------------------------------
    # Step implementations
    # ------------------------------------------------------------------

    def _drop_high_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        miss_ratio = df.isnull().mean()
        to_drop = miss_ratio[miss_ratio > self.MISSING_DROP_THRESHOLD].index.tolist()
        if to_drop:
            df = df.drop(columns=to_drop)
            self._steps.append(
                f"Dropped {len(to_drop)} column(s) with >{int(self.MISSING_DROP_THRESHOLD*100)}% "
                f"missing values: {to_drop}"
            )
        return df

    def _impute_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        num_cols = df.select_dtypes(include="number").columns
        imputed = []
        for col in num_cols:
            if df[col].isnull().any():
                skew = df[col].skew()
                strategy = "median" if abs(skew) > 1.0 else "mean"
                fill_val = df[col].median() if strategy == "median" else df[col].mean()
                df[col] = df[col].fillna(fill_val)
                imputed.append(f"{col}({strategy})")
        if imputed:
            self._steps.append(f"Imputed numeric columns: {imputed}")
        return df

    def _impute_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include=["object", "category"]).columns
        imputed = []
        for col in cat_cols:
            if df[col].isnull().any():
                miss_pct = df[col].isnull().mean()
                if miss_pct > 0.30:
                    df[col] = df[col].fillna("Unknown")
                    imputed.append(f"{col}(Unknown)")
                else:
                    mode_val = df[col].mode()
                    fill = mode_val[0] if not mode_val.empty else "Unknown"
                    df[col] = df[col].fillna(fill)
                    imputed.append(f"{col}(mode='{fill}')")
        if imputed:
            self._steps.append(f"Imputed categorical columns: {imputed}")
        return df

    def _encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        ohe_cols, le_cols = [], []

        for col in cat_cols:
            n_unique = df[col].nunique()
            if n_unique <= self.HIGH_CARDINALITY_LIMIT:
                # One-Hot Encode
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
                ohe_cols.append(col)
            else:
                # Label Encode
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self._encoders[col] = le
                le_cols.append(col)

        if ohe_cols:
            self._steps.append(f"One-Hot Encoded (low-cardinality): {ohe_cols}")
        if le_cols:
            self._steps.append(f"Label Encoded (high-cardinality): {le_cols}")
        return df

    def _drop_low_variance(self, df: pd.DataFrame) -> pd.DataFrame:
        num_df = df.select_dtypes(include="number")
        low_var = num_df.var()[num_df.var() < self.LOW_VARIANCE_THRESHOLD].index.tolist()
        if low_var:
            df = df.drop(columns=low_var)
            self._steps.append(f"Dropped near-zero variance features (σ²<{self.LOW_VARIANCE_THRESHOLD}): {low_var}")
        return df

    def _drop_multicollinear(self, df: pd.DataFrame) -> pd.DataFrame:
        num_df = df.select_dtypes(include="number")
        if num_df.shape[1] < 2:
            return df
        corr_matrix = num_df.corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper.columns if any(upper[col] > self.CORR_DROP_THRESHOLD)]
        if to_drop:
            df = df.drop(columns=to_drop)
            self._steps.append(
                f"Dropped multicollinear features (|corr|>{self.CORR_DROP_THRESHOLD}): {to_drop}"
            )
        return df

    def _drop_low_target_corr(self, df: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
        num_df = df.select_dtypes(include="number")
        if num_df.empty:
            return df
        try:
            target_num = pd.to_numeric(target, errors="coerce")
            corr = num_df.corrwith(target_num).abs()
            to_drop = corr[corr < self.TARGET_CORR_MIN].index.tolist()
            if to_drop:
                df = df.drop(columns=to_drop)
                self._steps.append(
                    f"Pruned low target-correlation features (|corr|<{self.TARGET_CORR_MIN}): {to_drop}"
                )
        except Exception:
            pass
        return df

    def _scale_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        num_cols = df.select_dtypes(include="number").columns.tolist()
        if num_cols:
            self._scaler = StandardScaler()
            df[num_cols] = self._scaler.fit_transform(df[num_cols])
            self._steps.append(f"Standard-scaled {len(num_cols)} numeric feature(s)")
        return df
