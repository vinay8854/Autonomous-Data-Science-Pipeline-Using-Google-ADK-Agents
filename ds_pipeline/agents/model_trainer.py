"""
model_trainer.py
----------------
Model training, 5-fold cross-validation, hyperparameter tuning, and evaluation.
Supports both classification and regression tasks.
Returns metrics, feature importance, and the winning model.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.preprocessing import label_binarize

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# -----------------------------------------------------------------------
# Model Factory
# -----------------------------------------------------------------------

def _build_model(name: str, task: str, hyperparams: dict):
    """Instantiate a sklearn-compatible model by name."""
    hp = hyperparams or {}

    if name == "XGBoost":
        if not XGBOOST_AVAILABLE:
            name = "GradientBoosting"
        elif task == "classification":
            return XGBClassifier(
                n_estimators=hp.get("n_estimators", 200),
                max_depth=hp.get("max_depth", 4),
                learning_rate=hp.get("learning_rate", 0.05),
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
                verbosity=0,
            )
        else:
            return XGBRegressor(
                n_estimators=hp.get("n_estimators", 200),
                max_depth=hp.get("max_depth", 5),
                learning_rate=hp.get("learning_rate", 0.05),
                random_state=42,
                verbosity=0,
            )

    if name == "RandomForest":
        if task == "classification":
            return RandomForestClassifier(
                n_estimators=hp.get("n_estimators", 150),
                max_features=hp.get("max_features", "sqrt"),
                random_state=42, n_jobs=-1,
            )
        else:
            return RandomForestRegressor(
                n_estimators=hp.get("n_estimators", 150),
                max_features=hp.get("max_features", "sqrt"),
                random_state=42, n_jobs=-1,
            )

    if name == "GradientBoosting":
        if task == "classification":
            return GradientBoostingClassifier(
                n_estimators=hp.get("n_estimators", 200),
                max_depth=hp.get("max_depth", 4),
                learning_rate=hp.get("learning_rate", 0.05),
                random_state=42,
            )
        else:
            return GradientBoostingRegressor(
                n_estimators=hp.get("n_estimators", 200),
                max_depth=hp.get("max_depth", 5),
                learning_rate=hp.get("learning_rate", 0.05),
                random_state=42,
            )

    if name == "SVM":
        if task == "classification":
            return SVC(
                C=hp.get("C", 1.0),
                kernel=hp.get("kernel", "rbf"),
                probability=True,
                random_state=42,
            )
        else:
            return SVR(C=hp.get("C", 1.0), kernel=hp.get("kernel", "rbf"))

    if name == "LogisticRegression":
        return LogisticRegression(
            C=hp.get("C", 1.0), max_iter=1000, random_state=42, n_jobs=-1
        )

    if name == "Ridge":
        return Ridge(alpha=hp.get("alpha", 1.0))

    if name == "Lasso":
        return Lasso(alpha=hp.get("alpha", 0.01), max_iter=5000)

    raise ValueError(f"Unknown model: {name}")


# -----------------------------------------------------------------------
# Model Trainer Agent
# -----------------------------------------------------------------------

class ModelTrainer:
    """
    Worker Agent #4 — Training, CV, Evaluation

    For each recommended model candidate:
      1. Build the model from name + hyperparams
      2. 5-fold cross-validation
      3. Final fit on full training data
      4. Compute evaluation metrics
      5. Extract feature importance (if available)

    Returns the winning model entry + comparison chart.
    """

    N_FOLDS = 5

    def run(
        self,
        df: pd.DataFrame,
        target_col: str,
        task_type: str,
        recommended_models: list[dict],
    ) -> dict:
        """
        Train & evaluate all candidate models.
        Returns:
          {
            "winner": { name, model_obj, metrics, hyperparams },
            "all_results": [ {name, cv_mean, cv_std, metrics} ],
            "figures": { comparison_chart, feature_importance },
          }
        """
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        X = df.drop(columns=[target_col]).select_dtypes(include="number")
        y = df[target_col]

        # Encode target if classification
        if task_type == "classification" and y.dtype == "object":
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(y), name=target_col)

        y = y.fillna(y.mode()[0] if task_type == "classification" else y.mean())

        cv = StratifiedKFold(n_splits=self.N_FOLDS, shuffle=True, random_state=42) \
             if task_type == "classification" \
             else KFold(n_splits=self.N_FOLDS, shuffle=True, random_state=42)

        all_results = []

        for candidate in recommended_models:
            name = candidate.get("name", "XGBoost")
            hp   = candidate.get("hyperparams", {})
            try:
                model = _build_model(name, task_type, hp)
                scores = self._cross_validate(model, X, y, task_type, cv)
                model.fit(X, y)   # final fit
                metrics = self._evaluate(model, X, y, task_type)
                all_results.append({
                    "name":    name,
                    "model":   model,
                    "cv_mean": scores["cv_mean"],
                    "cv_std":  scores["cv_std"],
                    "metrics": metrics,
                    "hyperparams": hp,
                })
            except Exception as e:
                all_results.append({
                    "name": name, "model": None,
                    "cv_mean": 0.0, "cv_std": 0.0,
                    "metrics": {"error": str(e)},
                    "hyperparams": hp,
                })

        # Pick winner by CV mean score
        valid = [r for r in all_results if r["model"] is not None]
        if not valid:
            raise RuntimeError("All model candidates failed during training.")
        winner = max(valid, key=lambda r: r["cv_mean"])

        figures = {
            "comparison_chart":   self._comparison_chart(all_results, task_type),
            "feature_importance": self._feature_importance_chart(winner, X.columns.tolist()),
        }

        return {
            "winner":      winner,
            "all_results": all_results,
            "figures":     figures,
            "feature_names": X.columns.tolist(),
        }

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------

    def _cross_validate(self, model, X, y, task_type, cv) -> dict:
        scoring = "f1_weighted" if task_type == "classification" else "r2"
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
            return {"cv_mean": float(scores.mean()), "cv_std": float(scores.std())}
        except Exception:
            return {"cv_mean": 0.0, "cv_std": 0.0}

    def _evaluate(self, model, X, y, task_type) -> dict:
        y_pred = model.predict(X)
        if task_type == "classification":
            metrics = {
                "accuracy": round(float(accuracy_score(y, y_pred)), 4),
                "f1_weighted": round(float(f1_score(y, y_pred, average="weighted", zero_division=0)), 4),
            }
            try:
                y_prob = model.predict_proba(X)
                if y.nunique() == 2:
                    metrics["auc_roc"] = round(float(roc_auc_score(y, y_prob[:, 1])), 4)
                else:
                    yb = label_binarize(y, classes=sorted(y.unique()))
                    metrics["auc_roc"] = round(float(roc_auc_score(yb, y_prob, multi_class="ovr")), 4)
            except Exception:
                pass
        else:
            metrics = {
                "rmse": round(float(np.sqrt(mean_squared_error(y, y_pred))), 4),
                "mae":  round(float(mean_absolute_error(y, y_pred)), 4),
                "r2":   round(float(r2_score(y, y_pred)), 4),
            }
        return metrics

    # ------------------------------------------------------------------
    # Figure builders
    # ------------------------------------------------------------------

    def _comparison_chart(self, results: list, task_type: str) -> go.Figure:
        names     = [r["name"] for r in results]
        cv_means  = [r["cv_mean"] for r in results]
        cv_stds   = [r["cv_std"]  for r in results]
        metric_label = "F1-Score (CV)" if task_type == "classification" else "R² (CV)"

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=names, y=cv_means,
            error_y=dict(type="data", array=cv_stds, visible=True),
            marker=dict(
                color=cv_means,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title=metric_label),
            ),
            text=[f"{v:.3f}" for v in cv_means],
            textposition="outside",
        ))
        fig.update_layout(
            title=f"🏆 Model Comparison — {metric_label} (5-Fold CV)",
            xaxis_title="Model",
            yaxis_title=metric_label,
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#1a1a2e",
            font=dict(color="#e0e0e0"),
            showlegend=False,
        )
        return fig

    def _feature_importance_chart(self, winner: dict, feature_names: list) -> go.Figure:
        model = winner.get("model")
        if model is None:
            return go.Figure()

        importance = None
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
        elif hasattr(model, "coef_"):
            coef = model.coef_
            importance = np.abs(coef).flatten()[:len(feature_names)]

        if importance is None or len(importance) == 0:
            fig = go.Figure()
            fig.add_annotation(text="Feature importance not available for this model.",
                               xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0f1117")
            return fig

        # Align lengths
        n = min(len(importance), len(feature_names))
        importance = importance[:n]
        feature_names = feature_names[:n]

        sorted_idx  = np.argsort(importance)[-15:]   # top 15
        sorted_imp  = importance[sorted_idx]
        sorted_feat = [feature_names[i] for i in sorted_idx]

        fig = go.Figure(go.Bar(
            x=sorted_imp,
            y=sorted_feat,
            orientation="h",
            marker=dict(color=sorted_imp, colorscale="Plasma"),
        ))
        fig.update_layout(
            title=f"🔍 Feature Importance — {winner['name']}",
            xaxis_title="Importance",
            yaxis_title="Feature",
            template="plotly_dark",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#1a1a2e",
            font=dict(color="#e0e0e0"),
            height=max(400, 30 * len(sorted_feat)),
        )
        return fig
