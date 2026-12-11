import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train_and_evaluate_models(
    hourly_regime_df: pd.DataFrame,
    target_col: str = "Global_active_power",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """Train baseline and nonlinear forecasting models with a chronological split."""
    df = hourly_regime_df.sort_index().copy()

    drop_cols = {target_col}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df[target_col]

    split_idx = int(len(df) * (1.0 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "RandomForest": RandomForestRegressor(
            n_estimators=120,
            max_depth=16,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_depth=8,
            random_state=random_state,
        ),
    }

    results_rows = []
    predictions = pd.DataFrame(index=X_test.index)
    predictions["actual"] = y_test.values
    if "load_regime" in X_test.columns:
        predictions["load_regime"] = X_test["load_regime"].values

    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        trained_models[name] = model
        predictions[name] = preds

        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        results_rows.append(
            {
                "model": name,
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "r2": round(r2, 4),
            }
        )

    metrics_df = pd.DataFrame(results_rows).sort_values("rmse").reset_index(drop=True)
    best_model_name = str(metrics_df.loc[0, "model"])

    regime_breakdown = None
    if "load_regime" in predictions.columns:
        regime_rows = []
        for regime_id, grp in predictions.groupby("load_regime"):
            row = {"load_regime": int(regime_id), "n_hours": int(len(grp))}
            for name in models:
                row[f"{name}_rmse"] = round(
                    float(np.sqrt(mean_squared_error(grp["actual"], grp[name]))), 4
                )
            regime_rows.append(row)
        regime_breakdown = pd.DataFrame(regime_rows).sort_values("load_regime").reset_index(drop=True)

    return {
        "metrics": metrics_df,
        "predictions": predictions,
        "regime_breakdown": regime_breakdown,
        "best_model_name": best_model_name,
        "models": trained_models,
        "feature_cols": feature_cols,
    }