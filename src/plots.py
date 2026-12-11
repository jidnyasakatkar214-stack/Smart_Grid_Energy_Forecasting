from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_all_plots(
    clustered_profiles: pd.DataFrame,
    metrics_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    regime_breakdown_df: pd.DataFrame | None,
    output_dir: str | Path = "outputs",
) -> list[Path]:
    """Generate and save clustering and forecasting diagnostic plots to outputs/."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Daily 24-hour load regime profiles (K-Means)
    hour_cols = [f"h_{h:02d}" for h in range(24) if f"h_{h:02d}" in clustered_profiles.columns]
    if hour_cols and "regime_kmeans" in clustered_profiles.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        for regime_id, grp in clustered_profiles.groupby("regime_kmeans"):
            mean_curve = grp[hour_cols].mean(axis=0).values
            ax.plot(range(24), mean_curve, marker="o", markersize=3, linewidth=2, label=f"Regime {regime_id} (n={len(grp)})")
        ax.set_title("Mean 24-Hour Load Profile by Regime")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Global Active Power (kW)")
        ax.set_xticks(range(0, 24, 2))
        ax.legend()
        fig.tight_layout()
        p1 = out_path / "daily_load_regimes.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        saved_paths.append(p1)

    # 2. 2D embedding colored by K-Means regime
    if {"dim_1", "dim_2", "regime_kmeans"}.issubset(clustered_profiles.columns):
        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(
            clustered_profiles["dim_1"],
            clustered_profiles["dim_2"],
            c=clustered_profiles["regime_kmeans"],
            cmap="tab10",
            alpha=0.7,
            s=18,
        )
        ax.set_title("2D Projection of Daily Load Regimes")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        cbar = fig.colorbar(scatter, ax=ax)
        cbar.set_label("Load Regime")
        fig.tight_layout()
        p2 = out_path / "regime_embedding_2d.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        saved_paths.append(p2)

    # 3. Sample forecast vs actual (first 168 hours = 1 week of test set)
    model_cols = [c for c in predictions_df.columns if c not in {"actual", "load_regime"}]
    if "actual" in predictions_df.columns and model_cols:
        sample = predictions_df.iloc[:168]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(sample.index, sample["actual"], label="Actual", linewidth=2, color="black")
        for m_col in model_cols:
            ax.plot(sample.index, sample[m_col], label=m_col, linewidth=1.3, alpha=0.85)
        ax.set_title("Hourly Load Forecast vs. Actual (First 7 Test Days)")
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Global Active Power (kW)")
        ax.legend()
        fig.tight_layout()
        p3 = out_path / "forecast_vs_actual_sample.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(p3)

    # 4. RMSE by load regime
    if regime_breakdown_df is not None and not regime_breakdown_df.empty:
        rmse_cols = [c for c in regime_breakdown_df.columns if c.endswith("_rmse")]
        if rmse_cols:
            fig, ax = plt.subplots(figsize=(8.5, 4.5))
            x = np.arange(len(regime_breakdown_df))
            width = 0.8 / max(len(rmse_cols), 1)
            for idx, col in enumerate(rmse_cols):
                offset = (idx - (len(rmse_cols) - 1) / 2) * width
                ax.bar(
                    x + offset,
                    regime_breakdown_df[col],
                    width=width,
                    label=col.replace("_rmse", ""),
                )
            ax.set_title("Forecast RMSE by Discovered Load Regime")
            ax.set_xlabel("Load Regime")
            ax.set_ylabel("RMSE (kW)")
            ax.set_xticks(x)
            ax.set_xticklabels([f"Regime {int(r)}" for r in regime_breakdown_df["load_regime"]])
            ax.legend()
            fig.tight_layout()
            p4 = out_path / "rmse_by_regime.png"
            fig.savefig(p4, dpi=150)
            plt.close(fig)
            saved_paths.append(p4)

    return saved_paths