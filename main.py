from pathlib import Path
from src.clustering import attach_regimes_to_hourly, run_regime_clustering
from src.data_prep import build_daily_load_profiles, build_hourly_dataset, load_raw_power_data
from src.modeling import train_and_evaluate_models
from src.plots import generate_all_plots


def main() -> None:
    data_path = Path("data/household_power_consumption.txt")
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw dataset and building hourly/daily features...")
    raw_df = load_raw_power_data(data_path)
    hourly_df = build_hourly_dataset(raw_df)
    daily_profiles = build_daily_load_profiles(raw_df)

    print("2. Running daily load regime clustering...")
    cluster_res = run_regime_clustering(daily_profiles, n_clusters=4, random_state=42)
    print(cluster_res["metrics"].to_string(index=False))

    hourly_with_regimes = attach_regimes_to_hourly(hourly_df, cluster_res["regime_map"])

    print("3. Training and evaluating hourly load forecasting models...")
    model_res = train_and_evaluate_models(hourly_with_regimes, test_size=0.2, random_state=42)
    print(model_res["metrics"].to_string(index=False))

    if model_res["regime_breakdown"] is not None:
        print("\nRMSE by Load Regime:")
        print(model_res["regime_breakdown"].to_string(index=False))

    cluster_res["metrics"].to_csv(outputs_dir / "clustering_metrics.csv", index=False)
    model_res["metrics"].to_csv(outputs_dir / "forecasting_metrics.csv", index=False)
    if model_res["regime_breakdown"] is not None:
        model_res["regime_breakdown"].to_csv(outputs_dir / "regime_rmse_breakdown.csv", index=False)

    print("4. Generating plots in outputs/...")
    saved_plots = generate_all_plots(
        clustered_profiles=cluster_res["profiles"],
        metrics_df=model_res["metrics"],
        predictions_df=model_res["predictions"],
        regime_breakdown_df=model_res["regime_breakdown"],
        output_dir=outputs_dir,
    )
    for p in saved_plots:
        print(f" - Saved {p}")

    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()