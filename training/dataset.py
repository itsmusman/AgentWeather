
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

INPUT_PATH = (
    DATA_DIR / "historical_weather_aqi_features.parquet"
)

SUPERVISED_OUTPUT_PATH = (
    DATA_DIR / "historical_supervised.parquet"
)

INFERENCE_OUTPUT_PATH = (
    DATA_DIR / "inference_latest_24h.parquet"
)

FORECAST_HORIZON = 24


# ============================================================
# 2. FORECAST TARGETS
# ============================================================

TARGET_COLUMNS = [
    "temperature_2m",
    "precipitation",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
    "main.aqi",
]


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_historical_data(
    file_path: Path = INPUT_PATH,
) -> pd.DataFrame:
    """
    Load historical feature data and validate its timestamps.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {file_path}"
        )

    df = pd.read_parquet(file_path)

    # Ensure timestamps use UTC.
    df.index = pd.to_datetime(
        df.index,
        utc=True,
    )

    df = df.sort_index()

    if df.index.has_duplicates:
        raise ValueError(
            "Duplicate timestamps detected."
        )

    if not df.index.is_monotonic_increasing:
        raise ValueError(
            "Timestamps must be chronological."
        )

    # Validate continuous hourly observations.
    time_differences = (
        df.index.to_series().diff().dropna()
    )

    if not (
        time_differences == pd.Timedelta(hours=1)
    ).all():

        raise ValueError(
            "Historical data must contain continuous hourly timestamps."
        )

    required_columns = TARGET_COLUMNS + [
        "aqi_was_missing"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Verify that original target observations exist.
    for column in TARGET_COLUMNS:

        if df[column].isna().any():
            raise ValueError(
                f"Missing values found in source target: {column}"
            )

    return df


# ============================================================
# 4. CREATE FUTURE TARGETS
# ============================================================

def create_future_targets(
    df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
) -> pd.DataFrame:
    """
    Create targets exactly 24 hours into the future.

    Features at timestamp t predict observations at t + 24 hours.

    The newest 24 observations have no future targets.
    """

    if horizon <= 0:
        raise ValueError(
            "Forecast horizon must be greater than zero."
        )

    result = df.copy()

    # Record the timestamp being predicted.
    result["target_time"] = (
        result.index
        + pd.Timedelta(hours=horizon)
    )

    # Create future target columns.
    for column in TARGET_COLUMNS:

        target_name = f"target_{column}"

        result[target_name] = (
            result[column].shift(-horizon)
        )

    # Do not use imputed future AQI as a genuine training label.
    future_aqi_was_missing = (
        result["aqi_was_missing"].shift(-horizon)
    )

    result["target_main.aqi"] = (
        result["target_main.aqi"].where(
            future_aqi_was_missing.eq(0)
        )
    )

    return result


# ============================================================
# 5. SPLIT TRAINING AND INFERENCE DATA
# ============================================================

def prepare_datasets(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate historical supervised data from the newest
    24 observations reserved for inference.
    """

    supervised_df = create_future_targets(df)

    # The newest 24 observations have no future targets.
    inference_df = supervised_df.tail(
        FORECAST_HORIZON
    ).copy()

    # All earlier observations have future timestamps
    # available within the historical dataset.
    training_df = supervised_df.iloc[
        :-FORECAST_HORIZON
    ].copy()

    # Verify that training targets are available.
    target_names = [
        f"target_{column}"
        for column in TARGET_COLUMNS
    ]

    for target in target_names:

        if training_df[target].notna().sum() == 0:
            raise ValueError(
                f"No valid training labels found for {target}."
            )

    # The newest observations must not have future targets.
    for target in target_names:

        if inference_df[target].notna().any():
            raise ValueError(
                f"Inference dataset unexpectedly contains "
                f"future labels for {target}."
            )

    return training_df, inference_df


# ============================================================
# 6. SAVE DATASETS
# ============================================================

def save_datasets(
    training_df: pd.DataFrame,
    inference_df: pd.DataFrame,
) -> None:
    """
    Save supervised and inference datasets as Parquet files.
    """

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    training_df.to_parquet(
        SUPERVISED_OUTPUT_PATH
    )

    inference_df.to_parquet(
        INFERENCE_OUTPUT_PATH
    )

    print("\nDatasets saved successfully.")

    print("Training:", SUPERVISED_OUTPUT_PATH)

    print("Inference:", INFERENCE_OUTPUT_PATH)


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("AGENTWEATHER - SUPERVISED DATASET PREPARATION")
    print("=" * 65)

    # Load historical feature data.
    df = load_historical_data()

    print("\nSOURCE DATA")
    print("Shape:", df.shape)
    print("Start:", df.index.min())
    print("End:", df.index.max())

    # Build supervised and inference datasets.
    training_df, inference_df = prepare_datasets(df)

    # Display training information.
    print("\nTRAINING DATASET")
    print("Shape:", training_df.shape)
    print("Start:", training_df.index.min())
    print("End:", training_df.index.max())

    # Display inference information.
    print("\nINFERENCE DATASET")
    print("Shape:", inference_df.shape)
    print("Start:", inference_df.index.min())
    print("End:", inference_df.index.max())

    # Report target availability.
    print("\nTARGET AVAILABILITY")

    for column in TARGET_COLUMNS:

        target_name = f"target_{column}"

        valid_count = (
            training_df[target_name].notna().sum()
        )

        missing_count = (
            training_df[target_name].isna().sum()
        )

        print(
            f"{target_name}: "
            f"{valid_count} valid, "
            f"{missing_count} missing"
        )

    # Save datasets.
    save_datasets(
        training_df,
        inference_df,
    )

    print("\nAll dataset preparation checks passed.")


if __name__ == "__main__":
    main()
