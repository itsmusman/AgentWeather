
import numpy as np
import pandas as pd


# ============================================================
# 1. TIME FEATURES
# ============================================================

def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create calendar and cyclical time features.

    Expects a DataFrame with a UTC DatetimeIndex.
    """

    df = df.copy()

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame index must be a DatetimeIndex.")

    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["day_of_month"] = df.index.day
    df["month"] = df.index.month
    df["day_of_year"] = df.index.dayofyear

    df["is_weekend"] = (
        df.index.dayofweek >= 5
    ).astype(int)

    # Cyclical encoding for hour.
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Cyclical encoding for month.
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    return df


# ============================================================
# 2. WIND FEATURES
# ============================================================

def create_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert wind direction into circular sine and cosine features.

    This avoids treating 359 degrees and 1 degree
    as opposite directions.
    """

    df = df.copy()

    direction = df["wind_direction_10m"]

    radians = np.deg2rad(direction)

    df["wind_direction_sin"] = np.sin(radians)

    df["wind_direction_cos"] = np.cos(radians)

    return df


# ============================================================
# 3. LAG FEATURES
# ============================================================

def create_lag_features(
    df: pd.DataFrame,
    columns: list[str],
    lags: tuple[int, ...] = (1, 3, 6, 12, 24)
) -> pd.DataFrame:
    """
    Create historical lag features.

    Lag 1  = previous hour.
    Lag 3  = three hours earlier.
    Lag 6  = six hours earlier.
    Lag 12 = twelve hours earlier.
    Lag 24 = same hour on the previous day.

    Uses only previous observations.
    """

    df = df.copy()

    for column in columns:

        for lag in lags:

            df[f"{column}_lag_{lag}"] = (
                df[column].shift(lag)
            )

    return df


# ============================================================
# 4. ROLLING FEATURES
# ============================================================

def create_rolling_features(
    df: pd.DataFrame,
    columns: list[str],
    windows: tuple[int, ...] = (3, 6, 12, 24)
) -> pd.DataFrame:
    """
    Create rolling mean and standard deviation features.

    Shift(1) ensures the current observation is excluded.

    Rolling window 3  = previous 3 observations.
    Rolling window 6  = previous 6 observations.
    Rolling window 12 = previous 12 observations.
    Rolling window 24 = previous 24 observations.
    """

    df = df.copy()

    for column in columns:

        # Use previous observations only.
        shifted = df[column].shift(1)

        for window in windows:

            df[f"{column}_rolling_mean_{window}"] = (
                shifted.rolling(window=window).mean()
            )

            df[f"{column}_rolling_std_{window}"] = (
                shifted.rolling(window=window).std()
            )

    return df


# ============================================================
# 5. COMPLETE FEATURE ENGINEERING PIPELINE
# ============================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all time, wind, lag and rolling features.

    Requirements:
    - UTC DatetimeIndex.
    - Unique timestamps.
    - Continuous hourly observations.
    - Complete original weather and AQI columns.

    Returns the engineered DataFrame.

    Initial lag/rolling warm-up missing values are retained here.
    They are handled separately during data preparation.
    """

    df = df.copy()

    # --------------------------------------------------------
    # A. Validate datetime index
    # --------------------------------------------------------

    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError(
            "DataFrame index must be a DatetimeIndex."
        )

    if df.index.tz is None:
        raise ValueError(
            "DatetimeIndex must be timezone-aware UTC."
        )

    if str(df.index.tz) != "UTC":
        raise ValueError(
            "DatetimeIndex must use UTC timezone."
        )

    # --------------------------------------------------------
    # B. Sort timestamps
    # --------------------------------------------------------

    df = df.sort_index()

    if df.index.has_duplicates:
        raise ValueError(
            "Duplicate timestamps detected."
        )

    # --------------------------------------------------------
    # C. Validate continuous hourly observations
    # --------------------------------------------------------

    time_differences = (
        df.index.to_series().diff().dropna()
    )

    if not (
        time_differences == pd.Timedelta(hours=1)
    ).all():

        raise ValueError(
            "Timestamps are not continuous hourly observations."
        )

    # --------------------------------------------------------
    # D. Define original numeric columns
    # --------------------------------------------------------

    numeric_columns = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "precipitation_probability",
        "wind_speed_10m",
        "uv_index",
        "main.aqi",
    ]

    required_columns = (
        numeric_columns + ["wind_direction_10m"]
    )

    # --------------------------------------------------------
    # E. Validate required columns
    # --------------------------------------------------------

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # F. Validate original observations
    # --------------------------------------------------------

    missing_values = (
        df[required_columns].isna().sum()
    )

    if missing_values.any():

        raise ValueError(
            "Missing values detected in original observations:\n"
            f"{missing_values[missing_values > 0]}"
        )

    # --------------------------------------------------------
    # G. Generate time features
    # --------------------------------------------------------

    df = create_time_features(df)

    # --------------------------------------------------------
    # H. Generate wind features
    # --------------------------------------------------------

    df = create_wind_features(df)

    # --------------------------------------------------------
    # I. Generate historical lag features
    # --------------------------------------------------------

    df = create_lag_features(
        df,
        columns=numeric_columns
    )

    # --------------------------------------------------------
    # J. Generate rolling statistics
    # --------------------------------------------------------

    df = create_rolling_features(
        df,
        columns=numeric_columns
    )

    return df
