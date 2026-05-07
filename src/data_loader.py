"""
Data Loading & Preprocessing Module.
Handles reading the Excel dataset, parsing dates, handling missing values,
and preparing clean per-state time series.
"""
import logging
import pandas as pd
import numpy as np
import holidays
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

logger = logging.getLogger(__name__)


def load_raw_data(path: str = None) -> pd.DataFrame:
    """Load the raw Excel dataset."""
    path = path or config.DATA_PATH
    logger.info("Loading raw data from %s", path)
    df = pd.read_excel(path)
    logger.info("Raw data shape: %s", df.shape)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the Date column to datetime, handling mixed formats."""
    df = df.copy()
    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], format="mixed", dayfirst=True)
    df = df.sort_values([config.STATE_COL, config.DATE_COL]).reset_index(drop=True)
    logger.info(
        "Date range: %s to %s",
        df[config.DATE_COL].min().date(),
        df[config.DATE_COL].max().date(),
    )
    return df


def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each state, ensure a complete weekly date range exists.
    Missing weeks are filled via linear interpolation.
    """
    full_frames = []
    date_range = pd.date_range(
        start=df[config.DATE_COL].min(),
        end=df[config.DATE_COL].max(),
        freq=config.FREQUENCY,
    )
    for state, group in df.groupby(config.STATE_COL):
        group = group.set_index(config.DATE_COL).reindex(date_range)
        group[config.STATE_COL] = state
        group[config.TARGET_COL] = group[config.TARGET_COL].interpolate(method="linear")
        # Forward-fill then backward-fill any remaining edge NaNs
        group[config.TARGET_COL] = group[config.TARGET_COL].ffill().bfill()
        group = group.rename_axis(config.DATE_COL).reset_index()
        full_frames.append(group)
    result = pd.concat(full_frames, ignore_index=True)
    logger.info("After filling missing dates: %s rows", len(result))
    return result


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features: day_of_week, month, week_of_year, quarter, holiday flag."""
    df = df.copy()
    dt = df[config.DATE_COL]
    df["day_of_week"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["quarter"] = dt.dt.quarter
    df["year"] = dt.dt.year

    # US holiday flag (covers all 50 states)
    us_holidays = holidays.US(years=list(range(dt.dt.year.min(), dt.dt.year.max() + 2)))
    # A week is flagged as holiday if any day in that week is a holiday
    df["is_holiday"] = df[config.DATE_COL].apply(
        lambda d: int(any(
            (d + pd.Timedelta(days=i)) in us_holidays for i in range(7)
        ))
    )
    logger.info("Added time features: day_of_week, month, week_of_year, quarter, year, is_holiday")
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add lag features and rolling statistics per state.
    Lag features: t-1, t-2, t-3, t-4, t-7, t-13, t-26
    Rolling stats: mean & std for windows of 4, 8, 13, 26 weeks
    """
    df = df.copy()
    for state, group in df.groupby(config.STATE_COL):
        idx = group.index
        for lag in config.LAG_FEATURES:
            df.loc[idx, f"lag_{lag}"] = group[config.TARGET_COL].shift(lag)
        for w in config.ROLLING_WINDOWS:
            df.loc[idx, f"rolling_mean_{w}"] = (
                group[config.TARGET_COL].shift(1).rolling(window=w, min_periods=1).mean()
            )
            df.loc[idx, f"rolling_std_{w}"] = (
                group[config.TARGET_COL].shift(1).rolling(window=w, min_periods=1).std()
            )
    logger.info(
        "Added %d lag features and %d rolling features",
        len(config.LAG_FEATURES),
        len(config.ROLLING_WINDOWS) * 2,
    )
    return df


def prepare_data(path: str = None) -> pd.DataFrame:
    """Full preprocessing pipeline: load → parse → fill → features."""
    df = load_raw_data(path)
    df = parse_dates(df)
    df = fill_missing_dates(df)
    df = add_time_features(df)
    df = add_lag_and_rolling_features(df)
    logger.info("Final preprocessed data shape: %s", df.shape)
    return df


def get_state_series(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Extract a single state's time series from the full dataframe."""
    return df[df[config.STATE_COL] == state].copy().reset_index(drop=True)


def train_val_split(df: pd.DataFrame, val_weeks: int = None):
    """
    Time-series-aware train/validation split.
    The last `val_weeks` weeks are used for validation — no data leakage.
    """
    val_weeks = val_weeks or config.VALIDATION_WEEKS
    cutoff = df[config.DATE_COL].max() - pd.Timedelta(weeks=val_weeks)
    train = df[df[config.DATE_COL] <= cutoff].copy()
    val = df[df[config.DATE_COL] > cutoff].copy()
    logger.info(
        "Train/Val split -> Train: %d rows (up to %s), Val: %d rows (after %s)",
        len(train), cutoff.date(), len(val), cutoff.date(),
    )
    return train, val
