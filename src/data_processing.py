"""Data loading, validation, cleaning, and feature engineering for Powerball data."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

DATA_URL = "https://data.ny.gov/api/v3/views/d6yy-54nr/export.csv?accessType=DOWNLOAD"
CURRENT_ERA_START = pd.Timestamp("2015-10-07")
WHITE_BALL_MAX = 69
POWERBALL_MAX = 26


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_data(
    uploaded_file: Any = None, file_path: str | Path | None = None
) -> pd.DataFrame:
    if uploaded_file is not None:
        raw = pd.read_csv(uploaded_file)
    else:
        path = Path(file_path) if file_path else project_root() / "data" / "lottery.csv"
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        raw = pd.read_csv(path)

    required = {"Draw Date", "Winning Numbers"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    raw.columns = [str(c).strip() for c in raw.columns]
    raw["Draw Date"] = pd.to_datetime(raw["Draw Date"], errors="coerce")
    multiplier = (
        raw["Multiplier"]
        if "Multiplier" in raw.columns
        else pd.Series(np.nan, index=raw.index)
    )
    raw["Multiplier"] = pd.to_numeric(multiplier, errors="coerce")
    if "double_play_winning_numbers" not in raw.columns:
        raw["double_play_winning_numbers"] = np.nan

    parsed = [parse_numbers(value) for value in raw["Winning Numbers"]]
    white_balls = [result[0] for result in parsed]
    raw["white_balls"] = white_balls
    raw["powerball"] = [result[1] for result in parsed]
    raw["parse_valid"] = [result[2] for result in parsed]
    raw["draw_sum"] = [_white_sum(balls) for balls in white_balls]
    raw["white_range"] = [_white_range(balls) for balls in white_balls]
    raw["white_odd_count"] = [_white_odd_count(balls) for balls in white_balls]
    raw["era"] = np.where(
        raw["Draw Date"] >= CURRENT_ERA_START,
        "Current rules (2015-10-07 onward)",
        "Earlier rules",
    )
    raw = raw.sort_values("Draw Date").reset_index(drop=True)
    return raw


def _white_sum(value: object) -> float:
    if isinstance(value, list) and len(value) == 5:
        return float(np.sum(cast(list[int], value)))
    return np.nan


def _white_range(value: object) -> int | float:
    if isinstance(value, list) and len(value) == 5:
        balls = cast(list[int], value)
        return int(max(balls) - min(balls))
    return np.nan


def _white_odd_count(value: object) -> int | float:
    if isinstance(value, list) and len(value) == 5:
        balls = cast(list[int], value)
        return int(sum(number % 2 for number in balls))
    return np.nan


def parse_numbers(value: object) -> tuple[list[int], int | None, bool]:
    """Return five white balls, one Powerball, and a validation flag."""
    if pd.isna(value):  # type: ignore
        return [], None, False
    nums = [int(x) for x in re.findall(r"\d+", str(value))]
    if len(nums) != 6:
        return [], None, False
    white, powerball = nums[:5], nums[5]
    valid = (
        len(set(white)) == 5
        and all(1 <= n <= 69 for n in white)
        and 1 <= powerball <= 39
    )
    return white, powerball, valid


def data_quality_summary(df: pd.DataFrame) -> dict[str, object]:
    missing = df.isna().sum().to_dict()
    invalid_dates = int(df["Draw Date"].isna().sum())
    invalid_draws = int((~df["parse_valid"]).sum())
    duplicate_dates = int(df["Draw Date"].duplicated().sum())
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing": missing,
        "invalid_dates": invalid_dates,
        "invalid_draws": invalid_draws,
        "duplicate_dates": duplicate_dates,
    }


def current_era_draws(df: pd.DataFrame) -> pd.DataFrame:
    """Use the current 5/69 + 1/26 format for comparable frequency analysis."""
    subset = df[
        (df["Draw Date"] >= CURRENT_ERA_START)
        & df["parse_valid"]
        & df["white_balls"].apply(_valid_white_balls)
        & df["powerball"].between(1, POWERBALL_MAX)
    ].copy()
    return subset.sort_values("Draw Date").reset_index(drop=True)


def _valid_white_balls(value: object) -> bool:
    if not isinstance(value, list):
        return False
    return all(1 <= number <= WHITE_BALL_MAX for number in cast(list[int], value))


def build_number_level_dataset(draws: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Build one row per candidate white ball per draw.
    Features use only prior draws; target indicates appearance in the current draw.
    """
    draws = draws.sort_values("Draw Date").reset_index(drop=True)
    if len(draws) <= window:
        raise ValueError(
            f"Need more than {window} current-era draws to build ML features."
        )

    history: list[set[int]] = []
    rows: list[dict[str, object]] = []
    for i in range(len(draws)):
        draw = draws.iloc[i]
        if i < window:
            history.append(set(cast(list[int], draw["white_balls"])))
            continue

        past = history[-window:]
        prior_all = history
        current_set = set(cast(list[int], draw["white_balls"]))
        for number in range(1, WHITE_BALL_MAX + 1):
            recent_count = sum(number in h for h in past)
            total_count = sum(number in h for h in prior_all)
            gap = next(
                (j for j, h in enumerate(reversed(prior_all), start=0) if number in h),
                len(prior_all),
            )
            rows.append(
                {
                    "Draw Date": draw["Draw Date"],
                    "number": number,
                    "recent_frequency": recent_count / window,
                    "historical_frequency": total_count / (5 * len(prior_all)),
                    "draws_since_last_seen": gap,
                    "target": int(number in current_set),
                }
            )
        history.append(current_set)
    return pd.DataFrame(rows)
