"""Exploratory summaries and statistical tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _gamma_upper_regularized(shape: float, value: float) -> float:
    """Compute the regularized upper incomplete gamma function."""
    if value <= 0:
        return 1.0
    factor = math.exp(-value + shape * math.log(value) - math.lgamma(shape))
    if value < shape + 1:
        term = total = 1.0 / shape
        denominator = shape
        for _ in range(200):
            denominator += 1
            term *= value / denominator
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return 1.0 - total * factor

    tiny = 1e-300
    b = value + 1 - shape
    c = 1.0 / tiny
    d = 1.0 / b
    fraction = d
    for index in range(1, 201):
        coefficient = -index * (index - shape)
        b += 2
        d = coefficient * d + b
        d = tiny if abs(d) < tiny else d
        c = b + coefficient / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        change = d * c
        fraction *= change
        if abs(change - 1.0) < 1e-14:
            break
    return fraction * factor


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction for the regularized beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c = 1.0
    d = 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    result = d
    for m in range(1, 201):
        m2 = 2 * m
        coefficient = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + coefficient * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + coefficient / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        result *= d * c
        coefficient = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + coefficient * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + coefficient / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        change = d * c
        result *= change
        if abs(change - 1.0) < 1e-14:
            break
    return result


def _beta_regularized(x: float, a: float, b: float) -> float:
    """Compute the regularized incomplete beta function."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    factor = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1) / (a + b + 2):
        return factor * _beta_fraction(a, b, x) / a
    return 1.0 - factor * _beta_fraction(b, a, 1 - x) / b


def white_ball_frequencies(draws: pd.DataFrame) -> pd.Series:
    counts = pd.Series(0, index=range(1, 70), dtype=int)
    for balls in draws["white_balls"]:
        for number in balls:
            counts.loc[number] += 1
    counts.name = "appearances"
    return counts


def powerball_frequencies(draws: pd.DataFrame) -> pd.Series:
    return (
        draws["powerball"]
        .value_counts()
        .reindex(range(1, 27), fill_value=0)
        .sort_index()
    )


def descriptive_summary(draws: pd.DataFrame) -> pd.DataFrame:
    numeric = (
        draws[["draw_sum", "white_range", "white_odd_count", "Multiplier"]].describe().T
    )
    return numeric.round(3)


def yearly_aggregation(draws: pd.DataFrame) -> pd.DataFrame:
    work = draws.copy()
    work["year"] = work["Draw Date"].dt.year
    return (
        work.groupby("year")
        .agg(
            draws=("Draw Date", "count"),
            average_white_sum=("draw_sum", "mean"),
            average_multiplier=("Multiplier", "mean"),
            average_odd_white_balls=("white_odd_count", "mean"),
        )
        .reset_index()
        .round(3)
    )


def outlier_summary(draws: pd.DataFrame) -> dict[str, object]:
    values = draws["draw_sum"].dropna()
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    flagged = draws.loc[
        (draws["draw_sum"] < low) | (draws["draw_sum"] > high),
        ["Draw Date", "Winning Numbers", "draw_sum"],
    ].copy()
    return {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "lower_fence": float(low),
        "upper_fence": float(high),
        "flagged": flagged,
    }


def chi_square_white(draws: pd.DataFrame) -> dict[str, object]:
    observed = white_ball_frequencies(draws).to_numpy(dtype=np.float64)
    expected = np.full(69, observed.sum() / 69, dtype=np.float64)
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    p_value = _gamma_upper_regularized(34.0, statistic / 2)
    return {
        "statistic": statistic,
        "p_value": p_value,
        "df": 68,
        "observed": observed,
        "expected": expected,
        "null": "Each of the 69 white-ball numbers has the same probability of appearing in a draw.",
        "reason": "A chi-square goodness-of-fit test compares observed number counts with equal expected counts under the current 5-of-69 format.",
    }


def chi_square_powerball(draws: pd.DataFrame) -> dict[str, object]:
    observed = powerball_frequencies(draws).to_numpy(dtype=np.float64)
    expected = np.full(26, observed.sum() / 26, dtype=np.float64)
    statistic = float(np.sum((observed - expected) ** 2 / expected))
    p_value = _gamma_upper_regularized(12.5, statistic / 2)
    return {
        "statistic": statistic,
        "p_value": p_value,
        "df": 25,
        "observed": observed,
        "expected": expected,
        "null": "Each of the 26 Powerball numbers has the same probability of appearing.",
        "reason": "A chi-square goodness-of-fit test compares observed Powerball counts with equal expected counts under the current 1-of-26 format.",
    }


def sum_multiplier_correlation(draws: pd.DataFrame) -> dict[str, float | int]:
    pair = draws[["draw_sum", "Multiplier"]].dropna()
    if (
        len(pair) < 3
        or pair["draw_sum"].nunique() < 2
        or pair["Multiplier"].nunique() < 2
    ):
        return {"r": np.nan, "p_value": np.nan, "n": len(pair)}
    sums = pair["draw_sum"].to_numpy(dtype=np.float64)
    multipliers = pair["Multiplier"].to_numpy(dtype=np.float64)
    r = float(np.corrcoef(sums, multipliers)[0, 1])
    degrees_of_freedom = len(pair) - 2
    x = degrees_of_freedom / (
        degrees_of_freedom + r * r * degrees_of_freedom / (1 - r * r)
    )
    p_value = _beta_regularized(x, degrees_of_freedom / 2, 0.5)
    return {"r": r, "p_value": p_value, "n": len(pair)}
