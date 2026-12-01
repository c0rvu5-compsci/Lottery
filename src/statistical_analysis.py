"""Small reporting wrapper for formal statistical analyses."""

from typing import Any, cast

from pandas import DataFrame

from .exploratory_analysis import (
    chi_square_powerball,
    chi_square_white,
    sum_multiplier_correlation,
)


def run_statistical_tests(current_draws: DataFrame) -> dict[str, dict[Any, Any]]:
    white_result = cast(dict[Any, Any], chi_square_white(current_draws))
    powerball_result = cast(dict[Any, Any], chi_square_powerball(current_draws))
    correlation_result = cast(dict[Any, Any], sum_multiplier_correlation(current_draws))

    return {
        "white_ball_chi_square": white_result,
        "powerball_chi_square": powerball_result,
        "sum_multiplier_pearson": correlation_result,
    }
