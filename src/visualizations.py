
"""Matplotlib figures shared by the Streamlit dashboard and PDF report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_number_histogram(
    values,
    min_number: int,
    max_number: int,
    title: str,
    xlabel: str,
    tick_interval: int = 1,
):
    """
    Create a histogram for discrete lottery numbers.

    Each possible number receives its own bin. Bin edges are placed
    halfway between integers so each observation is counted correctly.
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))

    # One bin per possible number, centered on each integer.
    bins = np.arange(min_number - 0.5, max_number + 3.5, 3)

    ax.hist(
        values,
        bins=bins, # type: ignore
        edgecolor="black",
        rwidth=0.9,
    )

    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel="Number of appearances",
        xlim=(min_number - 0.5, max_number + 0.5),
    )

    ax.set_xticks(
        range(min_number, max_number + 1, tick_interval)
    )

    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    return fig


def make_figures(
    draws: pd.DataFrame,
    white_freq: pd.Series,
    pb_freq: pd.Series,
    yearly: pd.DataFrame,
    output_dir: str | Path,
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    figures = {}

    # ---------------------------------------------------------
    # Prepare lottery number data
    # ---------------------------------------------------------

    # Flatten the five white balls from every eligible drawing.
    white_values = [
        number
        for balls in draws["white_balls"]
        for number in balls
    ]

    # Extract the Powerball observations.
    powerball_values = draws["powerball"].dropna().astype(int)

    # ---------------------------------------------------------
    # White-ball number histogram (1–69)
    # ---------------------------------------------------------

    figures["white_number_histogram"] = plot_number_histogram(
        values=white_values,
        min_number=1,
        max_number=69,
        title="Histogram of White-Ball Numbers (1–69)",
        xlabel="White-ball number",
        tick_interval=5,
    )

    figures["white_number_histogram"].savefig(
        output / "white_number_histogram.png",
        dpi=160,
    )

    # ---------------------------------------------------------
    # Powerball number histogram (1–26)
    # ---------------------------------------------------------

    figures["powerball_number_histogram"] = plot_number_histogram(
        values=powerball_values,
        min_number=1,
        max_number=26,
        title="Histogram of Powerball Numbers (1–26)",
        xlabel="Powerball number",
        tick_interval=1,
    )

    figures["powerball_number_histogram"].savefig(
        output / "powerball_number_histogram.png",
        dpi=160,
    )

    # ---------------------------------------------------------
    # White-ball frequency bar chart
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(11, 4.8))

    white_freq.plot(
        kind="bar",
        ax=ax,
    )

    ax.set(
        title="White-Ball Appearances (Current Rules Era)",
        xlabel="White-ball number",
        ylabel="Appearances",
    )

    ax.tick_params(
        axis="x",
        labelrotation=0,
        labelsize=7,
    )

    fig.tight_layout()

    figures["white_frequency"] = fig

    fig.savefig(
        output / "white_ball_frequency.png",
        dpi=160,
    )

    # ---------------------------------------------------------
    # Powerball frequency bar chart
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 4.5))

    pb_freq.plot(
        kind="bar",
        ax=ax,
    )

    ax.set(
        title="Powerball Appearances (Current Rules Era)",
        xlabel="Powerball number",
        ylabel="Appearances",
    )

    ax.tick_params(
        axis="x",
        labelrotation=0,
    )

    fig.tight_layout()

    figures["powerball_frequency"] = fig

    fig.savefig(
        output / "powerball_frequency.png",
        dpi=160,
    )

    # ---------------------------------------------------------
    # Distribution of white-ball sums
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.hist(
        draws["draw_sum"].dropna(),
        bins=25,
        edgecolor="black",
    )

    ax.set(
        title="Distribution of White-Ball Sums",
        xlabel="Sum of five white balls",
        ylabel="Number of drawings",
    )

    fig.tight_layout()

    figures["sum_distribution"] = fig

    fig.savefig(
        output / "sum_distribution.png",
        dpi=160,
    )

    # ---------------------------------------------------------
    # Average white-ball sum by year
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.plot(
        yearly["year"],
        yearly["average_white_sum"],
        marker="o",
    )

    ax.set(
        title="Average White-Ball Sum by Year",
        xlabel="Year",
        ylabel="Average sum",
    )

    fig.tight_layout()

    figures["yearly_trend"] = fig

    fig.savefig(
        output / "yearly_average_sum.png",
        dpi=160,
    )

    return figures


def close_figures(figures):
    """Close all Matplotlib figures after they are displayed or exported."""
    for fig in figures.values():
        plt.close(fig)
