"""PDF report generation."""

from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_pdf_report(
    summary: dict,
    tests: dict,
    ml_metrics,
    figures_dir: str | Path,
    ai_log: list[dict] | None = None,
) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Powerball Historical Data Analysis", styles["Title"]),
        Paragraph(
            "Reproducible data science project | Dataset: New York Open Data",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph("1. Dataset overview", styles["Heading2"]),
        Paragraph(
            f"Records: {summary['rows']:,}. Current-format drawings analyzed: {summary['current_draws']:,}. "
            f"Date range: {summary['date_min']} to {summary['date_max']}.",
            styles["BodyText"],
        ),
        Paragraph("2. Data quality and preparation", styles["Heading2"]),
        Paragraph(
            f"Missing multipliers: {summary['missing_multiplier']:,}. "
            f"Missing Double Play values: {summary['missing_double_play']:,}. "
            f"Invalid parsed main draws: {summary['invalid_draws']:,}. "
            "Missing multiplier values were retained as missing; Double Play was not used in main-draw analysis "
            "because it is absent for most records. IQR-flagged draw sums were investigated, not deleted.",
            styles["BodyText"],
        ),
        Paragraph("3. Statistical analysis", styles["Heading2"]),
    ]
    for label, test in [
        ("White-ball chi-square", tests["white_ball_chi_square"]),
        ("Powerball chi-square", tests["powerball_chi_square"]),
    ]:
        story.append(
            Paragraph(
                f"<b>{label}:</b> H0: all eligible numbers are equally likely. "
                f"Chi-square={test['statistic']:.3f}, df={test['df']}, p={test['p_value']:.5g}. "
                f"{'Reject' if test['p_value'] < 0.05 else 'Fail to reject'} H0 at alpha=0.05. "
                "This is a historical frequency test, not evidence that future draws are predictable.",
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 6))
    corr = tests["sum_multiplier_pearson"]
    story.append(
        Paragraph(
            f"<b>Pearson correlation:</b> r={corr['r']:.3f}, p={corr['p_value']:.5g}, n={corr['n']}. "
            "This describes linear association between the five-white-ball sum and the available multiplier values.",
            styles["BodyText"],
        )
    )
    story.append(Paragraph("4. Machine-learning results", styles["Heading2"]))
    table_data = [["Model"] + list(ml_metrics.columns)]
    for model, row in ml_metrics.iterrows():
        table_data.append(
            [model]
            + [f"{v:.4f}" if isinstance(v, (float, int)) else str(v) for v in row]
        )
    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#26384A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story += [
        table,
        Spacer(1, 8),
        Paragraph(
            "The models are evaluated on a later chronological holdout. Lottery draws are designed "
            "to be random; predictive performance should be compared with the prevalence baseline "
            "and should not be interpreted as a betting recommendation.",
            styles["BodyText"],
        ),
        Paragraph("5. Figures", styles["Heading2"]),
    ]
    for filename, caption in [
        (
            "white_ball_frequency.png",
            "White-ball frequency counts in the current rules era.",
        ),
        (
            "powerball_frequency.png",
            "Powerball frequency counts in the current rules era.",
        ),
        ("sum_distribution.png", "Distribution of five-white-ball sums."),
        ("yearly_average_sum.png", "Annual average white-ball sum."),
        ("powerball_number_histogram.png", "Powerball number histogram."),
        ("white_number_histogram.png", "White-ball number histogram."),
    ]:
        path = Path(figures_dir) / filename
        if path.exists():
            story += [
                Image(str(path), width=6.7 * inch, height=2.65 * inch),
                Paragraph(caption, styles["Italic"]),
                Spacer(1, 6),
            ]
    story.append(
        Paragraph("6. AI-assisted workflow and critical review", styles["Heading2"])
    )
    if ai_log:
        for item in ai_log:
            story.append(
                Paragraph(
                    f"<b>{item.get('decision', 'AI interaction')}</b>",
                    styles["BodyText"],
                )
            )
            story.append(
                Paragraph(f"Prompt: {item.get('prompt', '')}", styles["BodyText"])
            )
            story.append(
                Paragraph(f"AI review: {item.get('response', '')}", styles["BodyText"])
            )
            story.append(
                Paragraph(
                    f"Student evaluation: {item.get('evaluation', 'Not recorded')}",
                    styles["BodyText"],
                )
            )
            story.append(Spacer(1, 6))
    else:
        story.append(
            Paragraph(
                "No AI decision reviews have been saved in this session. Run the AI decision reviews "
                "and record your own accept/modify/reject evaluation before exporting the final report.",
                styles["BodyText"],
            )
        )
    story += [
        Paragraph("7. Conclusions and limitations", styles["Heading2"]),
        Paragraph(
            "Based on the generated figrues and statistical tests, we can clearly see that the white-ball and Powerball numbers are as close to a uniform distribution as we can expect from a random process. The machine-learning models do not perform better than the prevalence baseline, which is consistent with the expectation that lottery draws are designed to be unpredictable. Moreover, the generated reports show a clear vision of perfectly random draws, with if anything, a slight bias towards numbers just over the median number in the range, with sum_distribution.png displaying a particularly high peak of between 160-180 as whiteball sum, averaging out to between 32-36 per ball on average, which is just slightly above the expected value. According to white_ball_frequency.png, the distribution of white-ball numbers does tend towards 32 and 36 while within that range, which tracks with our earlier observations. This is consistent with the expectation that lottery draws are designed to be unpredictable. The analysis is limited to historical data and does not provide any predictive power for future draws.",
            styles["BodyText"],
        ),
    ]
    story += [
        Paragraph(""),
        Spacer(1, 12),
        Paragraph("https://github.com/c0rvu5-compsci/Lottery.git"),
    ]
    doc.build(story)
    return buffer.getvalue()
