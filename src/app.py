from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st  # type: ignore
from dotenv import load_dotenv  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ai_assistant import DECISION_PROMPTS, ask_data_question, review_decision
from src.data_processing import (
    DATA_URL,
    build_number_level_dataset,
    current_era_draws,
    data_quality_summary,
    load_data,
)
from src.exploratory_analysis import (
    descriptive_summary,
    outlier_summary,
    powerball_frequencies,
    white_ball_frequencies,
    yearly_aggregation,
)
from src.machine_learning import train_models
from src.reporting import build_pdf_report
from src.statistical_analysis import run_statistical_tests
from src.visualizations import make_figures

load_dotenv(ROOT / ".env")
st.set_page_config(
    page_title="Powerball Data Science Dashboard",
    page_icon="🎱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Powerball Historical Data Analysis")
st.caption(
    "Exploratory analysis using: Statistical testing | Machine learning | LangChain + OpenAI integration"
)

with st.sidebar:
    st.header("Project controls")
    uploaded = st.file_uploader("Upload a replacement CSV (optional)", type=["csv"])
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Used only when you submit an AI request.",
    )
    model_name = st.selectbox(
        "OpenAI model", ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4o"], index=0
    )
    st.caption(
        "The analysis runs locally. AI calls are made only when you use the AI sections."
    )
    st.markdown(f"[Official dataset source]({DATA_URL})")

try:
    df = load_data(uploaded_file=uploaded)
except (OSError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

quality = data_quality_summary(df)
current = current_era_draws(df)
if current.empty:
    st.error(
        "No valid current-format draws were found. Check the date and winning-number columns."
    )
    st.stop()

white_freq = white_ball_frequencies(current)
pb_freq = powerball_frequencies(current)
yearly = yearly_aggregation(df[df["parse_valid"] & df["Draw Date"].notna()])
desc = descriptive_summary(df[df["parse_valid"]])

outliers = outlier_summary(current)
tests = run_statistical_tests(current)

try:
    features = build_number_level_dataset(current, window=20)
    ml = train_models(features)
except (ImportError, OSError, TypeError, ValueError, RuntimeError) as exc:
    features, ml = None, None
    ml_error = str(exc)

figures_dir = ROOT / "figures"
figures = make_figures(current, white_freq, pb_freq, yearly, figures_dir)

overview, cleaning, explore, statistics, machine, ai, conclusions = st.tabs(
    [
        "Overview",
        "Data quality",
        "Exploratory analysis",
        "Statistical analysis",
        "Machine learning",
        "AI assistant",
        "Conclusions & report",
    ]
)

with overview:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{len(df):,}")
    c2.metric("Current-era draws", f"{len(current):,}")
    c3.metric(
        "First draw",
        df["Draw Date"].min().strftime("%b %Y")
        if df["Draw Date"].notna().any()
        else "N/A",
    )
    c4.metric(
        "Latest draw",
        df["Draw Date"].max().strftime("%b %Y")
        if df["Draw Date"].notna().any()
        else "N/A",
    )
    st.write("**Dataset:** Lottery Powerball Winning Numbers: Beginning 2010")
    st.write("**Publisher:** New York State Gaming Commission / NY Open Data")
    st.write(f"**Source:** {DATA_URL}")
    st.write(
        "**Objective:** Examine historical Powerball outcomes, evaluate statistical frequency patterns, "
        "compare leakage-aware predictive baselines, and document AI-assisted analytical decisions."
    )
    st.info(
        "Comparability rule: frequency tests and number-level ML use drawings from 2015-10-07 onward, "
        "when the current 5-of-69 white-ball and 1-of-26 Powerball format began. Earlier records remain "
        "available for broad descriptive and data-quality summaries."
    )
    st.dataframe(
        df[
            [
                "Draw Date",
                "Winning Numbers",
                "Multiplier",
                "double_play_winning_numbers",
                "era",
            ]
        ].head(12),
        use_container_width=True,
    )

with cleaning:
    st.subheader("Missing values and validation")
    missing_table = pd.DataFrame(
        {
            "Missing count": df.isna().sum(),
            "Missing percent": (df.isna().mean() * 100).round(2),
        }
    )
    st.dataframe(missing_table, use_container_width=True)
    st.write(
        {
            "Invalid dates": quality["invalid_dates"],
            "Invalid main draws": quality["invalid_draws"],
            "Duplicate draw dates": quality["duplicate_dates"],
        }
    )
    st.markdown("""
    **Handling decisions**
    - Missing `Multiplier` values are retained as missing. They are not needed for the main winning-number frequency tests or number-level ML.
    - Missing `double_play_winning_numbers` values are retained because Double Play is an optional/sparsely populated field and is not used in the primary analysis.
    - Invalid dates or malformed winning-number strings are excluded only from analyses that require valid dates or parsed numbers; the raw records remain in the loaded dataset.
    - Outliers in the sum of five white balls are flagged using the 1.5×IQR rule. They are investigated, not automatically removed, because unusual valid lottery outcomes are possible.
    """)
    st.subheader("Outlier review: white-ball sum")
    st.write(
        f"IQR lower fence: **{outliers['lower_fence']:.1f}** | Upper fence: **{outliers['upper_fence']:.1f}**"
    )
    st.write(f"Flagged records: **{len(outliers['flagged'])}**")  # type: ignore
    st.dataframe(outliers["flagged"], use_container_width=True)
    st.caption(
        "A statistical outlier is not automatically a data error. Confirm the source record before changing it."
    )

with explore:
    st.subheader("Exploratory analysis")
    st.pyplot(figures["white_frequency"], use_container_width=True)  # type: ignore
    st.caption(
        "Figure 1. White-ball counts in the current rules era. Counts describe the sample; small differences are expected under random sampling and do not imply future advantage."
    )
    st.pyplot(figures["powerball_frequency"], use_container_width=True)  # type: ignore
    st.caption(
        "Figure 2. Powerball counts in the current rules era. The red ball is analyzed separately because it has a different number range and selection mechanism."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.pyplot(figures["sum_distribution"], use_container_width=True)  # type: ignore
        st.caption(
            "Figure 3. Distribution of the sum of the five white balls. This helps identify the center, spread, and unusual valid combinations."
        )
    with col2:
        st.pyplot(figures["yearly_trend"], use_container_width=True)  # type: ignore
        st.caption(
            "Figure 4. Annual average white-ball sum. Changes should be interpreted cautiously because historical rules and sample sizes vary."
        )
    st.subheader("Descriptive statistics")
    st.dataframe(desc, use_container_width=True)
    st.subheader("Group-by aggregation: year")
    st.dataframe(yearly, use_container_width=True)
    st.subheader("Most and least frequent current-era numbers")
    f1, f2 = st.columns(2)
    with f1:
        st.write("**Top 10 white balls**")
        st.dataframe(
            white_freq.sort_values(ascending=False)
            .head(10)
            .rename_axis("Number")
            .reset_index()
        )
    with f2:
        st.write("**Top 10 Powerballs**")
        st.dataframe(
            pb_freq.sort_values(ascending=False)
            .head(10)
            .rename_axis("Number")
            .reset_index()
        )

with statistics:
    st.subheader("Formal statistical analysis")
    alpha = 0.05
    for label, result, balls_desc in [
        (
            "White-ball chi-square goodness-of-fit",
            tests["white_ball_chi_square"],
            "69 white-ball numbers",
        ),
        (
            "Powerball chi-square goodness-of-fit",
            tests["powerball_chi_square"],
            "26 Powerball numbers",
        ),
    ]:
        st.markdown(f"### {label}")
        st.write(f"**Null hypothesis (H₀):** {result['null']}")
        st.write(f"**Why this test:** {result['reason']}")
        st.write(
            f"**Test statistic:** χ² = {result['statistic']:.3f} | **df:** {result['df']} | **p-value:** {result['p_value']:.6g}"
        )
        if result["p_value"] < alpha:
            st.warning(
                "At α = 0.05, reject H₀. The observed frequencies differ from the equal-frequency expectation in this sample. This does not establish a mechanism or predict future draws."
            )
        else:
            st.success(
                "At α = 0.05, fail to reject H₀. The sample does not provide sufficient evidence of a frequency difference from the equal-frequency expectation."
            )
    corr = tests["sum_multiplier_pearson"]
    st.markdown("### Pearson correlation: white-ball sum and multiplier")
    st.write(
        "**H₀:** There is no linear correlation between the five-white-ball sum and the multiplier among records with both values."
    )
    st.write(
        "**Why this test:** Pearson correlation measures linear association between two quantitative variables."
    )
    st.write(
        f"**r:** {corr['r']:.4f} | **p-value:** {corr['p_value']:.6g} | **paired records:** {corr['n']}"
    )
    if pd.notna(corr["p_value"]):
        st.write(
            "Interpretation: "
            + (
                "Evidence of a nonzero linear association at α = 0.05."
                if corr["p_value"] < alpha
                else "No statistically significant linear association at α = 0.05."
            )
        )
    st.caption(
        "The chi-square tests assume independent draws and equal probability under the null. They test historical fit, not whether a lottery is fair or whether any number is due."
    )

with machine:
    st.subheader("Machine-learning comparison")
    if ml is None:
        st.error(f"Could not train models: {ml_error}")
    else:
        st.write(
            "**Prediction target:** whether each candidate white-ball number appears in a given draw."
        )
        st.write(
            "**Features:** frequency in the previous 20 draws, frequency across all prior eligible draws, and draws since last appearance. All features use past draws only."
        )
        st.write(
            f"**Chronological split:** training before {ml['cutoff'].date()}, testing on/after that date."
        )
        st.write(
            f"Training rows: {ml['train_rows']:,} | Test rows: {ml['test_rows']:,}"
        )
        st.dataframe(
            ml["metrics"].style.format(
                {
                    "Accuracy": "{:.4f}",
                    "ROC AUC": "{:.4f}",
                    "PR AUC": "{:.4f}",
                    "Brier score": "{:.4f}",
                    "Positive rate": "{:.4f}",
                }
            ),
            use_container_width=True,
        )
        st.markdown("""
        **Model interpretation**
        - Logistic Regression is the baseline classifier.
        - Random Forest is the more flexible ensemble model.
        - Dummy (prevalence reference) predicts using the training-set class prevalence.
        - ROC AUC and PR AUC measure ranking performance; Brier score measures probability calibration (lower is better).
        - Accuracy is included but can be misleading because only five of 69 candidate numbers appear in each draw.
        """)
        best = (
            ml["metrics"]["PR AUC"]
            .drop("Dummy (prevalence reference)", errors="ignore")
            .idxmax()
        )
        st.write(
            f"On this holdout, **{best}** has the higher PR AUC among the two trained models. This is a retrospective comparison, not a reliable lottery prediction."
        )
    if features is not None:
        st.download_button(
            "Download engineered ML dataset",
            features.to_csv(index=False).encode("utf-8"),
            "powerball_ml_features.csv",
            "text/csv",
        )

with ai:
    st.subheader("LangChain + OpenAI assistant")
    st.write(
        "AI requests are sent through LangChain's `ChatOpenAI` integration. The model receives summarized analysis results, not the full CSV."
    )
    context = (
        f"Dataset records={len(df)}; valid current-era draws={len(current)}; "
        f"date range={df['Draw Date'].min()} to {df['Draw Date'].max()}; "
        f"missing multiplier={int(df['Multiplier'].isna().sum())}; "
        f"missing Double Play={int(df['double_play_winning_numbers'].isna().sum())}; "
        f"invalid parsed draws={quality['invalid_draws']}; "
        f"white chi-square={tests['white_ball_chi_square']['statistic']:.3f}, "
        f"p={tests['white_ball_chi_square']['p_value']:.6g}; "
        f"Powerball chi-square={tests['powerball_chi_square']['statistic']:.3f}, "
        f"p={tests['powerball_chi_square']['p_value']:.6g}; "
        f"sum-multiplier Pearson r={corr['r']}, p={corr['p_value']}; "
        f"outlier sums flagged={len(outliers['flagged'])}."  # type: ignore
    )
    question = st.text_area(
        "Ask a question about the analysis",
        placeholder="Why did we analyze the current rules era separately?",
    )
    if st.button("Ask OpenAI", type="primary"):
        if not api_key:
            st.error("Enter an OpenAI API key in the sidebar first.")
        elif not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Consulting OpenAI through LangChain..."):
                try:
                    answer = ask_data_question(question, context, api_key, model_name)
                    st.session_state.setdefault("ai_chat_log", []).append(
                        {"question": question, "answer": answer}
                    )
                    st.markdown(answer)
                except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                    st.error(f"OpenAI request failed: {exc}")
    if st.session_state.get("ai_chat_log"):
        st.markdown("#### Recent AI interactions")
        for item in reversed(st.session_state["ai_chat_log"][-5:]):
            with st.expander(item["question"]):
                st.write(item["answer"])

    st.divider()
    st.subheader("AI-assisted decision reviews")
    st.write(
        "Each review sends a specific methodological prompt and observed evidence to OpenAI. You must independently record whether you accept, modify, or reject the recommendation."
    )
    st.session_state.setdefault("decision_log", [])
    evidence_map = {
        "Missing-value strategy": f"Missing Multiplier={int(df['Multiplier'].isna().sum())}; missing Double Play={int(df['double_play_winning_numbers'].isna().sum())}; valid rows={int(df['parse_valid'].sum())}.",
        "Anomaly detection": f"IQR fences for current-era white-ball sums: {outliers['lower_fence']:.2f} to {outliers['upper_fence']:.2f}; flagged={len(outliers['flagged'])}.",  # type: ignore
        "Statistical test selection": f"Current-era draws={len(current)}; white chi-square df=68, p={tests['white_ball_chi_square']['p_value']:.6g}; Powerball df=25, p={tests['powerball_chi_square']['p_value']:.6g}.",
        "Machine-learning design": "Chronological split; per-number labels; features from prior draws only; metrics include PR AUC, ROC AUC, Brier score; Dummy prior baseline included.",
    }
    for decision, prompt_text in DECISION_PROMPTS.items():
        with st.expander(decision):
            st.code(prompt_text)
            st.write("Evidence:", evidence_map[decision])
            if st.button(f"Generate AI review: {decision}", key=f"review_{decision}"):
                if not api_key:
                    st.error("Enter an OpenAI API key in the sidebar.")
                else:
                    with st.spinner("Generating critical review..."):
                        try:
                            response = review_decision(
                                decision,
                                prompt_text,
                                evidence_map[decision],
                                api_key,
                                model_name,
                            )
                            st.session_state[f"response_{decision}"] = response
                        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                            st.error(f"OpenAI request failed: {exc}")
            response = st.session_state.get(f"response_{decision}")
            if response:
                st.markdown(response)
                evaluation = st.text_area(
                    "Your evaluation and justification",
                    key=f"evaluation_{decision}",
                    placeholder="I accepted/modified/rejected this recommendation because...",
                )
                disposition = st.selectbox(
                    "Your decision",
                    ["Not evaluated", "Accepted", "Modified", "Rejected"],
                    key=f"disposition_{decision}",
                )
                if st.button(f"Save decision: {decision}", key=f"save_{decision}"):
                    st.session_state["decision_log"] = [
                        x
                        for x in st.session_state["decision_log"]
                        if x["decision"] != decision
                    ]
                    st.session_state["decision_log"].append(
                        {
                            "decision": decision,
                            "prompt": prompt_text,
                            "response": response,
                            "evaluation": evaluation,
                            "disposition": disposition,
                        }
                    )
                    st.success("Decision review saved for this session.")
    if st.session_state["decision_log"]:
        st.markdown("#### Saved decision log")
        st.dataframe(
            pd.DataFrame(st.session_state["decision_log"])[
                ["decision", "disposition", "evaluation"]
            ],
            use_container_width=True,
        )
        st.download_button(
            "Download AI decision log (JSON)",
            json.dumps(st.session_state["decision_log"], indent=2).encode("utf-8"),
            "ai_decision_log.json",
            "application/json",
        )

with conclusions:
    st.subheader("Conclusions and limitations")
    white_result = tests["white_ball_chi_square"]
    pb_result = tests["powerball_chi_square"]
    st.markdown(f"""
    **Current-era frequency tests (α = 0.05)**
    - White balls: {"Reject" if white_result["p_value"] < 0.05 else "Fail to reject"} the equal-frequency null hypothesis (χ² = {white_result["statistic"]:.2f}, p = {white_result["p_value"]:.4g}).
    - Powerballs: {"Reject" if pb_result["p_value"] < 0.05 else "Fail to reject"} the equal-frequency null hypothesis (χ² = {pb_result["statistic"]:.2f}, p = {pb_result["p_value"]:.4g}).
    - Missing multipliers and Double Play fields were retained rather than deleting main-draw records.
    - IQR outliers were flagged for inspection, not automatically removed.
    """)
    if ml is not None:
        st.write(
            "Machine-learning comparison is available above. Do not claim predictive usefulness unless the holdout metrics show a defensible improvement over the Dummy reference, and even then emphasize the randomness and limitations of lottery outcomes."
        )
    st.warning(
        "This project is an educational analysis of historical data. It does not provide winning-number predictions or gambling advice."
    )
    summary = {
        "rows": len(df),
        "current_draws": len(current),
        "date_min": str(df["Draw Date"].min().date()),
        "date_max": str(df["Draw Date"].max().date()),
        "missing_multiplier": int(df["Multiplier"].isna().sum()),
        "missing_double_play": int(df["double_play_winning_numbers"].isna().sum()),
        "invalid_draws": quality["invalid_draws"],
    }
    if ml is not None:
        pdf_bytes = build_pdf_report(
            summary,
            tests,
            ml["metrics"],
            figures_dir,
            st.session_state.get("decision_log", []),
        )
        report_path = ROOT / "report" / "powerball_analysis_report.pdf"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_bytes(pdf_bytes)
        st.download_button(
            "Download analysis report (PDF)",
            pdf_bytes,
            "powerball_analysis_report.pdf",
            "application/pdf",
        )
    else:
        st.info("PDF export requires successful model training.")

st.divider()
st.caption(
    "Reproducibility note: results depend on the exact CSV snapshot in data/lottery.csv. The source dataset is updated periodically; record the snapshot date when submitting."
)
