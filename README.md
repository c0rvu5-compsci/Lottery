# Powerball Historical Data Analysis

## Dataset

**Lottery Powerball Winning Numbers: Beginning 2010**  
Publisher: New York State Gaming Commission / NY Open Data  
Dataset page: https://data.ny.gov/en/Government-Finance/Lottery-Powerball-Winning-Numbers-Beginning-2010/d6yy-54nr  
CSV download: https://data.ny.gov/api/v3/views/d6yy-54nr/export.csv?accessType=DOWNLOAD

The included `data/lottery.csv` is the supplied dataset snapshot. The source is periodically updated, so future downloads may produce different results.

## Project structure

```text
PowerballAnalysis/
├── data/
│   └── lottery.csv
├── src/
│   ├── app.py
│   ├── data_processing.py
│   ├── exploratory_analysis.py
│   ├── statistical_analysis.py
│   ├── machine_learning.py
│   ├── ai_assistant.py
│   ├── reporting.py
│   └── visualizations.py
├── figures/                 # generated when the app runs
├── report/                  # reserved for submitted report artifacts
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.11 or newer
- An OpenAI API key for the AI assistant (the statistical and ML analyses work without one)
- Git

## Run locally

### Windows PowerShell

```powershell
cd PowerballAnalysis
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your OpenAI API key:

```text
OPENAI_API_KEY=your_real_key
```

Then launch:

```powershell
streamlit run src/app.py
```

### macOS / Linux

```bash
cd PowerballAnalysis
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Add `OPENAI_API_KEY=your_real_key` to `.env`, then run:

```bash
streamlit run src/app.py
```

## Analysis methodology

### Data quality

- Missing multiplier values are retained as missing because multiplier is not required for the main frequency analysis.
- Missing Double Play values are retained; this field is not used in the primary analysis.
- Main-draw parsing and date validation are explicit.
- IQR fences flag unusual five-white-ball sums. Flagged records are reviewed rather than automatically removed.

### Rules-era comparability

The current-format analysis begins on **October 7, 2015**, using five white balls from 1–69 and one Powerball from 1–26. Earlier draws remain available for overall descriptive and data-quality views but are excluded from current-format frequency tests and the ML task.

### Statistical tests

- Chi-square goodness-of-fit for the 69 white-ball frequencies.
- Chi-square goodness-of-fit for the 26 Powerball frequencies.
- Pearson correlation between white-ball sum and multiplier for rows with both values.

The chi-square null hypotheses specify equal probabilities among eligible numbers. Tests use alpha = 0.05. Statistical significance does not imply a number is more likely in a future draw.

### Machine learning

The supervised task creates one candidate-number record per eligible draw. The target is whether that number appears among the five white balls. Features use only earlier draws: prior 20-draw frequency, cumulative historical frequency, and draws since last appearance.

A chronological split prevents future-draw information from entering training features. Logistic Regression is the baseline; Random Forest is the advanced model; Dummy prior is a prevalence reference. ROC AUC, PR AUC, Brier score, and accuracy are reported. Because only five of 69 candidates appear per draw, accuracy alone is not an adequate measure.

### AI-assisted workflow

The AI assistant uses `langchain-openai` and `ChatOpenAI`. It sends prompts and compact analysis context to the OpenAI API only when the user submits a question or requests a decision review. The decision-review section covers missing-value handling, anomaly detection, statistical-test selection, and ML design. Students must independently record whether each recommendation was accepted, modified, or rejected and explain why.
