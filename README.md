# Personal Loan Default & Credit Risk Analysis

An end-to-end data analysis project evaluating borrower credit risk and loan default patterns using **Python (Pandas, NumPy, Matplotlib, Seaborn)** and **SQLite**.

## Dataset

- **Source:** [Loan Default Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default) (`Loan_default.csv`)
- **Scale:** 255,347 borrower loan records across 18 attributes (including income, loan amount, credit score, interest rate, debt-to-income ratio, loan purpose, and default status).

## Tech Stack & Project Structure

- **Languages & Libraries:** Python, Pandas, NumPy, Matplotlib, Seaborn
- **Database:** SQLite (`sqlite3`)
- **Structure:**
  - `dataset/Loan_default.csv` — Raw Kaggle dataset
  - `analysis.py` — Data cleaning, feature engineering, SQLite queries, and chart generation
  - `loan_risk.db` — SQLite database storing the cleaned `borrower_loans` table
  - `charts/` — Saved visualization PNGs

## Workflow Summary

1. **Data Cleaning (Pandas & NumPy):** Removed duplicates and imputed missing values (median for numeric columns, mode for categorical columns).
2. **Feature Engineering:** Created `LoanToIncome`, `Income_Tier`, `DTI_Bracket`, `Credit_Tier`, and a conditional `High_Risk_Flag`.
3. **SQLite Storage & Queries:** Loaded the cleaned dataset into SQLite (`borrower_loans`) and ran SQL aggregation queries (`GROUP BY`, `AVG`, `SUM`, `ROUND`) across risk segments.
4. **Visualization:** Generated charts in Matplotlib and Seaborn to compare default rates across borrower segments and inspect feature correlations.

## Key Findings

- **Portfolio Overview:** Across **255,347** borrowers (**29,653** defaults), the overall default rate is **11.61%** (average loan amount: **127,578.87**, average income: **82,499.30**).
- **Income Tier:** Borrowers in the **Low (<40k)** income bracket had a **19.03%** default rate—more than double the **9.03%** default rate in the **High (>120k)** bracket.
- **Credit Score & DTI:** Default rates were higher among **Poor (<580)** credit score borrowers (**12.47%**) compared to **Excellent (740+)** borrowers (**10.18%**), and among **Critical (>75%)** DTI borrowers (**12.30%**) compared to **Low (0-25%)** DTI borrowers (**10.58%**).
- **Loan Purpose:** **Business** loans showed the highest default rate (**12.33%**), while **Home** loans showed the lowest (**10.23%**).

## Visualizations

- ![Default Rate by DTI Bracket](charts/1_default_by_dti.png)
- ![Default Rate by Credit Score Tier](charts/2_default_by_credit_tier.png)
- ![Default Rate by Loan Purpose](charts/3_default_by_purpose.png)
- ![Correlation Heatmap](charts/4_correlation_heatmap.png)

## How to Run

```bash
pip install pandas numpy matplotlib seaborn
python analysis.py
```
