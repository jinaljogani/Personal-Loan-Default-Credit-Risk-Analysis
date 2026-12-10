import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set visual style
sns.set_theme(style="whitegrid")
os.makedirs("charts", exist_ok=True)

#----> 1. LOAD & INSPECT DATA

df = pd.read_csv("D:\AIML\loan-default-risk-analysis\dataset\Loan_default.csv")

print(f"Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
print("Missing values per column:\n", df.isnull().sum()[df.isnull().sum() > 0])

# Drop duplicates if any and fill numeric/categorical nulls safely
df = df.drop_duplicates()
for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

#----> 2. FEATURE ENGINEERING (NUMPY & PANDAS)

# Loan-to-Income Ratio (prevent division by zero with np.where)
df["LoanToIncome"] = np.where(
    df["Income"] > 0, np.round(df["LoanAmount"] / df["Income"], 3), 0
)

# Income Categories
df["Income_Tier"] = pd.cut(
    df["Income"],
    bins=[0, 40000, 80000, 120000, np.inf],
    labels=["Low (<40k)", "Lower-Mid (40k-80k)", "Upper-Mid (80k-120k)", "High (>120k)"]
)

# Debt-to-Income (DTI) Brackets
df["DTI_Bracket"] = pd.cut(
    df["DTIRatio"],
    bins=[0, 0.25, 0.50, 0.75, 1.0],
    labels=["Low (0-25%)", "Moderate (25-50%)", "High (50-75%)", "Critical (>75%)"],
    include_lowest=True
)

# Credit Score Tiers
df["Credit_Tier"] = pd.cut(
    df["CreditScore"],
    bins=[0, 579, 669, 739, 850],
    labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)"]
)

# High-Risk Flag using NumPy
df["High_Risk_Flag"] = np.where(
    (df["DTIRatio"] > 0.50) & (df["CreditScore"] < 650), 1, 0
)

#----> 3. STORE IN SQLITE & RUN SQL QUERIES
db_path = "loan_risk.db"
conn = sqlite3.connect(db_path)

# Save cleaned table to SQLite
df.to_sql("borrower_loans", conn, if_exists="replace", index=False)
print(f"\nSaved cleaned dataset to SQLite database: {db_path}")

# Query 1: Overall Portfolio Summary
q_summary = """
SELECT 
    COUNT(*) AS total_borrowers,
    SUM("Default") AS total_defaults,
    ROUND(AVG("Default") * 100, 2) AS overall_default_rate_pct,
    ROUND(AVG(LoanAmount), 2) AS avg_loan_amount,
    ROUND(AVG(Income), 2) AS avg_income
FROM borrower_loans;
"""
print("\n--- Portfolio Summary ---")
print(pd.read_sql(q_summary, conn))

# Query 2: Default Rate by DTI Bracket
q_dti = """
SELECT 
    DTI_Bracket,
    COUNT(*) AS borrower_count,
    ROUND(AVG("Default") * 100, 2) AS default_rate_pct,
    ROUND(AVG(InterestRate), 2) AS avg_interest_rate
FROM borrower_loans
GROUP BY DTI_Bracket
ORDER BY default_rate_pct DESC;
"""
dti_df = pd.read_sql(q_dti, conn)
print("\n--- Default Rate by DTI Bracket ---")
print(dti_df)

# Query 3: Default Rate by Credit Score Tier
q_credit = """
SELECT 
    Credit_Tier,
    COUNT(*) AS borrower_count,
    ROUND(AVG("Default") * 100, 2) AS default_rate_pct,
    ROUND(AVG(LoanAmount), 2) AS avg_loan_amount
FROM borrower_loans
GROUP BY Credit_Tier
ORDER BY default_rate_pct DESC;
"""
credit_df = pd.read_sql(q_credit, conn)
print("\n--- Default Rate by Credit Tier ---")
print(credit_df)

# Query 4: Default Rate by Loan Purpose
q_purpose = """
SELECT 
    LoanPurpose,
    COUNT(*) AS total_loans,
    ROUND(AVG("Default") * 100, 2) AS default_rate_pct,
    ROUND(AVG(LoanToIncome), 3) AS avg_loan_to_income
FROM borrower_loans
GROUP BY LoanPurpose
ORDER BY default_rate_pct DESC;
"""
purpose_df = pd.read_sql(q_purpose, conn)
print("\n--- Default Rate by Loan Purpose ---")
print(purpose_df)

# Query 5: Default Rate by Income Tier
q_income = """
SELECT 
    Income_Tier,
    COUNT(*) AS borrower_count,
    ROUND(AVG("Default") * 100, 2) AS default_rate_pct
FROM borrower_loans
GROUP BY Income_Tier
ORDER BY default_rate_pct DESC;
"""
income_df = pd.read_sql(q_income, conn)
print("\n--- Default Rate by Income Tier ---")
print(income_df)

conn.close()

#----> 4. GENERATE & SAVE CHARTS (MATPLOTLIB & SEABORN)
# Chart 1: Default Rate by DTI Bracket

plt.figure(figsize=(8, 5))
ax = sns.barplot(data=dti_df, x="DTI_Bracket", y="default_rate_pct", palette="Reds_r")
plt.title("Loan Default Rate (%) by Debt-to-Income (DTI) Bracket", fontsize=13, fontweight="bold")
plt.xlabel("DTI Bracket")
plt.ylabel("Default Rate (%)")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3)
plt.tight_layout()
plt.savefig("charts/1_default_by_dti.png", dpi=300)
plt.close()

# Chart 2: Default Rate by Credit Score Tier
plt.figure(figsize=(8, 5))
ax = sns.barplot(data=credit_df, x="Credit_Tier", y="default_rate_pct", palette="Blues_d")
plt.title("Loan Default Rate (%) by Credit Score Tier", fontsize=13, fontweight="bold")
plt.xlabel("Credit Score Tier")
plt.ylabel("Default Rate (%)")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3)
plt.tight_layout()
plt.savefig("charts/2_default_by_credit_tier.png", dpi=300)
plt.close()

# Chart 3: Default Rate by Loan Purpose
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=purpose_df, x="default_rate_pct", y="LoanPurpose", palette="viridis")
plt.title("Loan Default Rate (%) by Loan Purpose", fontsize=13, fontweight="bold")
plt.xlabel("Default Rate (%)")
plt.ylabel("Loan Purpose")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3)
plt.tight_layout()
plt.savefig("charts/3_default_by_purpose.png", dpi=300)
plt.close()

# Chart 4: Correlation Heatmap of Key Numeric Features
num_cols = ["Age", "Income", "LoanAmount", "CreditScore", "MonthsEmployed", "InterestRate", "DTIRatio", "LoanToIncome", "Default"]
plt.figure(figsize=(9, 7))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap of Borrower Risk Metrics", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/4_correlation_heatmap.png", dpi=300)
plt.close()

print("\nAll 4 charts saved inside the 'charts/' folder!")