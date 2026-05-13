import pandas as pd
import numpy as np
from scipy import stats
import sys
# 1. CONFIGURATION & DATA LOADING
FILE_NAME = 'data.csv'  # Ensure your Kaggle CSV is in this folder

try:
    df = pd.read_csv(FILE_NAME, encoding='ISO-8859-1')
except FileNotFoundError:
    print(f"Error: {FILE_NAME} not found.")
    sys.exit()

# Setup columns (update these to match your Kaggle dataset)
COL_DATE = 'InvoiceDate'
COL_REV = 'UnitPrice'
COL_QTY = 'Quantity'
df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors='coerce')
df['TotalSales'] = df[COL_REV] * df[COL_QTY]

# 2. HYPOTHESIS TESTING (Task 4 - Step 3)
# --- TEST 1: T-Test (Numerical Comparison) ---
# Hypothesis: "Average customer spend in Q1 is different from Q2."
group_q1 = df[df[COL_DATE].dt.quarter == 1]['TotalSales'].dropna()
group_q2 = df[df[COL_DATE].dt.quarter == 2]['TotalSales'].dropna()

t_stat, p_val_t = stats.ttest_ind(group_q1, group_q2, equal_var=False)

# --- TEST 2: Chi-Squared Test (Proportions) ---
# Hypothesis: "Is there a significant difference in the count of high-value vs low-value orders?"
# We create a contingency table of counts
high_value_q1 = len(df[(df[COL_DATE].dt.quarter == 1) & (df['TotalSales'] > 50)])
low_value_q1 = len(df[(df[COL_DATE].dt.quarter == 1) & (df['TotalSales'] <= 50)])

high_value_q2 = len(df[(df[COL_DATE].dt.quarter == 2) & (df['TotalSales'] > 50)])
low_value_q2 = len(df[(df[COL_DATE].dt.quarter == 2) & (df['TotalSales'] <= 50)])

contingency_table = [[high_value_q1, low_value_q1], [high_value_q2, low_value_q2]]
chi2, p_val_chi, dof, ex = stats.chi2_contingency(contingency_table)
# 3. RESULTS INTERPRETATION
print("=== STATISTICAL VALIDATION SUMMARY ===")
print(f"T-Test (AOV Comparison) p-value: {p_val_t:.5f}")
print(f"Chi-Squared (Retention/Proportions) p-value: {p_val_chi:.5f}")

def check_significance(p):
    if p < 0.05:
        return "SUCCESS: Result is Statistically Significant (p < 0.05)"
    else:
        return "FAIL: Result is NOT Statistically Significant (p > 0.05)"

print(f"\nAOV Hypothesis: {check_significance(p_val_t)}")
print(f"Proportions Hypothesis: {check_significance(p_val_chi)}")
