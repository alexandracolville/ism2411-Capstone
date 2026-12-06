"""
ISM2411 Capstone - Retail Sales Analysis
Author: Alexandra Colville
Date: Dec 5, 2026

Business Questions:
1. Which product category drove the most revenue overall, and how does it compare to other categories?
2. Is there a seasonal pattern in sales across the year, and which month performed best?
3. How do Customer Segments (Corporate, Consumer, Home Office) differ in total revenue and average order value?

AI Disclosure: Used Geminiy7y7 to help structure the business questions and debug matplotlib formatting.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ──────────────────────────────────────────────────────────────────
DATA_FILE = "data/capstone_retail.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ─────────────────────────────────────────────────────────────────
# Standardize column names to lowercase with underscores so they are easier to work with
df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

# Drop rows missing order_date
# Reason: Cannot analyze monthly or seasonal trends without a valid transaction date
df = df.dropna(subset=["order_date"])

# Parse order_date - coerce bad dates (like "pending", "TBD", or invalid dates) to NaT and drop them
# Reason: Ensures all dates are uniform datetime objects for time-based grouping
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["order_date"])

# Fill missing region values with "Unknown"
# Reason: Keeping rows with missing regions preserves accurate overall revenue totals
df["region"] = df["region"].fillna("Unknown").str.strip()

# Fix unit_price: strip "$" and ",", convert to float
# Reason: Currency symbols and commas force Python to read prices as text instead of numbers
df["unit_price"] = df["unit_price"].astype(str).str.replace("$", "", regex=False)
df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# Exclude returns (negative unit_price)
# Reason: Analysis focuses on completed positive sales; returns distort revenue totals and averages
df = df[df["unit_price"] >= 0]

# Remove impossible placeholder values (9999) and zero-unit rows in quantity_sold
# Reason: 9999 is a data-entry placeholder and 0-unit orders do not represent valid completed sales
df = df[(df["quantity_sold"] != 9999) & (df["quantity_sold"] != 0)]

# Fill missing quantity_sold with median
# Reason: Median avoids skewing order quantities with outliers while retaining valid rows
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Fix category typos ("Electronix", "Furnitu Re") and extra whitespace
# Reason: Prevents the same category from being split into separate groups during aggregation
df["product_category"] = df["product_category"].str.strip().str.title()
df["product_category"] = df["product_category"].replace(
    {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
)

# Standardize customer_segment text formatting
# Reason: Ensures consistent grouping across customer types
df["customer_segment"] = df["customer_segment"].str.strip().str.title()

# Remove exact duplicate rows
# Reason: Prevents double-counting identical transactions
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ───────────────────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nRevenue by region:")
print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ───────────────────────────────────────────────────
# Question: Which product category drove the most revenue overall, and how does it compare to other categories?

cat_rev = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
total_rev = cat_rev.sum()
cat_pct = (cat_rev / total_rev) * 100

print("\n--- Q1: Revenue by Product Category ---")
for cat, rev in cat_rev.items():
    print(f"{cat}: ${rev:,.2f} ({cat_pct[cat]:.1f}% of total)")

plt.figure(figsize=(9, 5))
plt.bar(cat_rev.index, cat_rev.values, color="steelblue")
plt.title("Total Revenue by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Revenue ($)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig("charts/q1_category_revenue.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Electronics drove the highest revenue at $830,518.13 (41.0% of total sales), more than double second-place Furniture ($345,778.02, 17.1%).

# ── 6. BUSINESS QUESTION 2 ───────────────────────────────────────────────────
# Question: Is there a seasonal pattern in sales across the year, and which month performed best?

monthly_rev = df.groupby("month")["revenue"].sum().reindex(range(1, 13), fill_value=0)
avg_monthly_rev = monthly_rev.mean()
peak_month = monthly_rev.idxmax()
peak_val = monthly_rev.max()
pct_above_avg = ((peak_val - avg_monthly_rev) / avg_monthly_rev) * 100

print("\n--- Q2: Monthly Revenue Trend ---")
print(monthly_rev)
print(f"Average monthly revenue: ${avg_monthly_rev:,.2f}")
print(f"Peak month: Month {peak_month} with ${peak_val:,.2f} ({pct_above_avg:.1f}% above average)")

plt.figure(figsize=(9, 5))
plt.plot(monthly_rev.index, monthly_rev.values, marker="o", linewidth=2, color="darkgreen")
plt.axhline(avg_monthly_rev, color="gray", linestyle="--", label=f"Monthly Avg (${avg_monthly_rev:,.0f})")
plt.title("Monthly Revenue Trend Across 2025")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Total Revenue ($)")
plt.xticks(range(1, 13))
plt.legend()
plt.tight_layout()
plt.savefig("charts/q2_monthly_trend.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Sales steadily climbed toward the end of the year, peaking in December at $216,243.15 (28.0% above the $168,926.53 monthly average) compared to January's low of $123,576.64.

# ── 7. BUSINESS QUESTION 3 ───────────────────────────────────────────────────
# Question: How do Customer Segments differ in total revenue and average order value?

seg_stats = df.groupby("customer_segment").agg(
    total_revenue=("revenue", "sum"),
    order_count=("revenue", "count"),
    avg_order_value=("revenue", "mean")
).sort_values(by="total_revenue", ascending=False)

seg_stats["pct_of_total"] = (seg_stats["total_revenue"] / seg_stats["total_revenue"].sum()) * 100

print("\n--- Q3: Customer Segment Performance ---")
print(seg_stats)

plt.figure(figsize=(8, 5))
sns.barplot(x=seg_stats.index, y=seg_stats["avg_order_value"], hue=seg_stats.index, palette="muted", legend=False)
plt.title("Average Order Value (AOV) by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Order Value ($)")
plt.tight_layout()
plt.savefig("charts/q3_segment_aov.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Corporate customers led total revenue at $977,552.87 (48.2% of sales) because their average order value ($651.27) was more than double Consumer orders ($319.15), despite Consumers placing more total orders (2,546 vs. 1,501).

# ── 8. SAVE CLEAN DATA ───────────────────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")