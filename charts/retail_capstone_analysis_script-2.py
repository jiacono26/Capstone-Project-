"""
ISM2411 Capstone — Retail Store Sales Analysis
Author: Portfolio Analytics Walkthrough
Date:   2026-12-06

Business Questions:
1. Which product category drove the most revenue, and was that consistent across regions?
2. Is there a seasonal pattern in sales—which months are strongest, and by how much above average?
3. What share of total revenue comes from order lines above the 90th percentile?
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "capstone_retail.csv"
CHARTS_DIR = BASE_DIR / "charts"
CLEAN_OUTPUT = BASE_DIR / "data" / "clean_data.csv"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_currency(series: pd.Series) -> pd.Series:
    """Convert currency strings like '$1,299.00' or '-$45.00' into float values."""
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "TBD": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print("\nMissing values before cleaning:\n", df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names to snake_case for consistent indexing
df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(r"[^a-z0-9]+", "_", regex=True)
    .str.strip("_")
)

# Drop rows missing essential order_date and parse mixed formats
df = df.dropna(subset=["order_date"]).copy()
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df = df.dropna(subset=["order_date"]).copy()

# Convert unit_price currency text to float and exclude negative return prices
df["unit_price"] = parse_currency(df["unit_price"])
df = df[df["unit_price"] >= 0].copy()

# Clean quantity_sold, exclude impossible placeholder values like 9999, and fill missing with median
df["quantity_sold"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
df = df[(df["quantity_sold"].isna()) | ((df["quantity_sold"] != 9999) & (df["quantity_sold"] > 0))].copy()
df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# Clean category and region text, normalize extra whitespace/casing, and fix known typos
df["product_category"] = (
    df["product_category"]
    .astype(str)
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.title()
    .replace({
        "Electronix": "Electronics",
        "Furnitu Re": "Furniture",
    })
)
df["region"] = (
    df["region"]
    .astype(str)
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.title()
)

# Remove exact duplicate rows
df = df.drop_duplicates().copy()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["revenue"] = df["unit_price"] * df["quantity_sold"]
df["month"] = df["order_date"].dt.month
df["month_name"] = df["order_date"].dt.strftime("%b")
df["quarter"] = df["order_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
total_revenue = df["revenue"].sum()
print(f"\nTotal forward revenue: ${total_revenue:,.2f}")
print("\nRevenue by region:\n", df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: Which product category drove the most revenue, and was that consistent across regions?
cat_totals = df.groupby("product_category")["revenue"].sum().sort_values(ascending=False)
print("\nQ1 — Revenue by category:\n", cat_totals)

region_cat = df.pivot_table(
    index="region",
    columns="product_category",
    values="revenue",
    aggfunc="sum",
    fill_value=0,
)
region_cat.plot(kind="bar", figsize=(11, 6))
plt.title("Forward Revenue by Product Category Across Regions")
plt.xlabel("Region")
plt.ylabel("Revenue (USD)")
plt.xticks(rotation=0)
plt.legend(title="Product Category", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q1_revenue_by_category_region.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 1: Furniture led overall revenue ($5,331.93, 47.6%), but category leadership varied by region.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Is there a seasonal pattern in sales—which months are strongest, and by how much above average?
monthly_rev = (
    df.groupby(["month", "month_name"])["revenue"]
    .sum()
    .reset_index()
    .sort_values("month")
)
avg_monthly_rev = monthly_rev["revenue"].mean()
monthly_rev["pct_vs_avg"] = ((monthly_rev["revenue"] - avg_monthly_rev) / avg_monthly_rev) * 100
print("\nQ2 — Monthly revenue vs average:\n", monthly_rev)

plt.figure(figsize=(10, 6))
sns.barplot(data=monthly_rev, x="month_name", y="revenue", color="#2b6cb0")
plt.axhline(avg_monthly_rev, color="#c53030", linestyle="--", linewidth=1.5, label="Monthly Average")
plt.title("Monthly Forward Revenue vs. Monthly Average")
plt.xlabel("Month")
plt.ylabel("Revenue (USD)")
plt.legend()
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q2_monthly_seasonality.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 2: January led at $6,851.56 (+328.0% vs. $1,600.92 monthly average), followed by December at $2,137.98 (+33.5%).

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: What share of total revenue comes from order lines above the 90th percentile?
p90_threshold = df["revenue"].quantile(0.90)
top_tier_rev = df.loc[df["revenue"] > p90_threshold, "revenue"].sum()
other_rev = total_revenue - top_tier_rev
top_tier_share = (top_tier_rev / total_revenue) * 100
print(
    f"\nQ3 — P90 threshold: ${p90_threshold:,.2f} | Top 10% revenue: "
    f"${top_tier_rev:,.2f} ({top_tier_share:.1f}%)"
)

tier_summary = pd.DataFrame({
    "Tier": ["Top 10% (> 90th Pct)", "Bottom 90% (<= 90th Pct)"],
    "Revenue": [top_tier_rev, other_rev],
    "Share_Pct": [top_tier_share, 100.0 - top_tier_share],
})

plt.figure(figsize=(8, 5.5))
bars = plt.bar(tier_summary["Tier"], tier_summary["Revenue"], color=["#2f855a", "#a0aec0"])
for bar, pct in zip(bars, tier_summary["Share_Pct"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{pct:.1f}%",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )
plt.title("Revenue Concentration: Top 10% Order Lines vs. Remaining 90%")
plt.xlabel("Order Line Revenue Tier")
plt.ylabel("Total Revenue (USD)")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q3_top_tier_revenue_concentration.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 3: Order lines above the 90th percentile (>$989.34) generated $4,735.95 (42.3% of total revenue).

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(CLEAN_OUTPUT, index=False)
print(f"\nCapstone complete. Clean data saved to {CLEAN_OUTPUT}")