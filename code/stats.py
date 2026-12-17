import os
import textwrap

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import seaborn as sns

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
VIS_DIR = PROJECT_DIR / "visualizations"
os.makedirs(VIS_DIR, exist_ok=True)

ECDF_DIR = VIS_DIR / "ecdf"
VIOLIN_DIR = VIS_DIR / "violin"
BARS_HIST_DIR = VIS_DIR / "bars_and_histogram"

os.makedirs(ECDF_DIR, exist_ok=True)
os.makedirs(VIOLIN_DIR, exist_ok=True)
os.makedirs(BARS_HIST_DIR, exist_ok=True)

df = pd.read_parquet(DATA_DIR / "general_payments_2024_clean.parquet")

# Raw vs Log amount histogram
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(df["Total_Amount_of_Payment_USDollars"], bins=200)
axes[0].set_yscale("log")  # linear y would hide everything past the first bar
axes[0].set_title("Raw Payment Amount")
axes[0].set_xlabel("Amount (USD)")
axes[0].set_ylabel("Count (log scale)")

axes[1].hist(df["Log_Amount"], bins=200, density=True, alpha=0.6, label="Data")
# We overlay a normal curve, and if Log_Amount follows a normal distribution,
# this should hug the histogram closely
mu, sigma = df["Log_Amount"].mean(), df["Log_Amount"].std()
x = np.linspace(df["Log_Amount"].min(), df["Log_Amount"].max(), 500)
axes[1].plot(x, stats.norm.pdf(x, mu, sigma), "r-", lw=2, label="Fitted Normal")
axes[1].set_title("Log(1 + Payment Amount)")
axes[1].set_xlabel("Log Amount")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.tight_layout()
plt.savefig(BARS_HIST_DIR / "amount_histograms.png", dpi=150)
plt.close()

# Examining heavy-tailed distribution with Q-Q plot
fig, ax = plt.subplots(figsize=(6, 6))
stats.probplot(df["Log_Amount"], dist="norm", plot=ax)
ax.set_title("Q-Q Plot: Log_Amount vs Normal")
plt.tight_layout()
plt.savefig(BARS_HIST_DIR / "log_amount_qq_plot.png", dpi=150)
plt.close()

# Concentration of payments through Gini, Lorenz curves and topx% share
recipient_totals = (
    df.groupby("Covered_Recipient_Profile_ID", observed=True)["Total_Amount_of_Payment_USDollars"]
      .sum()
      .values
)

def gini_coefficient(values):
    values = np.sort(values)
    n = len(values)
    cum_values = np.cumsum(values)
    return (2 * np.sum(np.arange(1, n + 1) * values) - (n + 1) * cum_values[-1]) / (n * cum_values[-1])

def lorenz_curve(values):
    values = np.sort(values)
    cum_share = np.cumsum(values) / values.sum()
    cum_share = np.insert(cum_share, 0, 0)
    pop_share = np.linspace(0, 1, len(cum_share))
    return pop_share, cum_share

def top_pct_share(values, pct):
    values_sorted = np.sort(values)[::-1]
    n_top = max(1, int(len(values) * pct))
    return values_sorted[:n_top].sum() / values_sorted.sum()

gini = gini_coefficient(recipient_totals)
print(f"Gini coefficient (recipient totals): {gini:.4f}")

for pct in [0.01, 0.05, 0.10]:
    share = top_pct_share(recipient_totals, pct)
    print(f"Top {pct:.0%} of recipients receive {share:.1%} of total payments")

# Drawing
pop_share, cum_share = lorenz_curve(recipient_totals)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(pop_share, cum_share, label="Lorenz curve")
ax.plot([0, 1], [0, 1], "k--", label="Perfect equality")
ax.set_xlabel("Cumulative share of recipients")
ax.set_ylabel("Cumulative share of total payments")
ax.set_title(f"Lorenz Curve (Gini = {gini:.3f})")
ax.legend()
plt.tight_layout()
plt.savefig(BARS_HIST_DIR / "lorenz_curve.png", dpi=150)
plt.close()

# Specialties and nature of payment distributions with violin plots and ECDF
top_specialties = df["Covered_Recipient_Specialty_1"].value_counts().head(10).index
subset = df[df["Covered_Recipient_Specialty_1"].isin(top_specialties)]

fig, ax = plt.subplots(figsize=(10, 6))
sns.violinplot(data=subset, x="Covered_Recipient_Specialty_1", y="Log_Amount", ax=ax)
ax.set_title("Log Amount by Specialty (Top 10 by Payment Count)")
ax.set_xlabel("")
ax.set_ylabel("Log Amount")
labels = ax.get_xticklabels()
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(
    [textwrap.fill(label.get_text(), width=15) for label in labels],
    rotation=0
)
plt.tight_layout()
plt.savefig(VIOLIN_DIR / "log_amount_by_specialty.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(10, 6))
sns.violinplot(data=df,x="Form_of_Payment_or_Transfer_of_Value",y="Log_Amount",ax=ax)
ax.set_title("Log Amount by Form of Payment")
ax.set_xlabel("")
ax.set_ylabel("Log Amount")
labels = ax.get_xticklabels()
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(
    [textwrap.fill(label.get_text(), width=15) for label in labels],
    rotation=0
)
plt.tight_layout()
plt.savefig(VIOLIN_DIR / "log_amount_by_payment_type.png", dpi=150)
plt.close()

def save_ecdf(data, group_col, plot_filename, legend_filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    for group_val in data[group_col].unique():
        values = np.sort(data.loc[data[group_col] == group_val, "Log_Amount"])
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y, label=group_val)
    ax.set_xlabel("Log Amount")
    ax.set_ylabel("Cumulative proportion")
    ax.set_title(f"ECDF of Log Amount by {group_col}")
    handles, labels = ax.get_legend_handles_labels()
    plt.tight_layout()
    plt.savefig(ECDF_DIR / f"{plot_filename}.png", dpi=150)
    plt.close()

    fig_legend = plt.figure(figsize=(4, len(labels) * 0.3))
    fig_legend.legend(handles, labels, loc="center")
    plt.axis("off")
    plt.savefig(ECDF_DIR / f"{legend_filename}.png", dpi=150, bbox_inches="tight")
    plt.close()


save_ecdf(df, "Form_of_Payment_or_Transfer_of_Value",
          "log_amount_ecdf_by_payment_type", "log_amount_ecdf_by_payment_type_legend")
save_ecdf(subset, "Covered_Recipient_Specialty_1",
          "log_amount_ecdf_by_specialty", "log_amount_ecdf_by_specialty_legend")


# Visualizations for specialty table from step 1, most paid companies by total amount AND by number of payments
specialty_totals = pd.read_csv(DATA_DIR / "aggregates" / "specialty_year.csv")

top_by_amount = specialty_totals.sort_values("total_amount", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_by_amount["Covered_Recipient_Specialty_1"], top_by_amount["total_amount"])
ax.invert_yaxis()
ax.set_xlabel("Total Amount (USD)")
ax.set_title("Top 15 Specialties by Total Payment Amount")
plt.tight_layout()
plt.savefig(BARS_HIST_DIR / "top_specialties_by_total_amount.png", dpi=150)
plt.close()

top_by_count = specialty_totals.sort_values("n_payments", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_by_count["Covered_Recipient_Specialty_1"], top_by_count["n_payments"])
ax.invert_yaxis()
ax.set_xlabel("Number of Payments")
ax.set_title("Top 15 Specialties by Payment Count")
plt.tight_layout()
plt.savefig(BARS_HIST_DIR / "top_specialties_by_payment_count.png", dpi=150)
plt.close()
print("Saved visualizations in folder.")

# ===== NEW: TEXT SUMMARIES of what the figures show, so the results can be read without the images =====
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
AMOUNT = "Total_Amount_of_Payment_USDollars"
SPECIALTY = "Covered_Recipient_Specialty_1"
FORM = "Form_of_Payment_or_Transfer_of_Value"
NATURE = "Nature_of_Payment_or_Transfer_of_Value"
TYPE = "Covered_Recipient_Type"
quantiles = [0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]

print("\n--- Amount summary (raw histogram) ---")
print(f"Rows: {len(df):,}, total ${df[AMOUNT].sum():,.0f}, mean ${df[AMOUNT].mean():,.2f}, max ${df[AMOUNT].max():,.2f}")
print("Amount quantiles (USD):", df[AMOUNT].quantile(quantiles).round(2).to_dict())
print("Share of rows below $10 / $100 / $1,000:", [round(float((df[AMOUNT] < t).mean()), 3) for t in (10, 100, 1000)])

print(f"\n--- Log amount (log histogram) --- mean {mu:.3f}, std {sigma:.3f}, "
      f"skewness {stats.skew(df['Log_Amount']):.3f}, excess kurtosis {stats.kurtosis(df['Log_Amount']):.3f} (both are 0 for a normal curve)")
edges = np.arange(np.floor(df["Log_Amount"].min()), df["Log_Amount"].max() + 0.5, 0.5)
counts, _ = np.histogram(df["Log_Amount"], bins=edges)
hist = pd.DataFrame({"log_from": edges[:-1], "usd_from": np.expm1(edges[:-1]), "rows": counts, "share": counts / counts.sum()})
hist["local_peak"] = np.where((hist["rows"] > hist["rows"].shift(1)) & (hist["rows"] > hist["rows"].shift(-1)), "<-- peak", "")
print(hist.to_string(index=False))
band = df[df["Log_Amount"].between(4.5, 5.5)]
print(f"\nRows with log amount 4.5 to 5.5 (about $90 to $244): {len(band):,}")
print("Their top payment natures (share):", band[NATURE].value_counts(normalize=True).head(5).round(3).to_dict())
print("Their most common exact amounts (USD, rounded):", band[AMOUNT].round(0).value_counts().head(10).to_dict())

print("\n--- Q-Q plot as numbers: actual log amount vs what a normal curve would give ---")
qq = pd.DataFrame({"quantile": quantiles, "actual": df["Log_Amount"].quantile(quantiles).values,
                   "normal_expected": mu + sigma * stats.norm.ppf(quantiles)})
qq["difference"] = qq["actual"] - qq["normal_expected"]
print(qq.to_string(index=False))

print("\n--- Lorenz curve as numbers ---")
sorted_totals = np.sort(recipient_totals)
cum_money = np.cumsum(sorted_totals) / sorted_totals.sum()
print(f"Recipients: {len(sorted_totals):,}. Share of money held by the smallest 50% / 90% / 99% of recipients:",
      [round(float(cum_money[int(len(sorted_totals) * p) - 1]), 4) for p in (0.5, 0.9, 0.99)])

def describe(data, group_col):
    g = data.groupby(group_col, observed=True)
    out = pd.DataFrame({"rows": g.size(), "row_share": g.size() / len(df), "money_share": g[AMOUNT].sum() / df[AMOUNT].sum(),
                        "median_usd": g[AMOUNT].median(), "p95_usd": g[AMOUNT].quantile(0.95), "p99_usd": g[AMOUNT].quantile(0.99),
                        "max_usd": g[AMOUNT].max(), "mean_log": g["Log_Amount"].mean(), "std_log": g["Log_Amount"].std()})
    return out.sort_values("rows", ascending=False)

print("\n--- Violin / ECDF by specialty (top 10 by payment count) ---")
print(describe(subset, SPECIALTY).to_string())
print("\n--- Violin / ECDF by form of payment ---")
print(describe(df, FORM).to_string())
print("\n--- By nature of payment (top 10 by rows) ---")
print(describe(df, NATURE).head(10).to_string())
print("\n--- By recipient type ---")
print(describe(df, TYPE).to_string())

print("\n--- Bar charts as numbers ---")
st = specialty_totals.assign(share_amount=lambda d: d["total_amount"] / d["total_amount"].sum(),
                             share_payments=lambda d: d["n_payments"] / d["n_payments"].sum())
print(f"Specialties: {len(st)}. The top 5 by amount hold {st.nlargest(5, 'total_amount')['share_amount'].sum():.1%} of the money")
print("Top 15 by total amount:\n", st.sort_values("total_amount", ascending=False).head(15).to_string(index=False))
print("Top 15 by number of payments:\n", st.sort_values("n_payments", ascending=False).head(15).to_string(index=False))
# ===== END NEW =====