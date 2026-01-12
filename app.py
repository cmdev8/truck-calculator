# app.py
"""
Streamlit: Truck Buy vs Rent Estimator (HUF)
Adds:
- Upfront buying cost (one-time)
- Monthly summary table (expected km, rent cost, buy cost, savings)
- Monthly chart (expected rent vs buy by month) + cumulative savings line

Run:
  pip install -r requirements.txt
  streamlit run app.py

CSV format:
  job_date,distance_km
  2024-01-15,120.5
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st


# =========================
# Formatting helpers
# =========================

def fmt_huf(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{int(round(x)):,}".replace(",", " ") + " Ft"


def fmt_km(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{int(round(x)):,}".replace(",", " ") + " km"


def q(arr: np.ndarray, p: float) -> float:
    return float(np.quantile(arr, p))


# =========================
# Data + model
# =========================

@dataclass(frozen=True)
class Inputs:
    months: int
    sims: int
    new_cost_per_km: float
    rent_cost_per_km: float
    breakdown_prob: float
    fixed_monthly_buy_cost: float
    upfront_buy_cost: float
    seed: Optional[int] = None


def load_jobs(file_bytes: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(file_bytes))
    required = {"job_date", "distance_km"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"CSV missing columns: {missing}")

    df = df.copy()
    df["job_date"] = pd.to_datetime(df["job_date"], errors="coerce")
    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df = df.dropna(subset=["job_date", "distance_km"])
    df = df[df["distance_km"] > 0]
    df["year_month"] = df["job_date"].dt.to_period("M")

    if df.empty:
        raise ValueError("No valid rows after parsing. Check job_date and distance_km.")
    return df


# =========================
# Monte Carlo simulation + monthly aggregates
# =========================

def simulate_costs_with_monthly(df: pd.DataFrame, inp: Inputs) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      results_df: per-simulation totals
      monthly_df: expected monthly summary (means across simulations) with a lightweight chart-ready format
                 Month 1 includes upfront_buy_cost (cashflow view).
    """
    rng = np.random.default_rng(inp.seed)

    monthly_job_counts = df.groupby("year_month").size().values.astype(int)
    all_distances = df["distance_km"].values.astype(float)

    # Totals per simulation
    total_km = np.zeros(inp.sims, dtype=float)
    rent_cost = np.zeros(inp.sims, dtype=float)
    buy_cost = np.zeros(inp.sims, dtype=float)

    # Accumulators for expected monthly values (sum across sims, then / sims)
    km_m = np.zeros(inp.months, dtype=float)
    rent_m = np.zeros(inp.months, dtype=float)
    buy_m = np.zeros(inp.months, dtype=float)

    for s in range(inp.sims):
        km_s = 0.0
        rent_s = 0.0
        buy_s = inp.upfront_buy_cost  # upfront ONCE

        for m in range(inp.months):
            n_jobs = int(rng.choice(monthly_job_counts))

            # Fixed monthly cost always applies in BUY
            buy_month = inp.fixed_monthly_buy_cost
            rent_month = 0.0
            km_month = 0.0

            if n_jobs > 0:
                dists = rng.choice(all_distances, size=n_jobs, replace=True)
                km_month = float(dists.sum())

                # Rent
                rent_month = inp.rent_cost_per_km * km_month

                # Buy with breakdown per trip
                breakdown = rng.random(n_jobs) < inp.breakdown_prob
                km_break = float(dists[breakdown].sum())
                km_ok = km_month - km_break
                buy_month += (inp.new_cost_per_km * km_ok) + (inp.rent_cost_per_km * km_break)

            # cashflow: put upfront into month 1 (index 0)
            if m == 0:
                buy_month += inp.upfront_buy_cost

            # accumulate totals
            km_s += km_month
            rent_s += rent_month
            buy_s += (buy_month - (inp.upfront_buy_cost if m == 0 else 0.0))  # avoid double counting upfront

            # accumulate monthly sums (for expected monthly table)
            km_m[m] += km_month
            rent_m[m] += rent_month
            buy_m[m] += buy_month

        total_km[s] = km_s
        rent_cost[s] = rent_s
        buy_cost[s] = buy_s

    results_df = pd.DataFrame(
        {
            "total_km": total_km,
            "rent_cost": rent_cost,
            "buy_cost": buy_cost,
        }
    )
    results_df["diff_buy_minus_rent"] = results_df["buy_cost"] - results_df["rent_cost"]

    monthly_df = pd.DataFrame(
        {
            "month": np.arange(1, inp.months + 1, dtype=int),
            "expected_km": km_m / inp.sims,
            "expected_rent_cost": rent_m / inp.sims,
            "expected_buy_cost": buy_m / inp.sims,
        }
    )
    monthly_df["expected_savings_rent_minus_buy"] = monthly_df["expected_rent_cost"] - monthly_df["expected_buy_cost"]
    monthly_df["cumulative_savings_rent_minus_buy"] = monthly_df["expected_savings_rent_minus_buy"].cumsum()

    return results_df, monthly_df


# =========================
# Break-even calculations
# =========================

def break_even(
    rent_cost_per_km: float,
    new_cost_per_km: float,
    breakdown_prob: float,
    fixed_monthly_buy_cost: float,
    upfront_buy_cost: float,
    monthly_km_samples: np.ndarray,
    horizon_months: int,
) -> Dict[str, float | np.ndarray]:
    blended_buy_per_km = (
        new_cost_per_km * (1 - breakdown_prob)
        + rent_cost_per_km * breakdown_prob
    )
    savings_per_km = rent_cost_per_km - blended_buy_per_km  # >0 means buy saves per km (variable)

    fixed_total_over_horizon = upfront_buy_cost + fixed_monthly_buy_cost * horizon_months

    if savings_per_km <= 0:
        return {
            "blended_buy_per_km": blended_buy_per_km,
            "savings_per_km": savings_per_km,
            "break_even_km": np.inf,
            "break_even_months": np.array([np.inf]),
        }

    break_even_km = fixed_total_over_horizon / savings_per_km

    mk = monthly_km_samples.astype(float)
    mk = mk[mk > 0]
    if mk.size == 0:
        break_even_months = np.array([np.inf])
    else:
        # months where cumulative savings cover fixed costs:
        # per month expected savings ~= savings_per_km * monthly_km  minus fixed_monthly_cost
        # -> fixed costs: upfront + fixed_monthly * months
        # -> solve: savings_per_km * mk * months = upfront + fixed_monthly * months
        denom = (savings_per_km * mk) - fixed_monthly_buy_cost
        denom = denom[denom > 0]
        if denom.size == 0:
            break_even_months = np.array([np.inf])
        else:
            break_even_months = upfront_buy_cost / denom

    return {
        "blended_buy_per_km": blended_buy_per_km,
        "savings_per_km": savings_per_km,
        "break_even_km": break_even_km,
        "break_even_months": break_even_months,
    }


# =========================
# Streamlit UI
# =========================

st.set_page_config(page_title="Truck Buy vs Rent (HUF)", layout="wide")
st.title("🚚 Truck Buy vs Rent Estimator (HUF)")
st.caption("Monte Carlo (bootstrap from your CSV), breakdown risk, upfront CAPEX, monthly summary + monthly chart.")

with st.sidebar:
    st.header("1) Upload data")
    up = st.file_uploader("CSV (job_date, distance_km)", type=["csv"])

    st.header("2) Costs (HUF)")
    upfront_buy_cost = st.number_input("Upfront buying cost (Ft)", 0.0, value=18_000_000.0, step=100_000.0)
    fixed_monthly_buy_cost = st.number_input("Fixed monthly ownership cost (Ft/month)", 0.0, value=250_000.0, step=10_000.0)
    new_cost_per_km = st.number_input("Owned truck variable cost (Ft/km)", 0.0, value=170.0, step=1.0)
    rent_cost_per_km = st.number_input("Rental cost (Ft/km)", 0.0, value=320.0, step=1.0)
    breakdown_prob = st.slider("Breakdown probability per trip", 0.0, 1.0, 0.03, 0.005)

    st.header("3) Simulation")
    months = st.number_input("Horizon (months)", min_value=1, max_value=120, value=12, step=1)
    sims = st.number_input("Simulations", min_value=500, max_value=50_000, value=20_000, step=1000)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)

    run = st.button("Run simulation", type="primary", use_container_width=True)

if up is None:
    st.info("Upload a CSV to begin. Columns: job_date, distance_km")
    st.stop()

try:
    df = load_jobs(up.getvalue())
except Exception as e:
    st.error(f"Could not read CSV: {e}")
    st.stop()

df_month = df.groupby("year_month").agg(jobs=("distance_km", "size"), km=("distance_km", "sum")).reset_index()
monthly_km_hist = df_month["km"].to_numpy(dtype=float)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("Data preview")
    st.dataframe(df[["job_date", "distance_km"]].sort_values("job_date").head(30), use_container_width=True)

with right:
    st.subheader("Data summary")
    st.write(f"Months in history: **{df_month.shape[0]}**")
    st.write(f"Total jobs: **{df.shape[0]}**")
    st.write(f"Total km: **{fmt_km(float(df['distance_km'].sum()))}**")
    st.dataframe(
        df_month.rename(columns={"year_month": "month"})[["month", "jobs", "km"]],
        use_container_width=True,
        height=240,
    )

if not run:
    st.stop()

inp = Inputs(
    months=int(months),
    sims=int(sims),
    new_cost_per_km=float(new_cost_per_km),
    rent_cost_per_km=float(rent_cost_per_km),
    breakdown_prob=float(breakdown_prob),
    fixed_monthly_buy_cost=float(fixed_monthly_buy_cost),
    upfront_buy_cost=float(upfront_buy_cost),
    seed=int(seed),
)

try:
    results, monthly = simulate_costs_with_monthly(df, inp)
except Exception as e:
    st.error(f"Simulation failed: {e}")
    st.stop()

mean_buy = float(results["buy_cost"].mean())
mean_rent = float(results["rent_cost"].mean())
prob_buy_cheaper = float((results["diff_buy_minus_rent"] < 0).mean())
mean_total_km = float(results["total_km"].mean())

st.divider()
st.subheader("Totals (expected value)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Expected total km", fmt_km(mean_total_km))
c2.metric("Expected RENT cost", fmt_huf(mean_rent))
c3.metric("Expected BUY cost", fmt_huf(mean_buy))
c4.metric("P(BUY cheaper)", f"{prob_buy_cheaper:.1%}")

delta = mean_rent - mean_buy  # positive => buy cheaper
decision = "BUY" if mean_buy < mean_rent else "RENT" if mean_rent < mean_buy else "TIE"
st.markdown(
    f"### Decision: **{decision}**  \n"
    f"Expected (rent − buy) over **{inp.months} months**: **{fmt_huf(delta)}** "
    f"({'positive means BUY saves' if delta >= 0 else 'negative means RENT saves'})"
)

# =========================
# Monthly summary + chart
# =========================

st.divider()
st.subheader("Monthly summary (expected)")

# Chart-ready df (lightweight; months <= 120)
chart_df = monthly.set_index("month")[["expected_rent_cost", "expected_buy_cost"]]
st.caption("Monthly BUY includes upfront cost in Month 1 (cashflow view).")
st.bar_chart(chart_df)

# Cumulative savings line (still lightweight: <=120 points)
st.caption("Cumulative savings (rent − buy). Positive means BUY has saved money so far.")
st.line_chart(monthly.set_index("month")[["cumulative_savings_rent_minus_buy"]])

# Pretty table (formatted)
monthly_table = monthly.copy()
monthly_table["expected_km"] = monthly_table["expected_km"].map(fmt_km)
for col in ["expected_rent_cost", "expected_buy_cost", "expected_savings_rent_minus_buy", "cumulative_savings_rent_minus_buy"]:
    monthly_table[col] = monthly_table[col].map(fmt_huf)

st.dataframe(
    monthly_table,
    use_container_width=True,
    height=380 if inp.months <= 18 else 520,
)

# =========================
# Break-even section
# =========================

st.divider()
st.subheader("Break-even analysis")

be = break_even(
    rent_cost_per_km=inp.rent_cost_per_km,
    new_cost_per_km=inp.new_cost_per_km,
    breakdown_prob=inp.breakdown_prob,
    fixed_monthly_buy_cost=inp.fixed_monthly_buy_cost,
    upfront_buy_cost=inp.upfront_buy_cost,
    monthly_km_samples=monthly_km_hist,
    horizon_months=inp.months,
)

b1, b2, b3, b4 = st.columns(4)
b1.metric("Blended BUY variable cost (Ft/km)", fmt_huf(float(be["blended_buy_per_km"])))
b2.metric("Variable savings vs RENT (Ft/km)", fmt_huf(float(be["savings_per_km"])))
b3.metric(f"Break-even km (for {inp.months} months)", "∞" if not np.isfinite(be["break_even_km"]) else fmt_km(float(be["break_even_km"])))
b4.metric("Upfront cost", fmt_huf(inp.upfront_buy_cost))

months_samples = np.asarray(be["break_even_months"], dtype=float)
finite = months_samples[np.isfinite(months_samples)]
if finite.size == 0:
    st.warning("Break-even is not achievable with current inputs (or monthly km is too low after fixed costs).")
else:
    st.write(
        f"Break-even months (distribution from historical monthly km):  \n"
        f"- Mean: **{finite.mean():.1f}**  \n"
        f"- Median: **{np.median(finite):.1f}**  \n"
        f"- P10: **{q(finite, 0.10):.1f}**  \n"
        f"- P90: **{q(finite, 0.90):.1f}**"
    )

# =========================
# Download
# =========================

st.divider()
st.subheader("Download")
csv_out = results.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download per-simulation totals (CSV)",
    data=csv_out,
    file_name="simulation_totals.csv",
    mime="text/csv",
    use_container_width=True,
)

monthly_out = monthly.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download monthly expected summary (CSV)",
    data=monthly_out,
    file_name="monthly_expected_summary.csv",
    mime="text/csv",
    use_container_width=True,
)
