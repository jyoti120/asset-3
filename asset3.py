# app.py
"""
Asset Allocation Plan with Risk - Streamlit App
Single-file Streamlit app to suggest allocations and run Monte Carlo projections.

How to run:
  pip install -r requirements.txt
  streamlit run app.py
"""

from datetime import datetime
import io
import base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Asset Allocation Plan with Risk", layout="wide")

# ---------------------------
# Helper functions & defaults
# ---------------------------

DEFAULT_ASSET_STATS = {
    # annual expected return, annual volatility (std dev)
    "US Equity": (0.08, 0.17),
    "Global Equity": (0.075, 0.16),
    "EM Equity": (0.10, 0.25),
    "US Bonds": (0.03, 0.06),
    "IG Corporate Bonds": (0.035, 0.08),
    "High Yield Bonds": (0.05, 0.12),
    "Gold": (0.02, 0.18),
    "Cash": (0.005, 0.01),
    "Real Estate (REITs)": (0.06, 0.20),
}

RISK_TEMPLATES = {
    "Conservative": {
        "US Equity": 0.15, "Global Equity": 0.10, "EM Equity": 0.05,
        "US Bonds": 0.40, "IG Corporate Bonds": 0.15, "Cash": 0.10,
    },
    "Balanced": {
        "US Equity": 0.25, "Global Equity": 0.20, "EM Equity": 0.10,
        "US Bonds": 0.20, "IG Corporate Bonds": 0.10, "Real Estate (REITs)": 0.10,
    },
    "Aggressive": {
        "US Equity": 0.35, "Global Equity": 0.25, "EM Equity": 0.15,
        "Real Estate (REITs)": 0.10, "High Yield Bonds": 0.05, "Gold": 0.10,
    }
}


def normalize_allocations(d):
    """Normalize a mapping of allocations so they sum to 1 (if total > 0)."""
    if not d:
        return d
    s = sum(d.values())
    if s == 0:
        return {k: 0 for k in d}
    return {k: v / s for k, v in d.items()}


def build_portfolio_stats(alloc):
    """
    Given allocations (fractional), compute portfolio expected return and volatility
    using a simple weighted average for return and naive approach for volatility:
    vol_portfolio = sqrt(sum( (w_i * sigma_i)^2 ))  # assumes zero correlations (conservative)
    """
    mu = 0.0
    var = 0.0
    for asset, w in alloc.items():
        if w <= 0:
            continue
        mu_i, sigma_i = DEFAULT_ASSET_STATS.get(asset, (0.04, 0.12))
        mu += w * mu_i
        var += (w * sigma_i) ** 2
    sigma = np.sqrt(var)
    return mu, sigma


def monte_carlo_projection(initial_amount, monthly_contribution, years, mu, sigma, sims=1000, steps_per_year=12, random_seed=None):
    """
    Monte Carlo geometric Brownian motion style projection (lognormal discrete).
    Returns an array shape (sims, steps+1) of portfolio values.
    monthly contribution is added at each period (end of period).
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    steps = int(years * steps_per_year)
    dt = 1.0 / steps_per_year
    results = np.zeros((sims, steps + 1))
    results[:, 0] = initial_amount

    drift = (mu - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt)

    for t in range(1, steps + 1):
        z = np.random.normal(size=sims)
        growth_factors = np.exp(drift + diffusion * z)
        results[:, t] = results[:, t - 1] * growth_factors + monthly_contribution

    return results


def df_from_simulation(sim_matrix, steps_per_year):
    """Return a long-form dataframe of simulation percentiles over time (yearly)."""
    sims, steps_plus_1 = sim_matrix.shape
    steps = steps_plus_1 - 1
    times = np.arange(0, steps + 1) / steps_per_year
    df_list = []
    for i, t in enumerate(times):
        vals = sim_matrix[:, i]
        row = {
            "time_years": t,
            "p5": np.percentile(vals, 5),
            "p25": np.percentile(vals, 25),
            "median": np.percentile(vals, 50),
            "p75": np.percentile(vals, 75),
            "p95": np.percentile(vals, 95),
            "mean": np.mean(vals),
            "std": np.std(vals),
        }
        df_list.append(row)
    return pd.DataFrame(df_list)


def to_downloadable_csv(df, filename="data.csv"):
    csv = df.to_csv(index=False).encode()
    b64 = base64.b64encode(csv).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download CSV</a>'
    return href


# ---------------------------
# Sidebar - Inputs
# ---------------------------

st.sidebar.title("Inputs")
initial_amount = st.sidebar.number_input("Initial Investment (₹)", min_value=0.0, value=100000.0, step=1000.0, format="%.2f")
monthly_contribution = st.sidebar.number_input("Monthly Contribution (₹)", min_value=0.0, value=5000.0, step=500.0, format="%.2f")
investment_horizon_years = st.sidebar.slider("Investment Horizon (years)", min_value=1, max_value=40, value=10)
risk_profile = st.sidebar.selectbox("Risk Profile (template)", options=list(RISK_TEMPLATES.keys()))
customize_alloc = st.sidebar.checkbox("Customize allocations manually", value=False)
sims = st.sidebar.number_input("Monte Carlo simulations", min_value=100, max_value=5000, value=1000, step=100)
steps_per_year = st.sidebar.selectbox("Compounding frequency", options=[1, 4, 12], index=2,
                                      help="1=annual, 4=quarterly, 12=monthly")

st.sidebar.markdown("---")
st.sidebar.markdown("**Asset expected returns & volatilities (annual)**")
st.sidebar.write(pd.DataFrame(DEFAULT_ASSET_STATS, index=["Expected Return", "Volatility"]).T)

# ---------------------------
# Main UI
# ---------------------------

st.title("Asset Allocation Plan — with Risk & Monte Carlo Projection")
st.write("This app suggests an allocation based on risk profile and projects portfolio outcomes using Monte Carlo simulation.")

col1, col2 = st.columns([2, 1])

with col1:
    st.header("Suggested Allocation")
    template = RISK_TEMPLATES[risk_profile]
    template = normalize_allocations(template)

    if customize_alloc:
        st.info("Customize the allocations below (they will be normalized automatically).")
        user_alloc = {}
        # show all assets as sliders (pre-filled with template or zero)
        for asset in DEFAULT_ASSET_STATS.keys():
            default_val = float(template.get(asset, 0.0) * 100)
            v = st.slider(f"{asset} (%)", 0.0, 100.0, default_val, step=1.0)
            user_alloc[asset] = v / 100.0
        allocations = normalize_allocations(user_alloc)
    else:
        st.write(f"Using **{risk_profile}** template.")
        allocations = template

    alloc_df = pd.DataFrame.from_dict(allocations, orient="index", columns=["allocation_fraction"])
    alloc_df.index.name = "Asset"
    alloc_df["allocation_pct"] = (alloc_df["allocation_fraction"] * 100).round(2)
    alloc_df = alloc_df[alloc_df["allocation_fraction"] > 0].sort_values("allocation_fraction", ascending=False)
    st.table(alloc_df[["allocation_pct"]])

    st.markdown("**Portfolio stats (naive, 0-correlation assumption)**")
    mu, sigma = build_portfolio_stats(allocations)
    st.write(f"Expected annual return (μ): **{mu:.2%}**")
    st.write(f"Estimated annual volatility (σ): **{sigma:.2%}**")

with col2:
    st.header("Quick scenario")
    st.write("Change inputs in the sidebar and hit `Run simulation`.")
    st.metric("Years", f"{investment_horizon_years}")
    st.metric("Simulations", f"{sims}")
    st.metric("Monthly contribution", f"₹{monthly_contribution:,.0f}")

run = st.button("Run simulation")

# ---------------------------
# Run simulation & results
# ---------------------------
if run:
    with st.spinner("Running Monte Carlo simulations..."):
        sim_matrix = monte_carlo_projection(
            initial_amount=initial_amount,
            monthly_contribution=monthly_contribution,
            years=investment_horizon_years,
            mu=mu,
            sigma=sigma,
            sims=int(sims),
            steps_per_year=int(steps_per_year),
            random_seed=42
        )

        summary_df = df_from_simulation(sim_matrix, steps_per_year=int(steps_per_year))

    st.success("Simulation complete.")

    # Plot the percentiles over time (yearly)
    st.subheader("Projected portfolio outcomes (percentiles over time)")
    # sample yearly rows (if monthly steps, we may pick end-of-year positions)
    years = summary_df["time_years"]
    fig = px.line(
        summary_df,
        x="time_years",
        y=["p5", "p25", "median", "p75", "p95"],
        labels={"time_years": "Years", "value": "Portfolio Value (₹)"},
        title="Portfolio value percentiles over time"
    )
    fig.update_layout(legend_title_text="Percentile")
    st.plotly_chart(fig, use_container_width=True)

    # Final-year distribution histogram & stats
    final_vals = sim_matrix[:, -1]
    st.subheader(f"Final value distribution after {investment_horizon_years} years")
    hist_fig = px.histogram(final_vals, nbins=60, labels={"value": "Final portfolio value (₹)"})
    st.plotly_chart(hist_fig, use_container_width=True)

    st.write("Summary statistics (final year):")
    stats = {
        "mean": np.mean(final_vals),
        "median": np.median(final_vals),
        "std": np.std(final_vals),
        "p5": np.percentile(final_vals, 5),
        "p25": np.percentile(final_vals, 25),
        "p75": np.percentile(final_vals, 75),
        "p95": np.percentile(final_vals, 95),
    }
    st.table(pd.Series(stats).to_frame("Value (₹)").applymap(lambda x: f"₹{x:,.0f}"))

    # Show a projection table (yearly)
    st.subheader("Yearly projection table (selected percentiles)")
    show_df = summary_df.copy()
    # format currency
    for col in ["p5", "p25", "median", "p75", "p95", "mean"]:
        show_df[col] = show_df[col].map(lambda x: f"₹{x:,.0f}")
    show_df["time_years"] = show_df["time_years"].map(lambda x: f"{x:.1f}")
    st.dataframe(show_df, height=300)

    # Download simulation as CSV (final-year percentiles + optionally whole sims)
    st.markdown("### Export")
    csv_summary = summary_df.copy()
    csv_summary.to_csv("simulation_summary.csv", index=False)
    st.markdown(to_downloadable_csv(csv_summary, filename="simulation_summary.csv"), unsafe_allow_html=True)

    # Optionally allow download of raw simulation matrix (warning about size)
    if st.checkbox("Include raw simulation paths in download (may be large)"):
        sims_df = pd.DataFrame(sim_matrix.T)
        sims_df["time_years"] = np.arange(0, sim_matrix.shape[1]) / steps_per_year
        # reorder columns to have time first
        cols = ["time_years"] + [c for c in sims_df.columns if c != "time_years"]
        sims_df = sims_df[cols]
        # stream as bytes
        buffer = io.StringIO()
        sims_df.to_csv(buffer, index=False)
        b64 = base64.b64encode(buffer.getvalue().encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="simulation_paths.csv">Download simulation paths CSV</a>'
        st.markdown(href, unsafe_allow_html=True)

# ---------------------------
# Footer / Notes
# ---------------------------
st.markdown("---")
st.markdown(
    """
    **Notes & assumptions**
    - This is an *illustrative* tool — not financial advice. It uses simplified assumptions:
      expected returns and volatilities are assumed constant, correlation between assets is ignored (a conservative simplification).
    - Monte Carlo simulation uses geometric Brownian motion style sampling (lognormal).
    - For production usage: incorporate realistic covariances, tax considerations, fees, and constraints.
    """
)
st.caption(f"Generated: {datetime.utcnow().isoformat()} UTC")
