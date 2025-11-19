import os
import math
import json

import streamlit as st
import pandas as pd
from openai import OpenAI

# ---------- CONFIG ---------- #

st.set_page_config(
    page_title="Budget Optimization Simulator",
    layout="wide"
)

# Try to get API key from env or Streamlit secrets
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    try:
        OPENAI_API_KEY = st.secrets["OPENAI_API_KEY"]
    except Exception:
        OPENAI_API_KEY = None

client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

CHANNEL_PARAMS = {
    "Google": {
        "cpc": 1.50,
        "ctr": 0.03,   # 3%
        "cvr": 0.04,   # 4%
        "strength": {"Awareness": 0.6, "Traffic": 1.0, "Conversions": 1.0},
    },
    "Meta": {
        "cpc": 1.20,
        "ctr": 0.025,  # 2.5%
        "cvr": 0.035,  # 3.5%
        "strength": {"Awareness": 0.8, "Traffic": 0.9, "Conversions": 0.85},
    },
    "TikTok": {
        "cpc": 0.80,
        "ctr": 0.018,  # 1.8%
        "cvr": 0.025,  # 2.5%
        "strength": {"Awareness": 0.9, "Traffic": 0.8, "Conversions": 0.6},
    },
    "Display": {
        "cpc": 0.50,
        "ctr": 0.007,  # 0.7%
        "cvr": 0.01,   # 1%
        "strength": {"Awareness": 1.0, "Traffic": 0.5, "Conversions": 0.3},
    },
}


# ---------- MODELING HELPERS ---------- #

def compute_weights(goal, channels):
    strengths = []
    for ch in channels:
        strength = CHANNEL_PARAMS[ch]["strength"][goal]
        strengths.append(strength)
    total = sum(strengths)
    # Avoid divide by zero
    if total == 0:
        return [1.0 / len(channels)] * len(channels)
    return [s / total for s in strengths]


def simulate_allocation(budget, goal, channels):
    """
    Returns a DataFrame with per-channel metrics and total row.
    """
    if not channels:
        return pd.DataFrame()

    weights = compute_weights(goal, channels)

    data_rows = []
    total_impressions = 0
    total_clicks = 0
    total_conversions = 0

    for ch, w in zip(channels, weights):
        params = CHANNEL_PARAMS[ch]
        ch_budget = budget * w

        cpc = params["cpc"]
        ctr = params["ctr"]
        cvr = params["cvr"]

        clicks = ch_budget / cpc if cpc > 0 else 0
        impressions = clicks / ctr if ctr > 0 else 0
        conversions = clicks * cvr

        cpa = (ch_budget / conversions) if conversions > 0 else None

        total_impressions += impressions
        total_clicks += clicks
        total_conversions += conversions

        data_rows.append({
            "Channel": ch,
            "Budget ($)": ch_budget,
            "Weight (%)": w * 100,
            "Impressions": impressions,
            "Clicks": clicks,
            "Conversions": conversions,
            "CPC ($)": cpc,
            "CPA ($)": cpa,
        })

    df = pd.DataFrame(data_rows)

    # Add totals row
    total_row = {
        "Channel": "Total",
        "Budget ($)": budget,
        "Weight (%)": 100.0,
        "Impressions": total_impressions,
        "Clicks": total_clicks,
        "Conversions": total_conversions,
        "CPC ($)": budget / total_clicks if total_clicks > 0 else None,
        "CPA ($)": budget / total_conversions if total_conversions > 0 else None,
    }

    df = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)
    return df


def format_metric(value, decimals=0):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    if decimals == 0:
        return f"{value:,.0f}"
    return f"{value:,.{decimals}f}"


def build_explanation_prompt(goal, industry, base_df, budget):
    channel_rows = base_df[base_df["Channel"] != "Total"].copy()
    channel_rows = channel_rows.sort_values("Weight (%)", ascending=False)
    totals = base_df[base_df["Channel"] == "Total"].iloc[0]

    channels_summary = []
    for _, row in channel_rows.iterrows():
        ch = row["Channel"]
        channels_summary.append(
            {
                "channel": ch,
                "weight_pct": round(row["Weight (%)"], 1),
                "budget": round(row["Budget ($)"], 2),
                "impressions": round(row["Impressions"], 0),
                "clicks": round(row["Clicks"], 0),
                "conversions": round(row["Conversions"], 0),
                "cpc": CHANNEL_PARAMS[ch]["cpc"],
                "ctr": CHANNEL_PARAMS[ch]["ctr"],
                "cvr": CHANNEL_PARAMS[ch]["cvr"],
            }
        )

    totals_summary = {
        "budget": round(budget, 2),
        "impressions": round(totals["Impressions"], 0),
        "clicks": round(totals["Clicks"], 0),
        "conversions": round(totals["Conversions"], 0),
    }

    prompt = {
        "goal": goal,
        "industry": industry,
        "channels": channels_summary,
        "totals": totals_summary,
    }

    return prompt


def get_fallback_explanation(goal, industry, base_df, budget):
    """
    Simple rule-based explanation if LLM is not available.
    """
    # Use only channel rows (exclude total)
    channel_rows = base_df[base_df["Channel"] != "Total"].copy()
    channel_rows = channel_rows.sort_values("Weight (%)", ascending=False)

    explanation_lines = []

    explanation_lines.append(
        f"For a **{goal.lower()}** objective in the **{industry}** category, "
        f"the model allocates your ${int(budget):,} budget across channels based on their relative strength "
        f"for that goal (expected CTR, CPC, and conversion efficiency)."
    )

    for _, row in channel_rows.iterrows():
        ch = row["Channel"]
        w = row["Weight (%)"]
        cps = CHANNEL_PARAMS[ch]
        line = (
            f"- **{ch}** gets **{w:.1f}%** because it's relatively strong on "
            f"{'reach and cheap impressions' if goal == 'Awareness' else ''}"
            f"{'high-intent traffic' if goal == 'Traffic' else ''}"
            f"{'efficient conversions' if goal == 'Conversions' else ''}. "
            f"Baseline assumptions: CPC around ${cps['cpc']:.2f}, CTR ~{cps['ctr']*100:.1f}%, "
            f"CVR ~{cps['cvr']*100:.1f}%."
        )
        explanation_lines.append(line)

    totals = base_df[base_df["Channel"] == "Total"].iloc[0]
    explanation_lines.append(
        f"\nOverall, this mix is expected to deliver roughly "
        f"**{format_metric(totals['Impressions'])} impressions**, "
        f"**{format_metric(totals['Clicks'])} clicks**, and "
        f"**{format_metric(totals['Conversions'])} conversions**."
    )

    explanation_lines.append(
        "You can adjust the budget or channel mix to see how the expected outcomes change, "
        "similar to a lightweight media mix simulator."
    )

    return "\n".join(explanation_lines)


def get_ai_explanation(goal, industry, base_df, budget):
    """
    Uses OpenAI if available; otherwise falls back to a rule-based explanation.
    """
    if base_df.empty:
        return "Add at least one channel to see a recommendation."

    # If no OpenAI client, use rule-based fallback
    if client is None:
        return get_fallback_explanation(goal, industry, base_df, budget)

    prompt_data = build_explanation_prompt(goal, industry, base_df, budget)

    system_msg = (
        "You are a senior media strategist explaining a digital media budget recommendation "
        "to a performance-minded advertiser. Be concise, structured, and non-technical. "
        "Explain why each channel got its share based on the objective, and summarize what "
        "results they can expect in plain language."
    )

    user_msg = (
        "Here is the campaign plan data in JSON format.\n\n"
        f"Goal: {goal}\n"
        f"Industry: {industry}\n\n"
        "Please explain:\n"
        "1) Why the budget split across channels makes sense for this goal.\n"
        "2) The tradeoffs between the top channels.\n"
        "3) What the advertiser can expect in terms of impressions, clicks, and conversions.\n"
        "4) One or two simple what-if suggestions (e.g., shifting budget between channels).\n\n"
        f"Plan data:\n{json.dumps(prompt_data, indent=2)}"
    )

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.6,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        # On any error, fall back to rule-based explanation
        return (
            "AI explanation is temporarily unavailable, so here is a basic rationale instead:\n\n"
            + get_fallback_explanation(goal, industry, base_df, budget)
        )


def simulate_scenario(budget, goal, channels, label):
    df = simulate_allocation(budget, goal, channels)
    if df.empty:
        return label, None, None, None
    total = df[df["Channel"] == "Total"].iloc[0]
    return (
        label,
        total["Impressions"],
        total["Clicks"],
        total["Conversions"],
    )


# ---------- UI ---------- #

st.title("Budget Optimization Simulator (AI-assisted)")
st.caption("Portfolio Project · Ads Budget Allocation · PM + Analytics Demo")

with st.sidebar:
    st.header("Campaign Inputs")

    monthly_budget = st.number_input(
        "Monthly budget ($)",
        min_value=100.0,
        max_value=1_000_000.0,
        value=50_000.0,
        step=1_000.0,
        help="Total media budget to allocate across channels."
    )

    goal = st.selectbox(
        "Primary objective",
        ["Awareness", "Traffic", "Conversions"]
    )

    channels = st.multiselect(
        "Channels to include",
        ["Google", "Meta", "TikTok", "Display"],
        default=["Google", "Meta", "TikTok", "Display"]
    )

    industry = st.text_input(
        "Industry or product category",
        value="Retail / eCommerce",
        help="Used for context in the AI explanation."
    )

    st.markdown("---")
    if OPENAI_API_KEY:
        st.success("✅ OpenAI key detected – AI explanations are enabled.")
    else:
        st.info("ℹ️ No OpenAI key found – using basic rule-based explanation.")

    st.markdown("Adjust inputs and watch the allocation + KPIs update in real time.")

if not channels:
    st.warning("Please select at least one channel from the sidebar to see the simulation.")
    st.stop()

# Base simulation
base_df = simulate_allocation(monthly_budget, goal, channels)

# Top-level metrics
total_row = base_df[base_df["Channel"] == "Total"].iloc[0]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Budget", f"${format_metric(total_row['Budget ($)'])}")
with col2:
    st.metric("Impressions", format_metric(total_row["Impressions"]))
with col3:
    st.metric("Clicks", format_metric(total_row["Clicks"]))
with col4:
    st.metric("Conversions", format_metric(total_row["Conversions"]))

st.markdown("### Recommended Channel Breakdown")

display_df = base_df.copy()
display_df["Budget ($)"] = display_df["Budget ($)"].apply(lambda x: float(f"{x:.2f}"))
display_df["Weight (%)"] = display_df["Weight (%)"].apply(lambda x: float(f"{x:.1f}"))
display_df["Impressions"] = display_df["Impressions"].apply(
    lambda x: float(f"{x:.0f}") if isinstance(x, (int, float)) else x
)
display_df["Clicks"] = display_df["Clicks"].apply(
    lambda x: float(f"{x:.0f}") if isinstance(x, (int, float)) else x
)
display_df["Conversions"] = display_df["Conversions"].apply(
    lambda x: float(f"{x:.0f}") if isinstance(x, (int, float)) else x
)
display_df["CPC ($)"] = display_df["CPC ($)"].apply(
    lambda x: float(f"{x:.2f}") if isinstance(x, (int, float)) else x
)
display_df["CPA ($)"] = display_df["CPA ($)"].apply(
    lambda x: float(f"{x:.2f}") if isinstance(x, (int, float)) else "-"
)

st.dataframe(display_df, use_container_width=True)

# ---------- Sensitivity Analysis ---------- #

st.markdown("### Sensitivity Analysis: What if Spend Changes?")

base_label, base_imp, base_clicks, base_convs = simulate_scenario(
    monthly_budget, goal, channels, "Base (100%)"
)
low_label, low_imp, low_clicks, low_convs = simulate_scenario(
    monthly_budget * 0.8, goal, channels, "Lower spend (-20%)"
)
high_label, high_imp, high_clicks, high_convs = simulate_scenario(
    monthly_budget * 1.1, goal, channels, "Higher spend (+10%)"
)

sens_rows = [
    {
        "Scenario": base_label,
        "Budget ($)": monthly_budget,
        "Impressions": base_imp,
        "Clicks": base_clicks,
        "Conversions": base_convs,
    },
    {
        "Scenario": low_label,
        "Budget ($)": monthly_budget * 0.8,
        "Impressions": low_imp,
        "Clicks": low_clicks,
        "Conversions": low_convs,
    },
    {
        "Scenario": high_label,
        "Budget ($)": monthly_budget * 1.1,
        "Impressions": high_imp,
        "Clicks": high_clicks,
        "Conversions": high_convs,
    },
]

sens_df = pd.DataFrame(sens_rows)
for col in ["Budget ($)", "Impressions", "Clicks", "Conversions"]:
    sens_df[col] = sens_df[col].apply(
        lambda x: float(f"{x:.0f}") if isinstance(x, (int, float)) else x
    )

st.dataframe(sens_df, use_container_width=True)

# ---------- AI Explanation ---------- #

st.markdown("### AI Strategy Rationale")

explanation = get_ai_explanation(goal, industry, base_df, monthly_budget)
st.markdown(explanation)
