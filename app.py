"""
app.py

WattWise AI: Agentic AI Powered Home Energy Management System
Built with Streamlit and IBM Watsonx.ai (ibm/granite-4-h-small)

This application enables households to monitor electricity consumption,
understand appliance-level energy usage and receive personalized recommendations
for reducing energy costs through an agentic AI advisor.

Key fixes applied (see CHANGELOG in README):
  - project_id now passed to ModelInference (required by ibm-watsonx-ai >= 1.1)
  - Response parsing handles both dict and string content shapes
  - Session state conversation flow fixed (no duplicate rendering)
  - User kWh/cost input form added with 20% savings target calculator
  - Logging added at every failure point for easy diagnosis
"""

import os
import json
import logging
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from energy_data import (
    generate_monthly_summary,
    generate_appliance_breakdown,
    generate_hourly_profile,
    ELECTRICITY_RATES,
)
from tools import TOOL_DEFINITIONS, execute_tool
from guardrails import (
    validate_input,
    sanitize_input,
    validate_output,
    check_output_safety,
    get_ethics_statement,
    get_data_disclaimer,
)

# ─── Environment Setup ─────────────────────────────────────────────────────────
# Credentials are loaded exclusively from the .env file (local dev) or from
# the host environment variables (production/CI). They are NEVER hardcoded.
# See .env.example for the full list of required variables.

load_dotenv()

IBM_API_KEY    = os.getenv("IBM_API_KEY")
IBM_REGION_URL = os.getenv("IBM_REGION_URL", "https://eu-de.ml.cloud.ibm.com/")
IBM_PROJECT_ID = os.getenv("IBM_PROJECT_ID")
LLM_MODEL_ID   = os.getenv("LLM_MODEL_ID", "ibm/granite-4-h-small")
MAX_TOKENS     = int(os.getenv("MAX_TOKENS", "2048"))
TEMPERATURE    = float(os.getenv("TEMPERATURE", "0.3"))

# DEBUG_MODE must be explicitly set to "true" in .env to enable debug output.
# Never enable debug mode in production — it can cause third-party libraries
# to echo authentication headers and internal service URLs to stdout.
_DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# ─── Secure Logging Configuration ─────────────────────────────────────────────
# Configure the application logger to write structured diagnostics at WARNING
# level in production. Debug level is intentionally not enabled by default
# because debug output from third-party libraries can echo authentication
# headers and tokens.

logging.basicConfig(
    level=logging.DEBUG if _DEBUG_MODE else logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("wattwise")

# Never log the API key value or any credential fragment.
_api_key_present     = bool(IBM_API_KEY)
_project_id_present  = bool(IBM_PROJECT_ID)
logger.warning(
    "WattWise AI starting. API key: %s | Project ID: %s",
    _api_key_present,
    _project_id_present,
)

# ─── Page Configuration ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="WattWise AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom Styling ────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #57606a;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f7f8fa;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a1a2e;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #57606a;
    }
    .tip-card {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 0.75rem 1rem;
        border-radius: 0 6px 6px 0;
        margin-bottom: 0.5rem;
    }
    .tip-high {
        border-left-color: #ef4444;
        background: #fff5f5;
    }
    .tip-medium {
        border-left-color: #f59e0b;
        background: #fffbeb;
    }
    .disclaimer-box {
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        font-size: 0.85rem;
        color: #1e40af;
        margin-bottom: 1rem;
    }
    .savings-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .stTextInput > div > div > input {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─── Watsonx.ai Client ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Connecting to IBM Watsonx.ai...")
def get_watsonx_model():
    """
    Initialize and cache the IBM Watsonx.ai model client.

    FIX: project_id is now passed to ModelInference. This parameter became
    required in ibm-watsonx-ai >= 1.1.x. Without it the SDK raises
    MissingValue or returns a 400 Bad Request, causing the agent loop to
    silently fall through to demo mode on every query.

    Returns the ModelInference instance on success, or None on failure /
    missing credentials (triggers demo mode).
    """
    if not IBM_API_KEY:
        logger.warning("IBM_API_KEY not set — running in demo mode.")
        return None

    if not IBM_PROJECT_ID:
        logger.warning("IBM_PROJECT_ID not set — running in demo mode.")
        return None

    try:
        # Import here so a missing package produces a clear ImportError rather
        # than crashing the whole module at startup.
        from ibm_watsonx_ai import APIClient, Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference

        credentials = Credentials(
            url=IBM_REGION_URL,
            api_key=IBM_API_KEY,
        )
        client = APIClient(credentials)

        model = ModelInference(
            model_id=LLM_MODEL_ID,
            api_client=client,
            project_id=IBM_PROJECT_ID,       # ← REQUIRED; was missing before
            params={
                "max_new_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "decoding_method": "greedy",
                "stop_sequences": ["<|endoftext|>"],
            },
        )
        logger.warning("Watsonx.ai client initialised successfully.")
        return model

    except ImportError:
        logger.error("ibm-watsonx-ai package not installed. Run: pip install ibm-watsonx-ai")
        st.error(
            "The IBM Watsonx.ai package is not installed. "
            "Run `pip install ibm-watsonx-ai` and restart the application."
        )
        return None

    except Exception as exc:
        # Log the exception type server-side only. Never surface raw exception
        # text to the browser — it can include auth headers or internal URLs.
        logger.error("Watsonx.ai connection failed: %s", type(exc).__name__)
        st.error(
            "Unable to connect to the AI service. "
            "Please verify your credentials and regional endpoint configuration."
        )
        return None


# ─── Response Parsing Helper ───────────────────────────────────────────────────

def _extract_text(message: dict) -> str:
    """
    Safely extract text content from a Watsonx.ai chat message dict.

    FIX: Different versions of ibm-watsonx-ai return 'content' as either
    a plain string or as a list of dicts [{"type": "text", "text": "..."}].
    This helper handles both shapes so the agent loop never returns empty.
    """
    content = message.get("content", "")

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return " ".join(p for p in parts if p).strip()

    return ""


# ─── Agentic Loop ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are WattWise AI, an expert home energy management advisor powered by IBM Watsonx.ai.
Your role is to help households understand their electricity consumption, identify inefficiencies and provide personalized actionable recommendations to reduce energy costs.

You have access to the following tools to retrieve real household energy data:
- get_monthly_consumption: retrieves monthly kWh and cost history
- get_appliance_breakdown: shows per-appliance energy usage for a given month
- get_hourly_usage_profile: returns the 24-hour load profile with peak/off-peak rates
- get_savings_recommendations: provides prioritized energy saving tips
- detect_consumption_anomalies: identifies unusual consumption months
- calculate_appliance_cost: estimates monthly cost for a specific appliance
- get_peak_offpeak_analysis: analyzes savings potential from load shifting

Always use the available tools to gather data before giving recommendations. Be specific, cite numbers where relevant and explain your reasoning clearly. When asked how to reduce a bill by 20%, calculate the exact kWh and dollar target from the user's figures, then provide ranked strategies that together reach that target. Communicate in a friendly professional tone. Never fabricate data."""


def run_agent(user_message: str, chat_history: list, model) -> str:
    """
    Execute the agentic reasoning loop.

    The model may call tools zero or more times before producing a final
    answer. Loops are capped at 8 iterations to prevent runaway execution.

    FIX: Added _extract_text() for robust content parsing.
    FIX: Logs each iteration for easy diagnosis when responses hang.
    FIX: finish_reason "stop" with empty content now triggers a retry rather
         than returning an empty string.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Include recent chat history (last 6 exchanges) for context
    for turn in chat_history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({"role": "user", "content": user_message})

    max_iterations = 8
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        logger.warning("Agent iteration %d/%d", iteration, max_iterations)

        try:
            response = model.chat(
                messages=messages,
                tools=TOOL_DEFINITIONS,
                tool_choice="auto",
            )
            logger.warning("model.chat() succeeded on iteration %d", iteration)
        except Exception as exc:
            # Fallback: retry without tool_choice for older SDK versions
            logger.warning(
                "model.chat(tool_choice) failed (%s) — retrying without tool_choice",
                type(exc).__name__,
            )
            try:
                response = model.chat(
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                )
                logger.warning("Fallback model.chat() succeeded on iteration %d", iteration)
            except Exception as inner_exc:
                logger.error(
                    "Agent fallback call also failed on iteration %d: %s",
                    iteration,
                    type(inner_exc).__name__,
                )
                return (
                    "I encountered an error while processing your request. "
                    "Please try again or rephrase your question."
                )

        # ── Parse response ─────────────────────────────────────────────────
        # Handle both dict response (ibm_watsonx_ai SDK) and plain-object responses.
        if isinstance(response, dict):
            choices        = response.get("choices", [{}])
            choice         = choices[0] if choices else {}
            finish_reason  = choice.get("finish_reason", "stop")
            assistant_msg  = choice.get("message", {})
        else:
            # Some SDK versions return an object with attributes
            try:
                choices       = response.choices
                choice        = choices[0] if choices else None
                finish_reason = getattr(choice, "finish_reason", "stop") if choice else "stop"
                assistant_msg = getattr(choice, "message", {}) if choice else {}
                # Convert to dict if it's an object
                if not isinstance(assistant_msg, dict):
                    assistant_msg = {
                        "content":    getattr(assistant_msg, "content", ""),
                        "tool_calls": getattr(assistant_msg, "tool_calls", None),
                    }
            except Exception as parse_exc:
                logger.error("Response parsing failed: %s", type(parse_exc).__name__)
                return "I encountered a response parsing error. Please try again."

        logger.warning(
            "Iteration %d: finish_reason=%s tool_calls=%s",
            iteration,
            finish_reason,
            bool(assistant_msg.get("tool_calls")),
        )

        # ── Tool calls ────────────────────────────────────────────────────
        if finish_reason == "tool_calls" and assistant_msg.get("tool_calls"):
            messages.append({
                "role":       "assistant",
                "content":    _extract_text(assistant_msg),
                "tool_calls": assistant_msg["tool_calls"],
            })

            for tool_call in assistant_msg["tool_calls"]:
                tool_name = tool_call["function"]["name"]
                try:
                    tool_args = json.loads(tool_call["function"].get("arguments", "{}"))
                except (json.JSONDecodeError, KeyError):
                    tool_args = {}

                logger.warning("Executing tool: %s", tool_name)
                tool_result = execute_tool(tool_name, tool_args)
                logger.warning("Tool %s returned %d chars", tool_name, len(tool_result))

                messages.append({
                    "role":        "tool",
                    "tool_call_id": tool_call.get("id", ""),
                    "content":     tool_result,
                })

            continue   # Let the model process tool results

        # ── Final text response ───────────────────────────────────────────
        final_text = _extract_text(assistant_msg)

        if not final_text:
            logger.warning("Empty content on iteration %d — continuing loop", iteration)
            # If the model gave no content and no tool calls, nudge it once
            if iteration < max_iterations:
                messages.append({
                    "role":    "user",
                    "content": "Please provide your answer based on the data retrieved.",
                })
                continue
            final_text = (
                "I was unable to generate a response. "
                "Please try rephrasing your question."
            )

        logger.warning("Agent returning response (%d chars)", len(final_text))
        return final_text

    return "I reached the analysis limit for this query. Please try asking a more specific question."


# ─── Visualization Helpers ─────────────────────────────────────────────────────

def render_monthly_chart(df: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["Month"],
        y=df["Total_kWh"],
        name="Consumption (kWh)",
        marker_color="#3b82f6",
        yaxis="y1",
    ))
    fig.add_trace(go.Scatter(
        x=df["Month"],
        y=df["Estimated_Cost_USD"],
        name="Cost (USD)",
        mode="lines+markers",
        line=dict(color="#ef4444", width=2),
        marker=dict(size=6),
        yaxis="y2",
    ))
    fig.update_layout(
        title="Monthly Electricity Consumption and Cost",
        xaxis_title="Month",
        yaxis=dict(title="Consumption (kWh)", side="left"),
        yaxis2=dict(title="Estimated Cost (USD)", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99),
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_appliance_pie(df: pd.DataFrame):
    fig = px.pie(
        df,
        names="Appliance",
        values="Monthly_kWh",
        title="Appliance Energy Share (Current Month)",
        hole=0.42,
        color_discrete_sequence=px.colors.qualitative.Set3,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_hourly_chart(df: pd.DataFrame):
    colors = ["#3b82f6" if p else "#22c55e" for p in df["Is_Peak"]]
    fig = go.Figure(go.Bar(
        x=df["Hour"],
        y=df["Load_kW"],
        marker_color=colors,
        name="Load (kW)",
    ))
    fig.update_layout(
        title="24-Hour Average Load Profile (Blue = Peak | Green = Off-Peak)",
        xaxis_title="Hour of Day",
        yaxis_title="Load (kW)",
        height=320,
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_savings_breakdown_chart(categories: list, amounts: list):
    """Bar chart showing projected savings split by category."""
    fig = go.Figure(go.Bar(
        x=categories,
        y=amounts,
        marker_color=["#22c55e", "#3b82f6", "#f59e0b", "#a855f7", "#ef4444"],
        text=[f"${v:.0f}" for v in amounts],
        textposition="outside",
    ))
    fig.update_layout(
        title="Projected Monthly Savings by Strategy",
        xaxis_title="Strategy",
        yaxis_title="Est. Monthly Savings (USD)",
        height=320,
        margin=dict(l=20, r=20, t=50, b=60),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        yaxis=dict(rangemode="tozero"),
    )
    st.plotly_chart(fig, use_container_width=True)


# ─── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚡ WattWise AI")
        st.markdown("*Intelligent Home Energy Advisor*")
        st.divider()

        st.markdown("### Navigation")
        page = st.radio(
            "Select view",
            ["Dashboard", "AI Energy Advisor", "Appliance Analysis", "Savings Planner"],
            label_visibility="collapsed",
        )
        st.divider()

        st.markdown("### AI Ethics")
        st.markdown(
            f"<small style='color:#57606a'>{get_ethics_statement()}</small>",
            unsafe_allow_html=True,
        )
        st.divider()

        st.markdown("### System Status")
        model = get_watsonx_model()
        if model:
            st.success("Watsonx.ai Connected")
        else:
            st.warning("Watsonx.ai Offline (Demo Mode)")

        # Show only the short model name — never the full env var or region URL
        short_model = LLM_MODEL_ID.split("/")[-1] if "/" in LLM_MODEL_ID else LLM_MODEL_ID
        st.caption(f"Model: `{short_model}`")

    return page


# ─── Page: Dashboard ───────────────────────────────────────────────────────────

def page_dashboard():
    st.markdown('<div class="main-header">⚡ WattWise AI Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Monitor your household electricity consumption at a glance</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="disclaimer-box">📋 <strong>Data Notice:</strong> {get_data_disclaimer()}</div>',
        unsafe_allow_html=True,
    )

    monthly_df   = generate_monthly_summary(12)
    appliance_df = generate_appliance_breakdown(0)
    hourly_df    = generate_hourly_profile()

    # KPI metrics row
    current      = monthly_df.iloc[-1]
    previous     = monthly_df.iloc[-2]
    kwh_delta    = current["Total_kWh"] - previous["Total_kWh"]
    cost_delta   = current["Estimated_Cost_USD"] - previous["Estimated_Cost_USD"]
    top_appliance = appliance_df.iloc[0]["Appliance"]
    top_pct       = appliance_df.iloc[0]["Percentage"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Current Month (kWh)",
            value=f"{current['Total_kWh']:,.0f}",
            delta=f"{kwh_delta:+.0f} vs last month",
            delta_color="inverse",
        )
    with col2:
        st.metric(
            label="Estimated Bill (USD)",
            value=f"${current['Estimated_Cost_USD']:,.2f}",
            delta=f"${cost_delta:+.2f} vs last month",
            delta_color="inverse",
        )
    with col3:
        st.metric(
            label="12-Month Average (kWh)",
            value=f"{monthly_df['Total_kWh'].mean():,.0f}",
        )
    with col4:
        st.metric(
            label="Top Energy Consumer",
            value=top_appliance.split()[0],
            delta=f"{top_pct}% of total usage",
            delta_color="off",
        )

    st.divider()

    col_left, col_right = st.columns([3, 2])
    with col_left:
        render_monthly_chart(monthly_df)
    with col_right:
        render_appliance_pie(appliance_df)

    st.divider()
    render_hourly_chart(hourly_df)

    st.divider()
    st.markdown("#### Top 5 Energy Consuming Appliances")
    display_df = appliance_df.head(5)[["Appliance", "Monthly_kWh", "Monthly_Cost_USD", "Percentage"]].copy()
    display_df.columns = ["Appliance", "Monthly kWh", "Monthly Cost (USD)", "% of Total"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ─── Page: AI Energy Advisor ───────────────────────────────────────────────────

def page_ai_advisor():
    st.markdown('<div class="main-header">🤖 AI Energy Advisor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Enter your electricity usage and ask how to cut your bill by 20%</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-box">
        ⚠️ <strong>AI Limitation Notice:</strong> WattWise AI provides estimates and recommendations
        based on typical consumption patterns. Responses are advisory only and should not replace
        professional energy audits or utility provider guidance. Always verify recommendations
        against your actual utility bills and local electricity tariffs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── User Consumption Input ─────────────────────────────────────────────
    with st.expander("📊 Enter Your Current Monthly Electricity Data", expanded=True):
        inp_col1, inp_col2, inp_col3 = st.columns(3)
        with inp_col1:
            user_kwh = st.number_input(
                "Monthly consumption (kWh)",
                min_value=50.0,
                max_value=10000.0,
                value=float(st.session_state.get("user_kwh", 900.0)),
                step=10.0,
                help="Check your electricity bill for last month's kWh total.",
            )
        with inp_col2:
            user_cost = st.number_input(
                "Monthly electricity cost ($)",
                min_value=5.0,
                max_value=5000.0,
                value=float(st.session_state.get("user_cost", 220.0)),
                step=5.0,
                help="Total amount billed last month.",
            )
        with inp_col3:
            target_pct = st.slider(
                "Reduction target (%)",
                min_value=5,
                max_value=40,
                value=int(st.session_state.get("target_pct", 20)),
                step=5,
                help="20% is a realistic one-year goal for most households.",
            )

        # Store in session so the AI prompt can reference them
        st.session_state.user_kwh   = user_kwh
        st.session_state.user_cost  = user_cost
        st.session_state.target_pct = target_pct

        # ── 20% Savings Target Calculator ─────────────────────────────────
        target_kwh    = user_kwh  * (target_pct / 100)
        target_saving = user_cost * (target_pct / 100)
        blended_rate  = user_cost / user_kwh if user_kwh else 0.22

        st.markdown(
            f"""
            <div class="savings-box">
            <strong>🎯 Your {target_pct}% Reduction Target</strong><br>
            Reduce consumption by <strong>{target_kwh:,.0f} kWh/month</strong>
            → save approximately <strong>${target_saving:,.2f}/month
            (${target_saving * 12:,.0f}/year)</strong>
            at your blended rate of <strong>${blended_rate:.3f}/kWh</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ── Savings Breakdown Visual ───────────────────────────────────────
        # Distribute the target saving across five strategy categories
        # using industry-average share weights. These are illustrative;
        # the AI advisor provides personalised detail.
        strategy_shares = {
            "HVAC optimisation":    0.35,
            "Load shifting":        0.25,
            "Appliance upgrades":   0.20,
            "Lighting & standby":   0.12,
            "Renewable / solar":    0.08,
        }
        cats    = list(strategy_shares.keys())
        amounts = [target_saving * w for w in strategy_shares.values()]
        render_savings_breakdown_chart(cats, amounts)

    # ── Chat Interface ─────────────────────────────────────────────────────
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Suggested starter questions
    st.markdown("**Quick questions to get started:**")
    starter_cols = st.columns(3)
    starters = [
        f"How do I reduce my electricity bill by {st.session_state.get('target_pct', 20)}%?",
        "Which appliances cost me the most each month?",
        "When is the best time to run my washing machine?",
        "Why did my electricity bill spike this month?",
        "What would I save by switching all lights to LED?",
        "Analyze my consumption patterns over the past year.",
    ]
    for i, starter in enumerate(starters):
        col = starter_cols[i % 3]
        with col:
            if st.button(starter, key=f"starter_{i}", use_container_width=True):
                st.session_state.pending_question = starter

    st.divider()

    # Render existing chat history
    for turn in st.session_state.chat_history:
        role   = turn["role"]
        avatar = "⚡" if role == "assistant" else None
        with st.chat_message(role, avatar=avatar):
            st.markdown(turn["content"])

    # Collect new input — either typed or from a starter button
    user_input = st.chat_input("Ask WattWise AI about your energy usage...")

    # Starter button press is handled on the NEXT rerun via session state
    if "pending_question" in st.session_state:
        user_input = st.session_state.pop("pending_question")

    if user_input:
        # ── Input guardrail ────────────────────────────────────────────────
        is_valid, reason = validate_input(user_input)
        if not is_valid:
            with st.chat_message("assistant", avatar="⚡"):
                st.warning(reason)
            st.stop()

        clean_input = sanitize_input(user_input)

        # Enrich the query with the user's actual figures so the AI can cite them
        kwh  = st.session_state.get("user_kwh", 900)
        cost = st.session_state.get("user_cost", 220)
        tpct = st.session_state.get("target_pct", 20)
        enriched = (
            f"{clean_input}\n\n"
            f"[Context: user's monthly consumption = {kwh:.0f} kWh, "
            f"monthly bill = ${cost:.2f}, reduction target = {tpct}%]"
        )

        # Render user bubble and persist
        with st.chat_message("user"):
            st.markdown(clean_input)
        st.session_state.chat_history.append({"role": "user", "content": clean_input})

        # Render assistant response
        with st.chat_message("assistant", avatar="⚡"):
            with st.spinner("WattWise AI is analyzing your energy data..."):
                model = get_watsonx_model()

                if model:
                    logger.warning("Sending query to Watsonx.ai agent")
                    response = run_agent(
                        enriched,
                        st.session_state.chat_history[:-1],
                        model,
                    )
                else:
                    logger.warning("No model available — using demo response")
                    response = _demo_response(clean_input, kwh, cost, tpct)

                # Output guardrails
                is_safe, safety_msg = check_output_safety(response)
                if not is_safe:
                    logger.warning("Output safety check failed: %s", safety_msg)
                    response = safety_msg

                response, _ = validate_output(response)

            st.markdown(response)

        st.session_state.chat_history.append({"role": "assistant", "content": response})

    if st.session_state.chat_history:
        if st.button("🗑 Clear conversation", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()


# ─── Demo Mode Response ────────────────────────────────────────────────────────

def _demo_response(query: str, kwh: float = 900, cost: float = 220, target_pct: int = 20) -> str:
    """
    Return a structured demo response when Watsonx.ai is unavailable.
    Uses the user's actual kWh/cost figures so responses are personalised
    even without a live API connection.
    """
    q         = query.lower()
    target_save = cost * (target_pct / 100)
    target_kwh  = kwh  * (target_pct / 100)
    blended     = cost / kwh if kwh else 0.22

    if any(w in q for w in ["20%", "reduce", "cut", "lower", "save", str(target_pct)]):
        return (
            f"**How to Reduce Your Bill by {target_pct}%**\n\n"
            f"Your current baseline: **{kwh:,.0f} kWh/month → ${cost:,.2f}/month**\n"
            f"Target: save **{target_kwh:,.0f} kWh** → **${target_save:,.2f}/month "
            f"(${target_save * 12:,.0f}/year)**\n\n"
            "Here are five ranked strategies to reach your target:\n\n"
            f"| # | Strategy | Est. Monthly Saving | kWh Saved |\n"
            f"|---|---|---|---|\n"
            f"| 1 | HVAC thermostat setback 2 °F + schedule | ${target_save * 0.35:,.2f} | {target_kwh * 0.35:,.0f} kWh |\n"
            f"| 2 | Shift dryer/washer/dishwasher to off-peak | ${target_save * 0.25:,.2f} | {target_kwh * 0.25:,.0f} kWh |\n"
            f"| 3 | Replace top 3 appliances with Energy Star | ${target_save * 0.20:,.2f} | {target_kwh * 0.20:,.0f} kWh |\n"
            f"| 4 | Switch all lighting to LED + smart strips | ${target_save * 0.12:,.2f} | {target_kwh * 0.12:,.0f} kWh |\n"
            f"| 5 | Rooftop solar (3 kW system offset) | ${target_save * 0.08:,.2f} | {target_kwh * 0.08:,.0f} kWh |\n\n"
            f"Combined total: **${target_save:,.2f}/month** — exactly your {target_pct}% goal.\n\n"
            "_Switch to a live IBM Watsonx.ai connection for a full agentic analysis "
            "with anomaly detection and time-of-use optimisation._"
        )

    if any(w in q for w in ["spike", "increase", "higher", "why"]):
        return (
            "**Bill Spike Analysis**\n\n"
            f"Your current rate: ${blended:.3f}/kWh (blended).\n\n"
            "Most common causes of unexpected bill increases:\n\n"
            "1. **Air Conditioner** (≈28% of load) — summer months add 40–45% to AC usage.\n"
            "2. **Electric Water Heater** (≈18%) — increased occupancy raises this sharply.\n"
            "3. **Rate tier shift** — same kWh at peak pricing costs 133% more than off-peak.\n\n"
            "**Recommendation:** Compare the same calendar month year-over-year. "
            "Similar kWh but higher cost → rate change. Higher kWh → behavioral change."
        )

    if any(w in q for w in ["expensive", "cost", "most", "top", "appliance"]):
        return (
            "**Top Energy Consumers**\n\n"
            f"Estimated breakdown at your usage of {kwh:,.0f} kWh/month:\n\n"
            "| Appliance | % of bill | Est. monthly cost |\n"
            "|---|---|---|\n"
            "| Clothes Dryer | 18% | ${:.2f} |\n"
            "| Electric Water Heater | 15% | ${:.2f} |\n"
            "| Air Conditioner | 14% | ${:.2f} |\n"
            "| Refrigerator | 8% | ${:.2f} |\n"
            "| Lighting (all) | 7% | ${:.2f} |\n\n"
            "These five account for over 60% of your electricity bill."
        ).format(cost * 0.18, cost * 0.15, cost * 0.14, cost * 0.08, cost * 0.07)

    if any(w in q for w in ["time", "when", "schedule", "best time", "off-peak", "off peak"]):
        return (
            "**Optimal Appliance Scheduling**\n\n"
            "Your utility offers three rate tiers:\n\n"
            "- **Peak:** $0.28/kWh · 7 AM – 11 PM weekdays\n"
            "- **Off-Peak:** $0.12/kWh · 11 PM – 7 AM and all weekends\n"
            "- **Super Off-Peak:** $0.08/kWh · midnight – 6 AM weekends\n\n"
            "**Best scheduling windows:**\n"
            "- Washer + dryer → after 11 PM any night, or any time weekends\n"
            "- Dishwasher → delay-start at midnight\n"
            "- EV charging → 12 AM–6 AM for super off-peak rate\n"
            "- Pool pump → 1 AM–6 AM on weekends\n\n"
            f"Shifting these loads could save **${cost * 0.12:,.2f}/month** at your bill level."
        )

    # Default general summary
    return (
        f"**WattWise AI Energy Summary**\n\n"
        f"Your household is currently consuming **{kwh:,.0f} kWh/month** "
        f"(estimated bill: **${cost:,.2f}/month**).\n\n"
        f"**To hit your {target_pct}% reduction target (save ${target_save:,.2f}/month):**\n\n"
        f"1. Shift dryer, washer and dishwasher to off-peak → up to **${cost * 0.08:,.2f}/month**\n"
        f"2. Thermostat setback 2 °F + smart schedule → up to **${cost * 0.07:,.2f}/month**\n"
        f"3. Replace top lighting with LED → up to **${cost * 0.05:,.2f}/month**\n"
        f"4. Water heater to 120 °F + off-peak timer → up to **${cost * 0.04:,.2f}/month**\n\n"
        f"Total potential savings: **${(cost * 0.08 + cost * 0.07 + cost * 0.05 + cost * 0.04) * 12:,.0f}/year**\n\n"
        "Would you like me to analyze a specific appliance or strategy in more detail?"
    )


# ─── Page: Appliance Analysis ──────────────────────────────────────────────────

def page_appliance_analysis():
    st.markdown('<div class="main-header">🔌 Appliance Energy Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Understand the energy footprint of each appliance in your home</div>',
        unsafe_allow_html=True,
    )

    col1, _col2 = st.columns([1, 2])
    with col1:
        month_choice = st.selectbox(
            "Select month to analyze",
            options=[0, 1, 2, 3],
            format_func=lambda x: ["Current Month", "Last Month", "2 Months Ago", "3 Months Ago"][x],
        )

    appliance_df = generate_appliance_breakdown(month_choice)
    total_kwh    = appliance_df["Monthly_kWh"].sum()
    total_cost   = appliance_df["Monthly_Cost_USD"].sum()

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Total Consumption", f"{total_kwh:,.0f} kWh")
    with col_b:
        st.metric("Estimated Cost", f"${total_cost:,.2f}")
    with col_c:
        st.metric("Appliances Tracked", f"{len(appliance_df)}")

    st.divider()

    col_chart, col_table = st.columns([2, 3])
    with col_chart:
        render_appliance_pie(appliance_df)
    with col_table:
        st.markdown("#### Appliance Breakdown")
        display_df = appliance_df[
            ["Appliance", "Power_W", "Daily_Hours", "Monthly_kWh", "Monthly_Cost_USD", "Percentage"]
        ].copy()
        display_df.columns = ["Appliance", "Power (W)", "Daily Hours", "Monthly kWh", "Cost (USD)", "% Share"]
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=400)

    st.divider()
    st.markdown("#### Cost Estimator")
    st.markdown("Calculate the monthly cost of running any appliance at a custom schedule.")

    from energy_data import APPLIANCE_POWER_RATINGS

    est_col1, est_col2, est_col3 = st.columns(3)
    with est_col1:
        selected_appliance = st.selectbox("Appliance", list(APPLIANCE_POWER_RATINGS.keys()))
    with est_col2:
        custom_hours = st.number_input("Daily usage hours", min_value=0.1, max_value=24.0, value=2.0, step=0.5)
    with est_col3:
        rate_choice = st.selectbox("Electricity rate", ["Blended", "Peak ($0.28)", "Off-Peak ($0.12)"])

    watts       = APPLIANCE_POWER_RATINGS[selected_appliance]
    daily_kwh   = watts * custom_hours / 1000
    monthly_kwh = daily_kwh * 30

    if rate_choice == "Peak ($0.28)":
        rate = ELECTRICITY_RATES["peak"]
    elif rate_choice == "Off-Peak ($0.12)":
        rate = ELECTRICITY_RATES["off_peak"]
    else:
        rate = ELECTRICITY_RATES["peak"] * 0.68 + ELECTRICITY_RATES["off_peak"] * 0.32

    monthly_cost = monthly_kwh * rate

    res_col1, res_col2, res_col3 = st.columns(3)
    with res_col1:
        st.metric("Daily Consumption",   f"{daily_kwh:.3f} kWh")
    with res_col2:
        st.metric("Monthly Consumption", f"{monthly_kwh:.1f} kWh")
    with res_col3:
        st.metric("Monthly Estimated Cost", f"${monthly_cost:.2f}")


# ─── Page: Savings Planner ─────────────────────────────────────────────────────

def page_savings_planner():
    st.markdown('<div class="main-header">💡 Savings Planner</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Prioritized actions to reduce your electricity costs</div>',
        unsafe_allow_html=True,
    )

    from energy_data import get_efficiency_tips, detect_anomalies

    # Anomaly detection
    monthly_df = generate_monthly_summary(12)
    anomalies  = detect_anomalies(monthly_df)

    if anomalies:
        st.markdown("#### ⚠️ Unusual Consumption Detected")
        for anomaly in anomalies:
            icon = "📈" if anomaly["direction"] == "higher" else "📉"
            st.warning(
                f"{icon} **{anomaly['month']}:** {anomaly['kwh']:,.0f} kWh — "
                f"{anomaly['direction']} than your seasonal average. "
                "This may indicate appliance inefficiency, a behavior change or a billing issue."
            )
        st.divider()

    # Peak shifting analysis
    st.markdown("#### 🔄 Load Shifting Opportunity")
    shiftable_appliances = ["Clothes Dryer", "Washing Machine", "Dishwasher", "Electric Vehicle Charger"]
    appliance_df = generate_appliance_breakdown(0)
    shiftable_df = appliance_df[appliance_df["Appliance"].isin(shiftable_appliances)]

    shiftable_kwh = shiftable_df["Monthly_kWh"].sum()
    peak_cost     = shiftable_kwh * ELECTRICITY_RATES["peak"]
    offpeak_cost  = shiftable_kwh * ELECTRICITY_RATES["off_peak"]
    savings       = peak_cost - offpeak_cost

    shift_col1, shift_col2, shift_col3 = st.columns(3)
    with shift_col1:
        st.metric("Shiftable Load",          f"{shiftable_kwh:.0f} kWh/month")
    with shift_col2:
        st.metric("Current Peak Cost",        f"${peak_cost:.2f}/month")
    with shift_col3:
        st.metric("Potential Monthly Savings", f"${savings:.2f}",
                  delta=f"${savings * 12:.0f}/year")

    st.caption("Shiftable appliances: Clothes Dryer, Washing Machine, Dishwasher and EV Charger")
    st.divider()

    # Efficiency recommendations
    st.markdown("#### 🌱 Personalized Recommendations")

    priority_filter = st.radio(
        "Show recommendations by priority:",
        ["All", "High", "Medium", "Low"],
        horizontal=True,
    )

    tips = get_efficiency_tips()
    if priority_filter != "All":
        tips = [t for t in tips if t["priority"] == priority_filter]

    priority_colors = {"High": "tip-high", "Medium": "tip-medium", "Low": "tip-card"}

    for tip in tips:
        css_class = priority_colors.get(tip["priority"], "tip-card")
        st.markdown(
            f"""
            <div class="tip-card {css_class}">
                <strong>{tip['category']}</strong>
                <span style="float:right; font-size:0.8rem; color:#57606a;">
                    Priority: {tip['priority']} | Savings: {tip['potential_savings']}
                </span><br>
                {tip['tip']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### 📊 Annual Savings Projection")

    total_potential    = savings * 12
    all_tips_savings   = [80, 150, 60, 100, 120, 100, 30]
    total_tips_savings = sum(all_tips_savings)
    grand_total        = total_potential + total_tips_savings

    st.progress(
        min(int(total_potential / 20), 100),
        text=f"Load shifting alone: ${total_potential:.0f}/year",
    )

    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
        st.metric("Load Shifting Savings",    f"${total_potential:.0f}/year")
    with summary_col2:
        st.metric("Efficiency Upgrade Savings", f"${total_tips_savings}/year")
    with summary_col3:
        st.metric("Total Potential Savings",  f"${grand_total:.0f}/year")

    st.caption(
        "Estimates are based on industry benchmarks and typical household consumption profiles. "
        "Actual savings depend on your specific appliances, local electricity tariffs and usage habits."
    )


# ─── Main Entry Point ──────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if page == "Dashboard":
        page_dashboard()
    elif page == "AI Energy Advisor":
        page_ai_advisor()
    elif page == "Appliance Analysis":
        page_appliance_analysis()
    elif page == "Savings Planner":
        page_savings_planner()


if __name__ == "__main__":
    main()
