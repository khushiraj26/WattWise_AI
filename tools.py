"""
tools.py

Agentic AI tool definitions for WattWise AI. Each tool represents a discrete
capability the AI agent can invoke to gather data, run analysis and generate
recommendations. Tools follow the function-calling pattern compatible with
IBM Watsonx.ai's tool use API.

New in this version:
  - calculate_20pct_reduction_plan: produces a ranked, personalised 20% bill
    reduction plan from the user's own kWh and cost figures
  - estimate_hvac_savings: quantifies HVAC-specific optimisation opportunities
  - Secure error handling — exception type logged server-side, generic message
    returned to the LLM to avoid leaking internal paths or SDK details
"""

import json
import logging
from datetime import datetime
from energy_data import (
    generate_monthly_summary,
    generate_appliance_breakdown,
    generate_hourly_profile,
    get_efficiency_tips,
    detect_anomalies,
    calculate_daily_kwh,
    ELECTRICITY_RATES,
    APPLIANCE_POWER_RATINGS,
    SEASONAL_MULTIPLIERS,
)

logger = logging.getLogger("wattwise")


# ─── Tool Definitions (schema for the LLM) ────────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_monthly_consumption",
            "description": (
                "Retrieve monthly electricity consumption summary for the household "
                "over the past N months. Returns total kWh and estimated cost per month."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "months": {
                        "type": "integer",
                        "description": "Number of past months to retrieve (1 to 24). Default is 12.",
                        "default": 12,
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_appliance_breakdown",
            "description": (
                "Get a detailed per-appliance energy consumption breakdown for a specific month. "
                "Shows kWh and cost contribution of each appliance."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "month_offset": {
                        "type": "integer",
                        "description": (
                            "Month offset from current month. 0 = current month, "
                            "1 = last month, 2 = two months ago, etc."
                        ),
                        "default": 0,
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_hourly_usage_profile",
            "description": (
                "Retrieve the typical 24-hour electricity load profile for the household, "
                "showing peak demand hours and applicable electricity rates by hour."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_savings_recommendations",
            "description": (
                "Get personalized energy saving recommendations based on current consumption "
                "patterns. Returns actionable tips with estimated savings potential."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "priority_filter": {
                        "type": "string",
                        "enum": ["High", "Medium", "Low", "All"],
                        "description": "Filter recommendations by priority level. Default is All.",
                        "default": "All",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_consumption_anomalies",
            "description": (
                "Analyze monthly consumption history to identify months with unusually high "
                "or low electricity usage compared to the seasonal average."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "months": {
                        "type": "integer",
                        "description": "Number of past months to analyze. Default is 12.",
                        "default": 12,
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_appliance_cost",
            "description": (
                "Calculate the estimated monthly electricity cost for a specific appliance "
                "based on its power rating and average daily usage hours."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "appliance_name": {
                        "type": "string",
                        "description": "Name of the appliance (e.g., 'Air Conditioner', 'Refrigerator').",
                    },
                    "daily_hours": {
                        "type": "number",
                        "description": "Average number of hours the appliance runs per day.",
                    },
                },
                "required": ["appliance_name", "daily_hours"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peak_offpeak_analysis",
            "description": (
                "Analyze electricity costs under current peak and off-peak rate structures. "
                "Shows potential savings from shifting usage to off-peak hours."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_20pct_reduction_plan",
            "description": (
                "Generate a personalised, ranked action plan to reduce the user's monthly "
                "electricity bill by a target percentage (default 20%). "
                "Requires the user's current monthly kWh consumption and monthly cost in USD. "
                "Returns five strategies with individual savings estimates that together meet "
                "the reduction target."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "monthly_kwh": {
                        "type": "number",
                        "description": "User's current monthly electricity consumption in kWh.",
                    },
                    "monthly_cost_usd": {
                        "type": "number",
                        "description": "User's current monthly electricity bill in USD.",
                    },
                    "target_pct": {
                        "type": "number",
                        "description": (
                            "Desired percentage reduction in monthly bill (e.g. 20 for 20%). "
                            "Default is 20."
                        ),
                        "default": 20,
                    },
                },
                "required": ["monthly_kwh", "monthly_cost_usd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_hvac_savings",
            "description": (
                "Estimate potential electricity savings from HVAC optimisation strategies "
                "including thermostat setback, smart scheduling and maintenance. "
                "Returns detailed savings estimates per strategy with payback periods."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "monthly_kwh": {
                        "type": "number",
                        "description": "User's current monthly electricity consumption in kWh.",
                        "default": 900,
                    },
                    "monthly_cost_usd": {
                        "type": "number",
                        "description": "User's current monthly electricity bill in USD.",
                        "default": 220,
                    },
                },
                "required": [],
            },
        },
    },
]


# ─── Tool Executor ─────────────────────────────────────────────────────────────

def execute_tool(tool_name: str, tool_args: dict) -> str:
    """
    Dispatch a tool call by name, execute the corresponding function and
    return a JSON-serializable string result for the LLM to consume.

    Security: exception type is logged server-side only. A generic message
    is returned to the LLM to avoid leaking file paths, library internals
    or configuration details.
    """
    try:
        if tool_name == "get_monthly_consumption":
            return _get_monthly_consumption(**tool_args)
        elif tool_name == "get_appliance_breakdown":
            return _get_appliance_breakdown(**tool_args)
        elif tool_name == "get_hourly_usage_profile":
            return _get_hourly_usage_profile()
        elif tool_name == "get_savings_recommendations":
            return _get_savings_recommendations(**tool_args)
        elif tool_name == "detect_consumption_anomalies":
            return _detect_consumption_anomalies(**tool_args)
        elif tool_name == "calculate_appliance_cost":
            return _calculate_appliance_cost(**tool_args)
        elif tool_name == "get_peak_offpeak_analysis":
            return _get_peak_offpeak_analysis()
        elif tool_name == "calculate_20pct_reduction_plan":
            return _calculate_20pct_reduction_plan(**tool_args)
        elif tool_name == "estimate_hvac_savings":
            return _estimate_hvac_savings(**tool_args)
        else:
            return json.dumps({"error": f"Unknown tool: {tool_name}"})
    except Exception as exc:
        # Log full detail server-side only; return a generic message to avoid
        # leaking file paths, library internals or configuration details.
        logger.error("Tool '%s' raised %s", tool_name, type(exc).__name__)
        return json.dumps({"error": "Tool execution encountered an internal error. Please try again."})


# ─── Tool Implementations ──────────────────────────────────────────────────────

def _get_monthly_consumption(months: int = 12) -> str:
    months = max(1, min(24, int(months)))
    df = generate_monthly_summary(months)
    total_kwh  = df["Total_kWh"].sum()
    total_cost = df["Estimated_Cost_USD"].sum()
    avg_monthly = df["Total_kWh"].mean()

    result = {
        "summary": {
            "months_analyzed":   months,
            "total_kwh":         round(total_kwh, 2),
            "total_cost_usd":    round(total_cost, 2),
            "avg_monthly_kwh":   round(avg_monthly, 2),
        },
        "monthly_data": df[["Month", "Total_kWh", "Estimated_Cost_USD"]].to_dict(orient="records"),
    }
    return json.dumps(result)


def _get_appliance_breakdown(month_offset: int = 0) -> str:
    month_offset = max(0, min(23, int(month_offset)))
    df = generate_appliance_breakdown(month_offset)
    top_3 = df.head(3)["Appliance"].tolist()

    result = {
        "top_consumers":   top_3,
        "appliances":      df[["Appliance", "Monthly_kWh", "Monthly_Cost_USD", "Percentage"]].to_dict(orient="records"),
        "total_kwh":       round(df["Monthly_kWh"].sum(), 2),
        "total_cost_usd":  round(df["Monthly_Cost_USD"].sum(), 2),
    }
    return json.dumps(result)


def _get_hourly_usage_profile() -> str:
    df = generate_hourly_profile()
    peak_demand_hour = df.loc[df["Load_kW"].idxmax(), "Hour"]

    result = {
        "peak_period":                  "07:00 to 23:00 (weekdays)",
        "off_peak_period":              "23:00 to 07:00 and all weekends",
        "peak_rate_per_kwh":            ELECTRICITY_RATES["peak"],
        "off_peak_rate_per_kwh":        ELECTRICITY_RATES["off_peak"],
        "super_off_peak_rate_per_kwh":  ELECTRICITY_RATES["super_off_peak"],
        "highest_demand_hour":          peak_demand_hour,
        "hourly_load":                  df[["Hour", "Load_kW", "Is_Peak"]].to_dict(orient="records"),
    }
    return json.dumps(result)


def _get_savings_recommendations(priority_filter: str = "All") -> str:
    tips = get_efficiency_tips()
    if priority_filter != "All":
        tips = [t for t in tips if t["priority"] == priority_filter]

    result = {
        "total_recommendations": len(tips),
        "filter_applied":        priority_filter,
        "recommendations":       tips,
    }
    return json.dumps(result)


def _detect_consumption_anomalies(months: int = 12) -> str:
    months = max(3, min(24, int(months)))
    df = generate_monthly_summary(months)
    anomalies = detect_anomalies(df)

    result = {
        "months_analyzed":  months,
        "anomalies_found":  len(anomalies),
        "mean_monthly_kwh": round(df["Total_kWh"].mean(), 2),
        "anomalies":        anomalies,
    }
    return json.dumps(result)


def _calculate_appliance_cost(appliance_name: str, daily_hours: float) -> str:
    # Match appliance name case-insensitively
    matched = None
    for name in APPLIANCE_POWER_RATINGS:
        if name.lower() == appliance_name.lower() or appliance_name.lower() in name.lower():
            matched = name
            break

    if matched is None:
        available = list(APPLIANCE_POWER_RATINGS.keys())
        return json.dumps({
            "error":                f"Appliance '{appliance_name}' not found.",
            "available_appliances": available,
        })

    daily_kwh         = calculate_daily_kwh(matched, daily_hours)
    monthly_kwh       = round(daily_kwh * 30, 2)
    monthly_cost_peak = round(monthly_kwh * ELECTRICITY_RATES["peak"], 2)
    monthly_cost_off  = round(monthly_kwh * ELECTRICITY_RATES["off_peak"], 2)
    blended_cost      = round(
        monthly_kwh * 0.68 * ELECTRICITY_RATES["peak"] +
        monthly_kwh * 0.32 * ELECTRICITY_RATES["off_peak"],
        2,
    )

    result = {
        "appliance":                       matched,
        "power_watts":                     APPLIANCE_POWER_RATINGS[matched],
        "daily_hours":                     daily_hours,
        "daily_kwh":                       daily_kwh,
        "monthly_kwh":                     monthly_kwh,
        "monthly_cost_all_peak_usd":       monthly_cost_peak,
        "monthly_cost_all_offpeak_usd":    monthly_cost_off,
        "blended_monthly_cost_usd":        blended_cost,
        "savings_if_shifted_to_offpeak_usd": round(monthly_cost_peak - monthly_cost_off, 2),
    }
    return json.dumps(result)


def _get_peak_offpeak_analysis() -> str:
    df = generate_appliance_breakdown(0)
    total_monthly_kwh = df["Monthly_kWh"].sum()

    # Shiftable appliances (loads that can be rescheduled to off-peak)
    shiftable = ["Clothes Dryer", "Washing Machine", "Dishwasher", "Electric Vehicle Charger"]
    shiftable_df  = df[df["Appliance"].isin(shiftable)]
    shiftable_kwh = shiftable_df["Monthly_kWh"].sum()

    cost_at_peak    = round(shiftable_kwh * ELECTRICITY_RATES["peak"], 2)
    cost_at_offpeak = round(shiftable_kwh * ELECTRICITY_RATES["off_peak"], 2)
    potential_savings = round(cost_at_peak - cost_at_offpeak, 2)

    result = {
        "current_month_total_kwh":        round(total_monthly_kwh, 2),
        "shiftable_appliances":           shiftable,
        "shiftable_monthly_kwh":          round(shiftable_kwh, 2),
        "current_cost_at_peak_usd":       cost_at_peak,
        "cost_if_shifted_to_offpeak_usd": cost_at_offpeak,
        "potential_monthly_savings_usd":  potential_savings,
        "potential_annual_savings_usd":   round(potential_savings * 12, 2),
        "rates":                          ELECTRICITY_RATES,
    }
    return json.dumps(result)


def _calculate_20pct_reduction_plan(
    monthly_kwh: float,
    monthly_cost_usd: float,
    target_pct: float = 20,
) -> str:
    """
    Produce a personalised, ranked five-strategy action plan to reduce the
    user's electricity bill by `target_pct` percent.

    Strategy weights are based on US DOE residential energy end-use data:
    HVAC 35%, load shifting 25%, appliance upgrades 20%, lighting/standby 12%,
    renewable/solar 8%.
    """
    target_pct   = max(5, min(50, float(target_pct)))
    monthly_kwh  = max(50, float(monthly_kwh))
    monthly_cost = max(5,  float(monthly_cost_usd))

    target_save_usd = round(monthly_cost * (target_pct / 100), 2)
    target_save_kwh = round(monthly_kwh  * (target_pct / 100), 2)
    blended_rate    = round(monthly_cost / monthly_kwh, 4)

    strategies = [
        {
            "rank":        1,
            "category":    "HVAC Optimisation",
            "actions": [
                "Set thermostat 2 °F higher in summer / 2 °F lower in winter",
                "Enable setback schedule: reduce 4 °F during sleeping hours",
                "Replace HVAC air filter monthly during heavy-use seasons",
                "Seal duct leaks (avg 20–30% of conditioned air is lost)",
            ],
            "share_pct":           35,
            "monthly_saving_usd":  round(target_save_usd * 0.35, 2),
            "kwh_saved":           round(target_save_kwh * 0.35, 1),
            "implementation_cost": "Low ($0–$50 for filters and weather-stripping)",
            "payback_months":      1,
        },
        {
            "rank":        2,
            "category":    "Load Shifting to Off-Peak",
            "actions": [
                "Run clothes dryer after 11 PM or on weekends (off-peak: $0.12/kWh vs $0.28 peak)",
                "Set dishwasher delay-start to begin at midnight",
                "Schedule EV charging from midnight to 6 AM (super off-peak: $0.08/kWh)",
                "Run pool pump 1 AM–6 AM on weekends",
            ],
            "share_pct":           25,
            "monthly_saving_usd":  round(target_save_usd * 0.25, 2),
            "kwh_saved":           round(target_save_kwh * 0.25, 1),
            "implementation_cost": "Zero — behaviour change only",
            "payback_months":      0,
        },
        {
            "rank":        3,
            "category":    "Appliance Upgrades",
            "actions": [
                "Replace clothes dryer with heat-pump dryer (50–60% less energy)",
                "Upgrade to ENERGY STAR refrigerator (saves 9–15% vs average)",
                "Replace electric water heater with heat-pump water heater",
                "Install smart power strips to eliminate standby draw",
            ],
            "share_pct":           20,
            "monthly_saving_usd":  round(target_save_usd * 0.20, 2),
            "kwh_saved":           round(target_save_kwh * 0.20, 1),
            "implementation_cost": "Medium–High ($300–$2,000 depending on appliance)",
            "payback_months":      round((monthly_cost * 0.20 * 12) / (target_save_usd * 0.20 + 0.01)),
        },
        {
            "rank":        4,
            "category":    "Lighting and Standby Power",
            "actions": [
                "Replace all remaining incandescent/halogen bulbs with LED (75% less energy)",
                "Use smart power strips or occupancy sensors for home office equipment",
                "Unplug phone chargers, coffee machines and microwaves when not in use",
                "Install motion-sensor switches in low-traffic rooms",
            ],
            "share_pct":           12,
            "monthly_saving_usd":  round(target_save_usd * 0.12, 2),
            "kwh_saved":           round(target_save_kwh * 0.12, 1),
            "implementation_cost": "Low ($50–$200 for LED bulbs and smart strips)",
            "payback_months":      round(200 / (target_save_usd * 0.12 + 0.01)),
        },
        {
            "rank":        5,
            "category":    "Renewable Energy (Solar)",
            "actions": [
                "Install 3 kW rooftop solar system (offsets 300–400 kWh/month in most regions)",
                "Enroll in net metering to earn bill credits for excess generation",
                "Pair with battery storage to shift solar generation into evening peak hours",
            ],
            "share_pct":           8,
            "monthly_saving_usd":  round(target_save_usd * 0.08, 2),
            "kwh_saved":           round(target_save_kwh * 0.08, 1),
            "implementation_cost": "High ($7,000–$12,000 before incentives for 3 kW system)",
            "payback_months":      round(9000 / (target_save_usd * 0.08 * 12 + 0.01)),
        },
    ]

    result = {
        "baseline": {
            "monthly_kwh":          monthly_kwh,
            "monthly_cost_usd":     monthly_cost,
            "blended_rate_per_kwh": blended_rate,
        },
        "target": {
            "reduction_pct":        target_pct,
            "monthly_saving_usd":   target_save_usd,
            "annual_saving_usd":    round(target_save_usd * 12, 2),
            "kwh_to_save":          target_save_kwh,
        },
        "strategies":               strategies,
        "note": (
            "Savings estimates are based on US DOE residential end-use data and "
            "typical utility rate structures. Actual results will vary with local "
            "tariffs, climate, appliance age and household behaviour."
        ),
    }
    return json.dumps(result)


def _estimate_hvac_savings(
    monthly_kwh: float = 900,
    monthly_cost_usd: float = 220,
) -> str:
    """
    Estimate savings from HVAC-specific optimisation strategies.
    HVAC typically represents 30–40% of residential electricity consumption.
    """
    monthly_kwh  = max(50, float(monthly_kwh))
    monthly_cost = max(5,  float(monthly_cost_usd))

    hvac_share_kwh  = round(monthly_kwh  * 0.35, 1)
    hvac_share_cost = round(monthly_cost * 0.35, 2)

    strategies = [
        {
            "action":           "Thermostat setback 2 °F (summer: raise to 78 °F, winter: lower to 68 °F)",
            "saving_pct":       3,
            "monthly_saving":   round(hvac_share_cost * 0.03, 2),
            "implementation":   "Free — change thermostat setting",
        },
        {
            "action":           "Night setback 4 °F (10 PM – 6 AM)",
            "saving_pct":       6,
            "monthly_saving":   round(hvac_share_cost * 0.06, 2),
            "implementation":   "Free or $25–$50 for programmable thermostat",
        },
        {
            "action":           "Smart thermostat (learns occupancy patterns, geofencing)",
            "saving_pct":       10,
            "monthly_saving":   round(hvac_share_cost * 0.10, 2),
            "implementation":   "$150–$250 device cost, payback ~8–14 months",
        },
        {
            "action":           "Air filter replacement (monthly during heavy season)",
            "saving_pct":       5,
            "monthly_saving":   round(hvac_share_cost * 0.05, 2),
            "implementation":   "$5–$20 per filter",
        },
        {
            "action":           "Duct sealing and insulation",
            "saving_pct":       15,
            "monthly_saving":   round(hvac_share_cost * 0.15, 2),
            "implementation":   "$300–$1,500 professional service, payback 2–4 years",
        },
        {
            "action":           "Ceiling fan use (allows thermostat set 4 °F higher)",
            "saving_pct":       4,
            "monthly_saving":   round(hvac_share_cost * 0.04, 2),
            "implementation":   "Free if fans are already installed",
        },
    ]

    total_saving = sum(s["monthly_saving"] for s in strategies)

    result = {
        "hvac_context": {
            "total_monthly_kwh":           monthly_kwh,
            "hvac_estimated_kwh":          hvac_share_kwh,
            "hvac_estimated_cost_usd":     hvac_share_cost,
            "hvac_share_of_total_pct":     35,
        },
        "strategies":                      strategies,
        "combined_monthly_saving_usd":     round(total_saving, 2),
        "combined_annual_saving_usd":      round(total_saving * 12, 2),
        "note": (
            "Individual strategy savings partially overlap — do not sum all strategies. "
            "Combined realistic saving from implementing all actions is 25–35% of HVAC cost."
        ),
    }
    return json.dumps(result)
