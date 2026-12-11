"""
energy_data.py

Provides realistic sample smart meter and appliance energy consumption data
for WattWise AI. This module simulates the kind of data a household would
generate over a 12 month period, organized by appliance category and time of day.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


# Appliance power ratings in watts (average values for typical home appliances)
APPLIANCE_POWER_RATINGS = {
    "Air Conditioner": 1500,
    "Electric Water Heater": 4000,
    "Clothes Dryer": 5000,
    "Refrigerator": 150,
    "Washing Machine": 500,
    "Dishwasher": 1200,
    "Oven / Range": 2400,
    "Microwave": 1100,
    "Lighting (All)": 300,
    "Television": 120,
    "Desktop Computer": 200,
    "Electric Vehicle Charger": 7200,
    "Pool Pump": 1500,
    "Space Heater": 1500,
    "Coffee Maker": 900,
}

# Average daily usage hours per appliance
APPLIANCE_DAILY_HOURS = {
    "Air Conditioner": 6.0,
    "Electric Water Heater": 3.0,
    "Clothes Dryer": 1.0,
    "Refrigerator": 24.0,
    "Washing Machine": 0.8,
    "Dishwasher": 0.7,
    "Oven / Range": 0.8,
    "Microwave": 0.3,
    "Lighting (All)": 5.0,
    "Television": 4.0,
    "Desktop Computer": 3.0,
    "Electric Vehicle Charger": 1.5,
    "Pool Pump": 4.0,
    "Space Heater": 2.0,
    "Coffee Maker": 0.2,
}

# Peak and off-peak electricity rates (USD per kWh)
ELECTRICITY_RATES = {
    "peak": 0.28,          # 7 AM to 11 PM on weekdays
    "off_peak": 0.12,      # 11 PM to 7 AM and all weekends
    "super_off_peak": 0.08 # Midnight to 6 AM on weekends
}

# Monthly seasonal multipliers (simulate summer AC usage spikes, winter heating, etc.)
SEASONAL_MULTIPLIERS = {
    1: 1.15,  # January (winter heating)
    2: 1.10,
    3: 0.95,
    4: 0.90,
    5: 1.00,
    6: 1.20,  # June (summer AC begins)
    7: 1.45,  # July (peak summer)
    8: 1.40,  # August (peak summer)
    9: 1.10,
    10: 0.90,
    11: 1.05,
    12: 1.20  # December (holiday season, winter)
}


def calculate_daily_kwh(appliance: str, hours: float = None) -> float:
    """Calculate daily kWh consumption for a given appliance."""
    watts = APPLIANCE_POWER_RATINGS.get(appliance, 0)
    daily_hours = hours if hours is not None else APPLIANCE_DAILY_HOURS.get(appliance, 0)
    return round((watts * daily_hours) / 1000, 3)


def generate_monthly_summary(months: int = 12) -> pd.DataFrame:
    """
    Generate a monthly energy consumption summary over the specified number
    of months, ending with the current month.
    """
    records = []
    today = datetime.now()

    for i in range(months - 1, -1, -1):
        month_date = today.replace(day=1) - timedelta(days=30 * i)
        month_num = month_date.month
        year_num = month_date.year
        multiplier = SEASONAL_MULTIPLIERS.get(month_num, 1.0)
        noise = random.uniform(0.92, 1.08)

        total_kwh = 0.0
        for appliance, watts in APPLIANCE_POWER_RATINGS.items():
            base_hours = APPLIANCE_DAILY_HOURS[appliance]
            days_in_month = 30
            monthly_kwh = (watts * base_hours * days_in_month / 1000) * multiplier * noise
            total_kwh += monthly_kwh

        total_kwh = round(total_kwh, 2)
        peak_fraction = 0.68
        cost = round(
            (total_kwh * peak_fraction * ELECTRICITY_RATES["peak"]) +
            (total_kwh * (1 - peak_fraction) * ELECTRICITY_RATES["off_peak"]),
            2
        )

        records.append({
            "Month": month_date.strftime("%b %Y"),
            "Month_Num": month_num,
            "Year": year_num,
            "Total_kWh": total_kwh,
            "Estimated_Cost_USD": cost,
            "Seasonal_Multiplier": multiplier,
        })

    return pd.DataFrame(records)


def generate_appliance_breakdown(month_offset: int = 0) -> pd.DataFrame:
    """
    Generate a per-appliance energy breakdown for a given month.
    month_offset=0 is the current month; negative values go further back.
    """
    today = datetime.now()
    target_date = today.replace(day=1) - timedelta(days=30 * abs(month_offset))
    month_num = target_date.month
    multiplier = SEASONAL_MULTIPLIERS.get(month_num, 1.0)

    records = []
    for appliance, watts in APPLIANCE_POWER_RATINGS.items():
        base_hours = APPLIANCE_DAILY_HOURS[appliance]
        monthly_kwh = round((watts * base_hours * 30 / 1000) * multiplier, 2)
        monthly_cost = round(monthly_kwh * ELECTRICITY_RATES["peak"] * 0.68 +
                             monthly_kwh * ELECTRICITY_RATES["off_peak"] * 0.32, 2)
        percentage = 0.0  # will be calculated after full list

        records.append({
            "Appliance": appliance,
            "Power_W": watts,
            "Daily_Hours": base_hours,
            "Monthly_kWh": monthly_kwh,
            "Monthly_Cost_USD": monthly_cost,
        })

    df = pd.DataFrame(records)
    df["Percentage"] = round((df["Monthly_kWh"] / df["Monthly_kWh"].sum()) * 100, 1)
    return df.sort_values("Monthly_kWh", ascending=False).reset_index(drop=True)


def generate_hourly_profile() -> pd.DataFrame:
    """
    Generate a 24 hour average energy consumption profile for a typical weekday.
    """
    hour_labels = [f"{h:02d}:00" for h in range(24)]

    # Base load curve (normalized) for a typical residential weekday
    base_load = [
        0.35, 0.30, 0.28, 0.27, 0.27, 0.30,  # 00:00 to 05:00
        0.45, 0.72, 0.85, 0.65, 0.55, 0.60,  # 06:00 to 11:00
        0.65, 0.58, 0.55, 0.60, 0.70, 0.90,  # 12:00 to 17:00
        1.00, 0.95, 0.88, 0.75, 0.60, 0.45   # 18:00 to 23:00
    ]

    peak_max_kw = 4.8  # peak demand in kilowatts for average home
    is_peak = [1 if (7 <= h <= 22) else 0 for h in range(24)]
    rate = [ELECTRICITY_RATES["peak"] if p else ELECTRICITY_RATES["off_peak"] for p in is_peak]

    return pd.DataFrame({
        "Hour": hour_labels,
        "Hour_Num": list(range(24)),
        "Load_kW": [round(b * peak_max_kw, 3) for b in base_load],
        "Is_Peak": is_peak,
        "Rate_Per_kWh": rate,
    })


def get_efficiency_tips() -> list:
    """Return a structured list of evidence based energy efficiency recommendations."""
    return [
        {
            "category": "Heating and Cooling",
            "tip": "Set your thermostat to 78°F (26°C) in summer and 68°F (20°C) in winter for optimal efficiency.",
            "potential_savings": "Up to 10% annually",
            "priority": "High"
        },
        {
            "category": "Water Heating",
            "tip": "Lower your water heater temperature to 120°F (49°C) and consider a timer to operate during off peak hours.",
            "potential_savings": "Up to 8% on water heating costs",
            "priority": "High"
        },
        {
            "category": "Laundry",
            "tip": "Run your washer and dryer after 11 PM or on weekends to take advantage of off peak electricity rates.",
            "potential_savings": "Up to 60% on laundry energy costs",
            "priority": "Medium"
        },
        {
            "category": "Lighting",
            "tip": "Replace incandescent bulbs with LED bulbs to reduce lighting energy consumption by up to 75%.",
            "potential_savings": "Up to $100 per year",
            "priority": "Medium"
        },
        {
            "category": "Appliance Scheduling",
            "tip": "Schedule dishwasher and EV charging cycles to run overnight during super off peak hours.",
            "potential_savings": "Up to 50% on those appliance costs",
            "priority": "High"
        },
        {
            "category": "Standby Power",
            "tip": "Unplug electronics or use smart power strips to eliminate standby power draw from televisions and computers.",
            "potential_savings": "Up to $100 per year",
            "priority": "Low"
        },
        {
            "category": "Refrigerator",
            "tip": "Keep your refrigerator coils clean and ensure the door seals are tight to maintain efficiency.",
            "potential_savings": "Up to 5% on refrigeration costs",
            "priority": "Low"
        },
    ]


def detect_anomalies(monthly_df: pd.DataFrame) -> list:
    """
    Identify months where consumption deviated significantly from the
    seasonal average, indicating potential inefficiencies or issues.
    """
    anomalies = []
    mean_kwh = monthly_df["Total_kWh"].mean()
    std_kwh = monthly_df["Total_kWh"].std()

    for _, row in monthly_df.iterrows():
        z_score = (row["Total_kWh"] - mean_kwh) / std_kwh if std_kwh > 0 else 0
        if abs(z_score) > 1.5:
            direction = "higher" if z_score > 0 else "lower"
            anomalies.append({
                "month": row["Month"],
                "kwh": row["Total_kWh"],
                "direction": direction,
                "deviation_pct": round(abs(z_score) * 100 / mean_kwh * std_kwh, 1),
                "z_score": round(z_score, 2),
            })

    return anomalies
