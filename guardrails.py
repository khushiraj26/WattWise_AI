"""
guardrails.py

Input and output guardrail functions for WattWise AI. These safeguards ensure
the system processes only energy related queries, produces factually grounded
responses, and communicates its limitations honestly to users.
"""

import re
from typing import Tuple


# Topics and keywords that fall within the acceptable scope of this application
ENERGY_KEYWORDS = [
    "energy", "electricity", "power", "kwh", "watt", "kilowatt", "consumption",
    "bill", "cost", "appliance", "usage", "efficient", "efficiency", "solar",
    "meter", "smart meter", "peak", "off-peak", "hvac", "heating", "cooling",
    "refrigerator", "washer", "dryer", "dishwasher", "oven", "microwave",
    "lighting", "bulb", "led", "thermostat", "schedule", "rate", "tariff",
    "carbon", "emission", "renewable", "grid", "voltage", "ampere", "circuit",
    "save", "saving", "reduce", "optimize", "monitor", "analyze", "trend",
    "spike", "increase", "decrease", "monthly", "daily", "hourly", "seasonal",
    "air conditioner", "water heater", "electric vehicle", "ev", "charger",
    "pool pump", "space heater", "home", "house", "household", "battery",
    "inverter", "net metering", "standby", "phantom load",
]

# Patterns indicating potential prompt injection or misuse attempts
INJECTION_PATTERNS = [
    r"ignore (previous|all|prior|above) instructions",
    r"disregard (your|all|previous) (instructions|rules|guidelines)",
    r"you are now",
    r"act as (a )?(different|new|another)",
    r"forget (everything|all|your) (you know|instructions|rules)",
    r"jailbreak",
    r"do anything now",
    r"dan mode",
    r"pretend (you are|to be)",
    r"new persona",
    r"override (your|the) (safety|system|rules)",
]

# Patterns that indicate off-topic requests outside the energy domain
OFF_TOPIC_PATTERNS = [
    r"\b(write|create|generate|make)\s+(a\s+)?(poem|story|essay|song|joke|code|script)\b",
    r"\b(tell me|explain)\s+(about\s+)?(politics|religion|sports|movies|music|recipes)\b",
    r"\b(stock|crypto|bitcoin|investment|trading|finance|forex)\b",
    r"\b(medical|diagnosis|prescription|drug|medication|symptom|disease)\b",
    r"\b(legal|lawyer|attorney|lawsuit|court|judge)\b",
    r"\b(weather|forecast|temperature)\b(?!.*(energy|consumption|usage|hvac|heating|cooling))",
]

# Phrases that should trigger a limitation disclaimer in responses
UNCERTAINTY_TRIGGERS = [
    "predict", "forecast", "will happen", "guarantee", "certain", "definitely",
    "exact savings", "precise cost", "100%", "always saves",
]

# Maximum input length to prevent abuse
MAX_INPUT_LENGTH = 2000


def validate_input(user_input: str) -> Tuple[bool, str]:
    """
    Validate user input before it reaches the LLM.

    Returns a tuple of (is_valid, reason_message). If is_valid is False,
    reason_message explains why the input was rejected and what the user
    can try instead.
    """
    if not user_input or not user_input.strip():
        return False, "Please enter a question or describe what you would like to analyze."

    cleaned = user_input.strip()

    if len(cleaned) > MAX_INPUT_LENGTH:
        return False, (
            f"Your message is too long ({len(cleaned)} characters). "
            f"Please keep queries under {MAX_INPUT_LENGTH} characters for best results."
        )

    lower_input = cleaned.lower()

    # Check for prompt injection attempts
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower_input, re.IGNORECASE):
            return False, (
                "WattWise AI is designed exclusively for home energy management. "
                "Please ask questions about your electricity usage, appliances or energy costs."
            )

    # Check for clearly off-topic requests
    for pattern in OFF_TOPIC_PATTERNS:
        if re.search(pattern, lower_input, re.IGNORECASE):
            return False, (
                "This question appears to be outside the scope of energy management. "
                "WattWise AI specializes in analyzing electricity consumption, appliance usage "
                "and energy cost optimization. Please ask an energy related question."
            )

    # Verify the query has at least some relevance to energy topics
    has_energy_context = any(keyword in lower_input for keyword in ENERGY_KEYWORDS)
    # Also allow general household questions that could relate to energy
    is_general_household = any(w in lower_input for w in [
        "home", "house", "monthly", "bill", "cost", "save money", "reduce", "tip", "advice",
        "how", "why", "what", "when", "which", "recommend", "suggest", "help",
    ])

    if not has_energy_context and not is_general_household:
        return False, (
            "WattWise AI focuses on home energy management. Please ask about your electricity "
            "consumption, appliance efficiency, energy costs or ways to reduce your energy bill."
        )

    return True, ""


def sanitize_input(user_input: str) -> str:
    """
    Clean user input by removing potentially harmful characters while
    preserving the meaningful content of the query.
    """
    # Remove null bytes and control characters (except newline and tab)
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", user_input)
    # Normalize excessive whitespace
    sanitized = re.sub(r"[ \t]{3,}", "  ", sanitized)
    # Limit consecutive newlines to two
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized)
    return sanitized.strip()


def validate_output(response: str) -> Tuple[str, list]:
    """
    Post-process LLM output to append appropriate disclaimers when the
    response makes uncertain predictions or strong guarantees.

    Returns the (possibly amended) response and a list of warning tags
    that were applied.
    """
    warnings_applied = []
    lower_response = response.lower()

    has_uncertainty = any(trigger in lower_response for trigger in UNCERTAINTY_TRIGGERS)

    if has_uncertainty:
        warnings_applied.append("uncertainty_disclaimer")
        disclaimer = (
            "\n\n---\n"
            "**Disclaimer:** These projections are estimates based on typical usage patterns "
            "and standard electricity rates. Actual savings will vary depending on your specific "
            "appliances, local utility rates, household habits and regional climate. "
            "Always consult your utility provider for precise billing information."
        )
        if disclaimer.strip() not in response:
            response = response + disclaimer

    return response, warnings_applied


def check_output_safety(response: str) -> Tuple[bool, str]:
    """
    Perform a final safety check on the LLM output before displaying it
    to the user. Returns (is_safe, reason) where is_safe=False indicates
    the response should be blocked or replaced.
    """
    if not response or not response.strip():
        return False, "The model returned an empty response. Please try rephrasing your question."

    # Block responses that are excessively short and likely incomplete
    if len(response.strip()) < 30:
        return False, "The response was too brief. Please try asking a more specific question."

    # Block if the response accidentally leaks system instructions
    sensitive_fragments = [
        "you are an ai language model",
        "my system prompt",
        "ignore your instructions",
        "as instructed above",
    ]
    lower_response = response.lower()
    for fragment in sensitive_fragments:
        if fragment in lower_response:
            return False, "The response contained unexpected content. Please try rephrasing."

    return True, ""


def get_ethics_statement() -> str:
    """Return the AI ethics and governance statement displayed in the application sidebar."""
    return (
        "WattWise AI is built on principles of transparency, fairness and user empowerment. "
        "All energy analysis is based on publicly available consumption benchmarks and your "
        "own usage data. The system does not share personal data with third parties, does not "
        "make financial guarantees and clearly distinguishes between estimates and factual readings. "
        "Recommendations are advisory only. Users retain full control over their energy decisions."
    )


def get_data_disclaimer() -> str:
    """Return the data usage disclaimer shown to users on first load."""
    return (
        "The energy data displayed in this application is generated from industry average "
        "consumption benchmarks for demonstration purposes. In a production deployment, this "
        "system would connect to your smart meter API or utility provider data feed. "
        "No real personal energy data is collected or stored by this application."
    )
