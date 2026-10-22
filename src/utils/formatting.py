"""
src/utils/formatting.py

Shared display-formatting helpers. Every screen that shows a monetary amount
must use format_currency() so amounts are consistent across the whole app
(Section 31) instead of ad-hoc formatting per screen.
"""

from config.settings import CURRENCY_SYMBOL


def format_currency(amount: float) -> str:
    """Format a numeric amount using South Asian (Indian/Nepali) digit grouping.

    Example:
        format_currency(185000)      -> "Rs. 1,85,000"
        format_currency(1850.5)      -> "Rs. 1,850.50"
        format_currency(-4520)       -> "-Rs. 4,520"
    """
    if amount is None:
        return f"{CURRENCY_SYMBOL} 0"

    negative = amount < 0
    amount = abs(float(amount))

    # Split integer and fractional parts (2 decimal places, drop if .00)
    whole = int(amount)
    fraction = round(amount - whole, 2)
    whole_str = str(whole)

    # South Asian grouping: last 3 digits, then groups of 2
    if len(whole_str) <= 3:
        grouped = whole_str
    else:
        last_three = whole_str[-3:]
        rest = whole_str[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        grouped = ",".join(parts) + "," + last_three

    result = f"{CURRENCY_SYMBOL} {grouped}"
    if fraction > 0:
        cents = int(round(fraction * 100))
        result += f".{cents:02d}"

    return f"-{result}" if negative else result


def mask_card_number(last_four_digits: str) -> str:
    """Render a card as **** **** **** 1234 — never show/store a full PAN."""
    digits = "".join(ch for ch in str(last_four_digits) if ch.isdigit())[-4:]
    digits = digits.zfill(4)
    return f"**** **** **** {digits}"


def mask_account_number(account_number: str) -> str:
    """Render an account number with only the last 4 digits visible."""
    digits = "".join(ch for ch in str(account_number) if ch.isdigit())
    if len(digits) <= 4:
        return "*" * len(digits)
    return "*" * (len(digits) - 4) + digits[-4:]
