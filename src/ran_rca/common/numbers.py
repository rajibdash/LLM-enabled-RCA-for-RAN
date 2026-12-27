# Author: Rajib Dash
"""Read a number that may be stored as text."""
from __future__ import annotations

import math
import re
from typing import Any

#: A comma followed by three digits could also separate thousands, as in
#: 1,234. That is only ruled out by a leading zero, as in 0,123.
_DECIMAL_COMMA = re.compile(r"[+-]?(0,\d+|\d+,(\d{1,2}|\d{4,}))")


def to_number(value: Any) -> float:
    """Return ``value`` as a finite number, also with a decimal comma.

    Raises ``TypeError``, ``ValueError`` or ``OverflowError`` if it is none.
    """
    # float(True) is 1.0, so booleans must be refused explicitly.
    if isinstance(value, bool):
        raise TypeError("boolean is not a measurement")
    if isinstance(value, str) and _DECIMAL_COMMA.fullmatch(value.strip()):
        value = value.replace(",", ".")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("value is not finite")
    return number
