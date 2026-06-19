"""
Regex pattern library.

Defines reusable regular expressions for common value patterns. Used by the
pattern detector and semantic validators. Patterns are intentionally generic
and contain no domain-specific business logic.
"""

from __future__ import annotations

from typing import Dict

# Mapping of pattern name -> regular expression (case-insensitive at use site).
REGEX_PATTERNS: Dict[str, str] = {
    "email": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    "url": r"(https?://)?(www\.)?[a-zA-Z0-9\-]+\.[a-zA-Z]{2,}(/\S*)?",
    "phone": r"\+?\d{1,3}[\s.\-]?\(?\d{1,4}\)?[\s.\-]?\d{3,4}[\s.\-]?\d{3,4}",
    "postal_code": r"\d{4,6}(-\d{4})?|[A-Za-z]\d[A-Za-z][\s]?\d[A-Za-z]\d",
    "currency": r"[$€£¥]\s?\d{1,3}(,\d{3})*(\.\d{1,2})?|\d{1,3}(,\d{3})*(\.\d{1,2})?\s?(USD|EUR|GBP|JPY)",
    "uuid": r"[0-9a-fA-F]{8}\-[0-9a-fA-F]{4}\-[0-9a-fA-F]{4}\-[0-9a-fA-F]{4}\-[0-9a-fA-F]{12}",
    "ip_address": r"((25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(25[0-5]|2[0-4]\d|[01]?\d?\d)",
    "date_iso": r"\d{4}[\-/]\d{1,2}[\-/]\d{1,2}([T\s]\d{1,2}:\d{2}(:\d{2})?)?",
    "date_us": r"\d{1,2}[\-/]\d{1,2}[\-/]\d{2,4}",
    "id_field": r"[A-Za-z]{0,5}[\-_]?\d{3,}",
    "percentage": r"\d{1,3}(\.\d+)?\s?%",
}


def get_pattern(name: str) -> str:
    """Return the regex string for a named pattern.

    Args:
        name: The pattern name.

    Returns:
        The regular expression string.

    Raises:
        KeyError: If the pattern name is unknown.
    """
    return REGEX_PATTERNS[name]
