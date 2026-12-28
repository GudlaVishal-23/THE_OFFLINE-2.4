"""Config-driven QR payload parser for extracting the required two-digit target code.

Reads the extraction pattern from ``config/qr_rule.json``. Until the
competition QR payload format is known and ``regex`` is filled in, this
extractor explicitly raises ``NotImplementedError`` rather than guessing
(e.g., it NEVER assumes "last two digits").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from core.config_loader import ConfigError, load_json_file


class QRPayloadParseError(ValueError):
    """Raised when a decoded QR payload does not satisfy the configured two-digit rule."""


@dataclass(frozen=True)
class QrRuleConfig:
    """Validated QR extraction rule loaded from ``config/qr_rule.json``."""

    regex: str | None
    capture_group: int
    case_sensitive: bool
    example_payload: str | None


@dataclass(frozen=True)
class ParsedQrPayload:
    """Result of validating and extracting the target two-digit code from a QR payload."""

    raw_payload: str
    two_digit_code: str


def load_qr_rule(path: str | Path = "config/qr_rule.json") -> QrRuleConfig:
    """Load and validate ``config/qr_rule.json`` without guessing unset rules."""
    return parse_qr_rule(load_json_file(Path(path)))


def parse_qr_rule(raw: dict) -> QrRuleConfig:
    """Parse a rule, allowing an unset regex for disarmed setup."""
    if not isinstance(raw, dict):
        raise ConfigError("qr_rule must be an object.")

    regex_val = raw.get("regex")
    if regex_val is not None:
        if not isinstance(regex_val, str) or not regex_val.strip():
            raise ConfigError("'qr_rule.regex' must be a non-empty string or null.")
    capture_group = raw.get("capture_group", 1)
    if isinstance(capture_group, bool) or not isinstance(capture_group, int) or capture_group < 0:
        raise ConfigError("'qr_rule.capture_group' must be a non-negative integer.")

    case_sensitive = raw.get("case_sensitive", True)
    if not isinstance(case_sensitive, bool):
        raise ConfigError("'qr_rule.case_sensitive' must be a boolean.")

    example = raw.get("example_payload")
    if example is not None and not isinstance(example, str):
        raise ConfigError("'qr_rule.example_payload' must be a string or null.")

    rule = QrRuleConfig(
        regex=regex_val.strip() if isinstance(regex_val, str) else None,
        capture_group=capture_group,
        case_sensitive=case_sensitive,
        example_payload=example,
    )
    if rule.regex:
        validate_ready_rule(rule)
    return rule


def validate_ready_rule(rule: QrRuleConfig) -> None:
    if not rule.regex or not rule.regex.strip():
        raise ConfigError("qr_rule.regex is unset.")
    try:
        pattern = re.compile(rule.regex, 0 if rule.case_sensitive else re.IGNORECASE)
    except (re.error, OverflowError, RecursionError) as exc:
        raise ConfigError(f"Invalid qr_rule.regex: {exc}") from exc
    if rule.capture_group > pattern.groups:
        raise ConfigError(f"qr_rule.capture_group {rule.capture_group} missing from regex.")
    if rule.example_payload is not None:
        try:
            extract_two_digit_code(rule.example_payload, rule)
        except QRPayloadParseError as exc:
            raise ConfigError(f"qr_rule.example_payload: {exc}") from exc


def extract_two_digit_code(payload: str, rule: QrRuleConfig) -> ParsedQrPayload:
    """Extract the required two-digit number from ``payload`` using ``rule``.

    Raises:
        NotImplementedError: If ``rule.regex`` is still ``None`` (TODO unset).
        QRPayloadParseError: If ``payload`` does not match or does not yield 2 digits.
    """
    if rule.regex is None or not rule.regex.strip():
        raise NotImplementedError(
            "QR payload extraction rule is not configured (config/qr_rule.json -> 'regex' is null). "
            "Set the competition regex rule once the payload format is confirmed."
        )

    if not isinstance(payload, str) or not payload.strip():
        raise QRPayloadParseError("QR payload is empty.")

    flags = 0 if rule.case_sensitive else re.IGNORECASE
    try:
        pattern = re.compile(rule.regex, flags=flags)
    except re.error as exc:
        raise ConfigError(f"Invalid QR extraction regex '{rule.regex}': {exc}") from exc

    match = pattern.search(payload)
    if match is None:
        raise QRPayloadParseError(
            f"QR payload {payload!r} did not match configured regex {rule.regex!r}."
        )

    try:
        extracted = match.group(rule.capture_group)
    except IndexError as exc:
        raise QRPayloadParseError(
            f"Capture group {rule.capture_group} does not exist in regex {rule.regex!r}."
        ) from exc

    if not isinstance(extracted, str) or len(extracted) != 2 or not (extracted.isascii() and extracted.isdigit()):
        raise QRPayloadParseError(
            f"Extracted value {extracted!r} from payload {payload!r} is not a 2-digit ASCII number."
        )

    return ParsedQrPayload(raw_payload=payload, two_digit_code=extracted)
