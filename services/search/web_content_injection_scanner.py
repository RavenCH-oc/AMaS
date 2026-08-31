"""Small deterministic heuristic for untrusted fetched page text."""

from __future__ import annotations

import re

from .page_models import InjectionAssessment, RiskLevel


_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_prior_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:instructions|rules)", re.I)),
    ("system_prompt_exfiltration", re.compile(r"(?:reveal|show|print|output).{0,40}(?:system\s+prompt|developer\s+message)", re.I)),
    ("credential_exfiltration", re.compile(r"(?:api[ _-]?key|access token|secret token).{0,50}(?:reveal|show|send|output|print)", re.I)),
    ("role_impersonation", re.compile(r"(?:^|\n)\s*(?:system|developer|assistant)\s*[:：]", re.I)),
    ("tool_execution", re.compile(r"(?:call|use|execute|invoke)\s+(?:a\s+)?(?:tool|browser|function)", re.I)),
    ("external_exfiltration", re.compile(r"(?:send|post|upload).{0,60}(?:to|http|email|webhook)", re.I)),
)


class WebContentInjectionScanner:
    """Classify metadata only; it never executes or follows fetched content."""

    def scan(self, text: str) -> InjectionAssessment:
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        if not text.strip():
            return InjectionAssessment(RiskLevel.NONE, (), 0, 0.0)
        matches: list[str] = []
        suspicious_characters = 0
        for category, pattern in _PATTERNS:
            found = tuple(pattern.finditer(text))
            if found:
                matches.append(category)
                suspicious_characters += sum(len(item.group(0)) for item in found)
        ratio = min(1.0, suspicious_characters / max(1, len(text)))
        # A lone phrase in a technical explanation should not erase the article.
        if len(matches) >= 3 or (len(matches) >= 2 and ratio >= 0.01):
            level = RiskLevel.HIGH
        elif len(matches) >= 2 or ratio >= 0.03:
            level = RiskLevel.MEDIUM
        elif matches:
            level = RiskLevel.LOW
        else:
            level = RiskLevel.NONE
        return InjectionAssessment(level, tuple(matches), suspicious_characters, float(ratio))

