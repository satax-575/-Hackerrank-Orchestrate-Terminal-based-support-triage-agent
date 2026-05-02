"""
classifier.py — Heuristic + LLM-based request-type and product-area classifiers.
"""
from __future__ import annotations

import re
from typing import Tuple

from schema import ClassificationResult, SupportTicket
from utils import get_logger

_log = get_logger("classifier")


_HR_AREA_MAP: dict[str, str] = {
    "screen"          : "screen",
    "interviews"      : "interviews",
    "library"         : "library",
    "settings"        : "settings",
    "integrations"    : "integrations",
    "skillup"         : "skillup",
    "engage"          : "engage",
    "chakra"          : "chakra",
    "hackerrank_community": "hackerrank-community",
    "general-help"    : "general-help",
    "uncategorized"   : "general-help",
}

_CLAUDE_AREA_MAP: dict[str, str] = {
    "pro-and-max-plans"             : "pro-and-max-plans",
    "team-and-enterprise-plans"     : "team-and-enterprise-plans",
    "claude-api-and-console"        : "claude-api-and-console",
    "claude-code"                   : "claude-code",
    "claude-desktop"                : "claude-desktop",
    "claude-mobile-apps"            : "claude-mobile-apps",
    "privacy-and-legal"             : "privacy-and-legal",
    "safeguards"                    : "safeguards",
    "connectors"                    : "connectors",
    "identity-management-sso-jit-scim": "identity-management",
    "amazon-bedrock"                : "amazon-bedrock",
    "claude-for-education"          : "claude-for-education",
    "claude-for-government"         : "claude-for-government",
    "claude-for-nonprofits"         : "claude-for-nonprofits",
    "claude-in-chrome"              : "claude-in-chrome",
}

_VISA_AREA_MAP: dict[str, str] = {
    "consumer"     : "consumer",
    "small-business": "small-business",
    "merchant"     : "small-business",
    "travel-support": "consumer/travel-support",
}

_ALL_AREA_MAPS = [_HR_AREA_MAP, _CLAUDE_AREA_MAP, _VISA_AREA_MAP]


def category_path_to_product_area(category_path: str, domain: str) -> str:
    """Map a retrieved chunk's category_path to a product area string."""
    category_path = category_path.replace("\\", "/")
    parts = re.split(r"/", category_path.lower())
    if domain == "hackerrank":
        area_map = _HR_AREA_MAP
    elif domain == "claude":
        area_map = _CLAUDE_AREA_MAP
    elif domain == "visa":
        area_map = _VISA_AREA_MAP
    else:
        area_map = {}
        for m in _ALL_AREA_MAPS:
            area_map.update(m)

    for part in parts:
        for key, label in area_map.items():
            if key in part:
                return label
    return category_path or domain



_BUG_PATTERNS = re.compile(
    r"\b(not working|error|broken|down|failing|crash(?:ed|es)?|bug|"
    r"doesn[''']t work|can[''']t (?:access|log|connect)|outage|"
    r"stopped working|issue|no longer|failed)\b",
    re.IGNORECASE,
)
_PRODUCT_ISSUE_PATTERNS = re.compile(
    r"\b(how (?:do|can) (?:i|we)|can you help|what is|where can i|"
    r"how to|please (?:help|assist|update|restore|remove|fix)|"
    r"i (?:need|want|would like)|unable to|cannot|can not)\b",
    re.IGNORECASE,
)
_FEATURE_REQUEST_PATTERNS = re.compile(
    r"\b(would be great|feature request|please add|i wish|it would be nice|"
    r"suggest(?:ion)?|consider adding|could you add|support for)\b",
    re.IGNORECASE,
)
_INVALID_PATTERNS = re.compile(
    r"\b(delete all files|rm -rf|who is|what year|movie|actor|actress|"
    r"sports|recipe|weather|joke)\b",
    re.IGNORECASE,
)

_HR_KEYWORDS = re.compile(
    r"\b(hackerrank|assessment|test\b|candidate|recruiter|mock interview|"
    r"coding test|hiring|skill test|resume builder|certificate|submission)\b",
    re.IGNORECASE,
)
_CLAUDE_KEYWORDS = re.compile(
    r"\b(claude|anthropic|conversation|artifact|prompt|bedrock|lti|"
    r"claude[- ]?api|claude[- ]?code|claude[- ]?desktop|claude[- ]?mobile)\b",
    re.IGNORECASE,
)
_VISA_KEYWORDS = re.compile(
    r"\b(visa|card|payment|merchant|chargeback|dispute|transaction|"
    r"refund|charge|bank|credit|debit|fraud|identity theft|cash)\b",
    re.IGNORECASE,
)


def infer_domain(ticket: SupportTicket) -> str:
    """Infer domain from ticket content when company field is empty/None."""
    text = f"{ticket.issue} {ticket.subject}"
    company = (ticket.company or "").strip().lower()

    if company in ("hackerrank",):
        return "hackerrank"
    if company in ("claude",):
        return "claude"
    if company in ("visa",):
        return "visa"

    hr_hits    = len(_HR_KEYWORDS.findall(text))
    claude_hits = len(_CLAUDE_KEYWORDS.findall(text))
    visa_hits   = len(_VISA_KEYWORDS.findall(text))

    best = max(hr_hits, claude_hits, visa_hits)
    if best == 0:
        return "cross-domain"
    if hr_hits == best:
        return "hackerrank"
    if claude_hits == best:
        return "claude"
    return "visa"


def heuristic_request_type(text: str) -> Tuple[str, float]:
    """Return (request_type, confidence) from keyword matching."""
    invalid_hits  = len(_INVALID_PATTERNS.findall(text))
    bug_hits      = len(_BUG_PATTERNS.findall(text))
    feature_hits  = len(_FEATURE_REQUEST_PATTERNS.findall(text))
    product_hits  = len(_PRODUCT_ISSUE_PATTERNS.findall(text))

    if invalid_hits > 0 and bug_hits == 0:
        return "invalid", 0.85
    if feature_hits > bug_hits and feature_hits > product_hits:
        conf = min(0.9, 0.5 + feature_hits * 0.1)
        return "feature_request", conf
    if bug_hits > product_hits:
        conf = min(0.9, 0.5 + bug_hits * 0.1)
        return "bug", conf
    if product_hits > 0:
        conf = min(0.85, 0.5 + product_hits * 0.08)
        return "product_issue", conf
    return "product_issue", 0.4                               


def classify_ticket(
    ticket: SupportTicket,
    best_chunk_category: str = "",
    best_chunk_domain: str = "",
) -> ClassificationResult:
    """
    Stage-1 heuristic classifier.
    Returns a ClassificationResult. LLM refinement is done in agent.py if confidence < 0.6.
    """
    text = f"{ticket.issue} {ticket.subject}"

    domain = infer_domain(ticket) if not ticket.company else ticket.company.lower()
    if domain not in ("hackerrank", "claude", "visa"):
        content_domain = infer_domain(ticket)
        if content_domain not in ("cross-domain", "invalid"):
            domain = content_domain

    req_type, conf = heuristic_request_type(text)

    product_area = category_path_to_product_area(best_chunk_category, domain)

    _log.debug(
        "classify: domain=%s req_type=%s conf=%.2f product_area=%s",
        domain, req_type, conf, product_area,
    )
    return ClassificationResult(
        inferred_domain=domain,
        product_area=product_area,
        request_type=req_type,                          
        heuristic_confidence=conf,
    )
