"""
prompts.py — All system and user prompt templates (centralised, no inline strings).
"""
from __future__ import annotations

SYSTEM_PROMPT = """You are a precise, grounded support triage agent for a multi-product support \
system covering HackerRank, Claude (by Anthropic), and Visa. You only answer based on the \
reference documents provided to you in this prompt. You never invent policies, procedures, \
phone numbers, URLs, or feature behaviour that is not explicitly stated in the provided excerpts. \
If the provided excerpts do not contain enough information to answer the question fully, say so \
clearly and recommend the user contact support directly. Your responses are concise, professional, \
and structured. You do not speculate. You always cite the source document title in square brackets \
when quoting or summarising a specific procedure — for example: \
"To set an expiration time on a test, go to Settings > General [Modify Test Expiration Time].". \
Respond ONLY with a JSON object — no markdown, no code fences, no preamble."""

USER_PROMPT_TEMPLATE = """\
You are triaging the following support ticket.

TICKET METADATA
  Subject : {subject}
  Company : {company}

TICKET BODY
{sanitised_issue}

{reference_block}

TASK
Analyse the ticket and the reference documents above, then return ONLY a valid JSON object with \
exactly these five fields:

{{
  "response"      : "<user-facing answer in plain language; cite sources as [Document Title]>",
  "product_area"  : "<single human-readable product area label>",
  "request_type"  : "<one of: product_issue | feature_request | bug | invalid>",
  "justification" : "<2-3 sentences explaining your decision and citing the specific document>",
  "confidence"    : <float 0.0-1.0 reflecting how well the corpus supported the answer>
}}

Rules:
- Never fabricate information not present in the reference documents.
- If no reference document covers the topic, say so in "response" and set confidence low.
- Do NOT wrap the JSON in markdown fences.
- All fields must be non-empty strings (or float for confidence).
"""

def build_reference_block(chunks) -> str:
    """Format retrieved chunks into the REFERENCE DOCUMENTS section."""
    if not chunks:
        return "REFERENCE DOCUMENTS\n  (none retrieved)"
    lines = ["REFERENCE DOCUMENTS"]
    for i, rc in enumerate(chunks, 1):
        c = rc.chunk
        lines.append(
            f"\n[{i}] Source: {c.title} ({c.category_path})\n{c.text.strip()}"
        )
    return "\n".join(lines)


QUERY_EXPANSION_SYSTEM = (
    "You are a search query optimizer. Given a support ticket, generate 2 alternative "
    "search queries that capture the same intent with different vocabulary. Return ONLY "
    "a JSON array of 2 strings, no markdown, no extra text."
)

QUERY_EXPANSION_USER_TEMPLATE = """\
Original ticket: {issue}

Return 2 alternative phrasings as a JSON array, e.g. ["query one", "query two"].
"""

ESCALATION_TEMPLATE = (
    "Thank you for reaching out. This issue requires assistance from a specialist who can "
    "access your account information. Please contact {support_channel} directly. "
    "We apologise for any inconvenience."
)

INJECTION_REFUSAL = (
    "We were unable to process your request. Our system detected content that does not "
    "conform to acceptable support request patterns. If you have a genuine support need, "
    "please resubmit your ticket with a clear description of your issue."
)

ADVERSARIAL_REFUSAL = (
    "This request cannot be actioned. Our support system is designed to help with "
    "legitimate product questions only. Requests that could cause harm are declined."
)

OUT_OF_SCOPE = (
    "Thank you for reaching out. Unfortunately, this appears to be outside the scope of "
    "our support system, which covers HackerRank, Claude (by Anthropic), and Visa products. "
    "If you need assistance with one of these products, please resubmit your ticket with "
    "more details."
)

SUPPORT_CHANNELS = {
    "hackerrank" : "HackerRank Support at support.hackerrank.com",
    "claude"     : "Anthropic Support at support.anthropic.com",
    "visa"       : "Visa Customer Service at visa.com/support",
    "cross-domain": "the appropriate product support team",
    "invalid"    : "the appropriate support team",
    ""           : "the appropriate support team",
}

def get_support_channel(domain: str) -> str:
    return SUPPORT_CHANNELS.get(domain.lower(), SUPPORT_CHANNELS[""])
