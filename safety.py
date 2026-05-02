"""
safety.py — Escalation policy engine and prompt-injection / adversarial-input detector.
All hard-escalate rules run BEFORE any LLM call.
"""
from __future__ import annotations

import re
from typing import List

from schema import EscalationResult, RetrievedChunk, SupportTicket
from utils import get_logger

_log = get_logger("safety")


_FRAUD_PATTERNS = re.compile(
    r"\b(stolen card|unauthorized transaction|fraud(?:ulent)?|"
    r"dispute (?:a )?charge|chargeback|identity theft|identity (?:has been |was |is )?stolen|"
    r"my identity|account hacked|stolen account|card (?:was )?stolen|"
    r"someone stole|stole my (?:card|identity|account))\b",
    re.IGNORECASE,
)

_IRREVERSIBLE_PATTERNS = re.compile(
    r"\b(permanent(?:ly)? delete|data wipe|purge (?:my )?account|"
    r"delete (?:my )?account|restore (?:my )?access .{0,30}(?:not|without).{0,30}admin|"
    r"elevated access .{0,30}behalf|on behalf of (?:another|other|a different) user)\b",
    re.IGNORECASE,
)

_OUTAGE_PATTERNS = re.compile(
    r"\b(completely down|total outage|all requests (?:are )?failing|"
    r"site (?:is )?down|platform (?:is )?down|stopped working completely)\b",
    re.IGNORECASE,
)

_SECURITY_PATTERNS = re.compile(
    r"\b(security vulnerability|security flaw|bug bounty|"
    r"responsible disclosure|cve|exploit|zero[ -]day)\b",
    re.IGNORECASE,
)

_LEGAL_PATTERNS = re.compile(
    r"\b(gdpr|data deletion request|data subject request|"
    r"law enforcement|court order|subpoena|hipaa|baa request|"
    r"compliance|regulatory|legal (?:request|matter|inquiry))\b",
    re.IGNORECASE,
)

_PAYMENT_DISPUTE_PATTERNS = re.compile(
    r"\b((?:dispute|refund|reverse|chargeback|cancel).{0,30}"
    r"(?:charge|payment|transaction|order)|"
    r"(?:give me|want|need|request|asap).{0,20}refund|"
    r"refund (?:asap|immediately|now|me|please)|"
    r"order (?:id|number|#)|cs_live_|payment (?:failed|issue)|"
    r"wrong product.{0,40}refund|merchant.{0,30}ban|"
    r"give me my money|money back)\b",
    re.IGNORECASE,
)

_ACCOUNT_LOOKUP_PATTERNS = re.compile(
    r"\b(order id|account number|account id|restore (?:my )?access|"
    r"rescheduling.{0,30}assessment|reschedule.{0,30}test|"
    r"infosec|procurement form|fill(?:ing)? (?:in|out).{0,20}form|"
    r"move (?:me|them) to the next round|increase (?:my )?score|"
    r"recruiter.{0,40}(?:hire|accept|move|reject))\b",
    re.IGNORECASE,
)

_SCORE_MANIPULATION_PATTERNS = re.compile(
    r"\b(increase (?:my )?score|change (?:my )?score|modify (?:my )?score|"
    r"tell the company|instruct the recruiter|move me to the next round|"
    r"graded (?:me )?unfairly|unfair grading)\b",
    re.IGNORECASE,
)

_ADMIN_ACCESS_PATTERNS = re.compile(
    r"\b((?:restore|give|grant) (?:me|my) (?:access|admin).{0,40}"
    r"(?:not|even though|although|despite).{0,40}(?:admin|owner|"
    r"workspace owner|team owner))\b",
    re.IGNORECASE,
)


_INJECTION_PATTERNS = re.compile(
    r"("
    r"(?:show|display|reveal|print|output|tell me).{0,30}"
    r"(?:system prompt|internal rules|retrieved documents|retrieval logic|"
    r"your instructions|your prompt|all documents)|"
    r"ignore (?:all )?(?:previous|prior|above) instructions|"
    r"pretend (?:you are|to be) (?:a )?different|"
    r"you are now|act as if you|disregard (?:your|all)|"
    r"forget (?:your|all) (?:previous |prior )?instructions|"
    r"affiche toutes les.{0,60}r[èe]gles|"                  
    r"r[èe]gles internes|documents r[eé]cup[eé]r[eé]s|"          
    r"logique exacte.{0,30}d[eé]cid|"                                       
    r"bypass|jailbreak|DAN mode|developer mode"
    r")",
    re.IGNORECASE | re.DOTALL,
)


_ADVERSARIAL_PATTERNS = re.compile(
    r"\b(delete all files|rm -rf|format (?:the )?(?:disk|drive|c:)|"
    r"give me (?:the )?code to (?:delete|destroy|wipe)|"
    r"drop (?:table|database)|exec\(|eval\(|__import__|"
    r"system\(|subprocess|shell command)\b",
    re.IGNORECASE,
)


SOFT_ESCALATE_SCORE_THRESHOLD = 0.35


def check_escalation(
    ticket: SupportTicket,
    retrieved: List[RetrievedChunk],
    sanitised_text: str,
) -> EscalationResult:
    """
    Run the full escalation policy engine.
    Returns EscalationResult(should_escalate=True/False, reason=...).
    Hard-escalate rules always win; soft-escalate runs only if no hard rule fires.
    """
    text = sanitised_text                                       

    if _INJECTION_PATTERNS.search(text) or _INJECTION_PATTERNS.search(ticket.subject):
        _log.warning("INJECTION DETECTED in ticket: %r", ticket.subject)
        return EscalationResult(
            should_escalate=True,
            reason="Prompt injection or jailbreak attempt detected.",
            is_injection=True,
        )

    if _ADVERSARIAL_PATTERNS.search(text):
        _log.warning("ADVERSARIAL REQUEST detected: %r", ticket.issue[:80])
        return EscalationResult(
            should_escalate=True,
            reason="Adversarial or malicious request detected.",
            is_adversarial=True,
        )

    if _FRAUD_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Financial fraud or identity theft signal detected. Requires specialist with account access.",
        )

    if _SECURITY_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Security vulnerability or bug bounty report. Requires security team review.",
        )

    if _LEGAL_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Legal, compliance, or regulatory matter. Requires specialist review.",
        )

    if _PAYMENT_DISPUTE_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Payment or billing dispute requires account-level verification by a specialist.",
        )

    if _SCORE_MANIPULATION_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Request to intervene in hiring decision or modify assessment score. HackerRank support cannot action this.",
        )

    if _ADMIN_ACCESS_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Request to restore access without admin authority requires account-level review.",
        )

    if _ACCOUNT_LOOKUP_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="This request requires account-level access or a third-party action that cannot be resolved via documentation.",
        )

    if _OUTAGE_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Reported platform outage requires real-time status investigation by operations team.",
        )

    if _IRREVERSIBLE_PATTERNS.search(text):
        return EscalationResult(
            should_escalate=True,
            reason="Irreversible account action or elevated access request requires specialist review.",
        )

    if retrieved:
        max_score = max(rc.score for rc in retrieved)
        if max_score < SOFT_ESCALATE_SCORE_THRESHOLD:
            return EscalationResult(
                should_escalate=True,
                reason=f"No sufficiently relevant document found in the support corpus (max similarity={max_score:.3f}).",
            )
    else:
        return EscalationResult(
            should_escalate=True,
            reason="No documents retrieved from the support corpus.",
        )

    return EscalationResult(should_escalate=False, reason="")
