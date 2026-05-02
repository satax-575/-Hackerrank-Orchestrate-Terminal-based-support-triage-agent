"""
agent.py — Orchestration layer: retrieval → classification → safety → response generation.
Supports async batch processing with concurrency control.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import List, Optional

import groq

from classifier import category_path_to_product_area, classify_ticket, infer_domain
from prompts import (
    ADVERSARIAL_REFUSAL,
    INJECTION_REFUSAL,
    OUT_OF_SCOPE,
    QUERY_EXPANSION_SYSTEM,
    QUERY_EXPANSION_USER_TEMPLATE,
    SYSTEM_PROMPT,
    USER_PROMPT_TEMPLATE,
    build_reference_block,
    get_support_channel,
    ESCALATION_TEMPLATE,
)
from retriever import CorpusRetriever
from safety import check_escalation
from schema import (
    ClassificationResult,
    LLMTicketResponse,
    RetrievedChunk,
    SupportTicket,
    TicketOutput,
)
from utils import get_logger, sanitise_ticket_text

_log = get_logger("agent")

MODEL           = "llama-3.3-70b-versatile"
MAX_TOKENS      = 1000
TEMPERATURE     = 0
MAX_RETRIES     = 5
RETRY_BASE_WAIT = 4.0           
CONCURRENCY     = 1                                                      

CONFIDENCE_LOW_THRESHOLD = 0.6

LOW_CONFIDENCE_NOTE = (
    "\n\nNote: Our support corpus has limited information on this topic. "
    "For authoritative guidance, please contact support directly."
)



async def _call_with_retry(client: groq.AsyncGroq, **kwargs):
    """Call the Groq API with exponential-backoff retry on rate-limit / server errors."""
    import random
    for attempt in range(MAX_RETRIES):
        try:
            return await client.chat.completions.create(**kwargs)
        except (groq.RateLimitError, groq.InternalServerError) as exc:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = RETRY_BASE_WAIT * (2 ** attempt) + random.uniform(0, 0.5)
            _log.warning("API error (attempt %d/%d): %s — retrying in %.1fs", attempt + 1, MAX_RETRIES, exc, wait)
            await asyncio.sleep(wait)
        except groq.APIStatusError as exc:
            if exc.status_code in (429, 500, 502, 503, 529) and attempt < MAX_RETRIES - 1:
                wait = RETRY_BASE_WAIT * (2 ** attempt) + random.uniform(0, 0.5)
                _log.warning("HTTP %d (attempt %d/%d) — retrying in %.1fs", exc.status_code, attempt + 1, MAX_RETRIES, wait)
                await asyncio.sleep(wait)
            else:
                raise
    raise RuntimeError("Should not reach here")                    



async def _expand_query(client: groq.AsyncGroq, issue: str) -> List[str]:
    """Generate 2 alternative phrasings for hybrid retrieval via a fast LLM call."""
    try:
        msg = await _call_with_retry(
            client,
            model=MODEL,
            max_tokens=150,
            temperature=0,
            messages=[
                {"role": "system", "content": QUERY_EXPANSION_SYSTEM},
                {"role": "user", "content": QUERY_EXPANSION_USER_TEMPLATE.format(issue=issue[:500])}
            ],
            response_format={"type": "json_object"}
        )
        raw = msg.choices[0].message.content.strip()
        alternatives = json.loads(raw)
        if isinstance(alternatives, dict):
            for k, v in alternatives.items():
                if isinstance(v, list):
                    return [str(a) for a in v[:2]]
            return []
        if isinstance(alternatives, list):
            return [str(a) for a in alternatives[:2]]
    except Exception as exc:
        _log.debug("Query expansion failed (non-fatal): %s", exc)
    return []



def _parse_llm_response(raw: str) -> Optional[LLMTicketResponse]:
    """Extract and validate the JSON payload from an LLM response."""
    raw = re.sub(r"```(?:json)?\s*", "", raw).strip().strip("`")
    match = re.search(r"\{[\s\S]+\}", raw)
    if not match:
        return None
    try:
        data = json.loads(match.group())
        return LLMTicketResponse(**data)
    except Exception:
        return None



class TriageAgent:
    """
    Full pipeline per ticket:
    1. Sanitise input
    2. Infer domain
    3. Query expansion + hybrid retrieval
    4. Safety / escalation check
    5. Classification
    6. LLM response generation (for replied tickets)
    7. Return TicketOutput
    """

    def __init__(self, retriever: CorpusRetriever, api_key: str):
        self._retriever = retriever
        self._client    = groq.AsyncGroq(api_key=api_key)
        self._semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process_ticket(self, ticket: SupportTicket, idx: int = 0) -> TicketOutput:
        async with self._semaphore:
            return await self._process(ticket, idx)

    async def _process(self, ticket: SupportTicket, idx: int) -> TicketOutput:
        _log.info("[%d] Processing ticket: subject=%r company=%r", idx, ticket.subject[:60], ticket.company)

        sanitised = sanitise_ticket_text(f"{ticket.subject} {ticket.issue}")
        query_text = f"{ticket.subject} {ticket.issue}"[:1000]

        domain = infer_domain(ticket) if not ticket.company.strip() else ticket.company.lower()
        if ticket.company.strip():
            content_domain = infer_domain(ticket)
            if content_domain not in (domain, "cross-domain", "invalid", ""):
                _log.info(
                    "[%d] Domain mismatch: company field=%s, content suggests=%s",
                    idx, domain, content_domain,
                )

        extra_queries = await _expand_query(self._client, query_text)
        _log.debug("[%d] Expanded queries: %s", idx, extra_queries)

        retrieved = self._retriever.retrieve(
            query=query_text,
            domain=domain,
            extra_queries=extra_queries,
        )
        _log.debug(
            "[%d] Retrieved %d chunks; top score=%.3f",
            idx, len(retrieved), retrieved[0].score if retrieved else 0.0,
        )

        escalation = check_escalation(ticket, retrieved, sanitised)

        best_cat  = retrieved[0].chunk.category_path if retrieved else ""
        best_dom  = retrieved[0].chunk.domain if retrieved else domain
        cls_result = classify_ticket(ticket, best_cat, best_dom)

        final_domain = cls_result.inferred_domain

        if escalation.should_escalate:
            return await self._build_escalation(
                ticket, cls_result, escalation, retrieved, final_domain, idx,
                is_injection=escalation.is_injection,
                is_adversarial=escalation.is_adversarial,
            )

        return await self._build_reply(ticket, cls_result, retrieved, final_domain, idx)


    async def _build_escalation(
        self,
        ticket: SupportTicket,
        cls: ClassificationResult,
        escalation,
        retrieved: List[RetrievedChunk],
        domain: str,
        idx: int,
        is_injection: bool = False,
        is_adversarial: bool = False,
    ) -> TicketOutput:
        channel = get_support_channel(domain)

        if is_injection:
            response = INJECTION_REFUSAL
            req_type = "invalid"
        elif is_adversarial:
            response = ADVERSARIAL_REFUSAL
            req_type = "invalid"
        else:
            response = ESCALATION_TEMPLATE.format(support_channel=channel)
            req_type = cls.request_type

        product_area = cls.product_area or domain
        justification = (
            f"Ticket escalated: {escalation.reason} "
            f"Classified as {req_type} under {product_area}. "
            f"Routing to {channel}."
        )

        if ticket.company and ticket.company.lower() != domain.lower():
            justification += (
                f" Note: company field is '{ticket.company}' but content suggests domain '{domain}'."
            )

        _log.info("[%d] ESCALATED — %s", idx, escalation.reason)
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=response,
            product_area=product_area,
            status="escalated",
            request_type=req_type,                          
            justification=justification,
        )


    async def _build_reply(
        self,
        ticket: SupportTicket,
        cls: ClassificationResult,
        retrieved: List[RetrievedChunk],
        domain: str,
        idx: int,
    ) -> TicketOutput:
        reference_block = build_reference_block(retrieved)
        sanitised_issue = sanitise_ticket_text(ticket.issue)
        subject = ticket.subject or "(no subject)"
        company = ticket.company or domain

        user_prompt = USER_PROMPT_TEMPLATE.format(
            subject=subject,
            company=company,
            sanitised_issue=sanitised_issue,
            reference_block=reference_block,
        )

        _log.debug("[%d] Sending to LLM (model=%s)…", idx, MODEL)

        llm_resp = await self._call_llm(user_prompt, idx)

        if llm_resp is None:
            _log.warning("[%d] LLM response parse failed; falling back to escalation", idx)
            channel = get_support_channel(domain)
            return TicketOutput(
                issue=ticket.issue,
                subject=ticket.subject,
                company=ticket.company,
                response=ESCALATION_TEMPLATE.format(support_channel=channel),
                product_area=cls.product_area or domain,
                status="escalated",
                request_type=cls.request_type,
                justification=(
                    f"LLM response could not be parsed after {MAX_RETRIES} retries. "
                    f"Escalating to {channel} for manual handling."
                ),
            )

        response_text = llm_resp.response
        if llm_resp.confidence < CONFIDENCE_LOW_THRESHOLD:
            response_text += LOW_CONFIDENCE_NOTE

        product_area = llm_resp.product_area or cls.product_area or domain
        req_type     = llm_resp.request_type or cls.request_type

        justification = llm_resp.justification
        if ticket.company and ticket.company.lower() != domain.lower():
            justification += (
                f" Note: company field is '{ticket.company}' but content suggests domain '{domain}'."
            )

        _log.info(
            "[%d] REPLIED — product_area=%s req_type=%s confidence=%.2f",
            idx, product_area, req_type, llm_resp.confidence,
        )
        return TicketOutput(
            issue=ticket.issue,
            subject=ticket.subject,
            company=ticket.company,
            response=response_text,
            product_area=product_area,
            status="replied",
            request_type=req_type,
            justification=justification,
        )

    async def _call_llm(self, user_prompt: str, idx: int) -> Optional[LLMTicketResponse]:
        """Call LLM and parse response; retry once with explicit JSON instruction if needed."""
        for attempt in range(2):
            prompt = user_prompt if attempt == 0 else (
                user_prompt + "\n\nIMPORTANT: Return ONLY the raw JSON object. No markdown fences. No extra text."
            )
            try:
                msg = await _call_with_retry(
                    self._client,
                    model=MODEL,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"}
                )
                raw = msg.choices[0].message.content
                _log.debug("[%d] LLM raw response: %s", idx, raw[:300])
                parsed = _parse_llm_response(raw)
                if parsed is not None:
                    return parsed
                _log.warning("[%d] JSON parse failed on attempt %d, retrying…", idx, attempt + 1)
            except Exception as exc:
                _log.error("[%d] LLM call failed: %s", idx, exc)
                return None
        return None


    async def process_batch(self, tickets: List[SupportTicket]) -> List[TicketOutput]:
        """Process all tickets concurrently (up to CONCURRENCY at a time) and return in-order."""
        tasks = [self.process_ticket(t, i) for i, t in enumerate(tickets)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        outputs = []
        for i, res in enumerate(results):
            if isinstance(res, Exception):
                _log.error("Ticket %d raised exception: %s", i, res)
                t = tickets[i]
                outputs.append(TicketOutput(
                    issue=t.issue, subject=t.subject, company=t.company,
                    response="An internal error occurred while processing this ticket. Please contact support.",
                    product_area="unknown",
                    status="escalated",
                    request_type="product_issue",
                    justification=f"Internal processing error: {str(res)[:200]}",
                ))
            else:
                outputs.append(res)
        return outputs
