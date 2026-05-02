"""
schema.py — Pydantic models for structured input/output validation.
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class Document(BaseModel):
    """Represents a single support document loaded from the corpus."""
    doc_id: str
    domain: str                              
    category_path: str                                         
    title: str
    text: str
    file_path: str                         


class Chunk(BaseModel):
    """A sliding-window chunk of a Document."""
    chunk_id: str                          
    doc_id: str
    domain: str
    category_path: str
    title: str
    text: str
    file_path: str
    chunk_index: int


class RetrievedChunk(BaseModel):
    """A chunk returned from retrieval with its similarity score."""
    chunk: Chunk
    score: float
    retrieval_method: str = "hybrid"                            


class SupportTicket(BaseModel):
    """A single row from the input CSV."""
    issue: str
    subject: str = ""
    company: str = ""

    @field_validator("subject", "company", mode="before")
    @classmethod
    def coerce_none(cls, v):
        if v is None or str(v).strip().lower() in ("none", "nan", ""):
            return ""
        return str(v).strip()

    @field_validator("issue", mode="before")
    @classmethod
    def coerce_issue(cls, v):
        if v is None:
            return ""
        return str(v).strip()


class LLMTicketResponse(BaseModel):
    """Parsed JSON object returned by the LLM for a replied ticket."""
    response: str
    product_area: str
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
    justification: str
    confidence: float = Field(ge=0.0, le=1.0)


class TicketOutput(BaseModel):
    """One row of the output CSV."""
    issue: str
    subject: str
    company: str
    response: str
    product_area: str
    status: Literal["replied", "escalated"]
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
    justification: str

    def to_csv_row(self) -> dict:
        return {
            "issue": self.issue,
            "subject": self.subject,
            "company": self.company,
            "response": self.response,
            "product_area": self.product_area,
            "status": self.status,
            "request_type": self.request_type,
            "justification": self.justification,
        }


class EscalationResult(BaseModel):
    """Result produced by the safety engine when a ticket must be escalated."""
    should_escalate: bool
    reason: str
    is_injection: bool = False
    is_adversarial: bool = False


class ClassificationResult(BaseModel):
    """Output of the heuristic + LLM classifier."""
    inferred_domain: str                                                       
    product_area: str
    request_type: Literal["product_issue", "feature_request", "bug", "invalid"]
    heuristic_confidence: float       
