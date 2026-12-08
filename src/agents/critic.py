"""Critic agent — evaluates drafts for citation support, coverage, numeric accuracy, and relevance.

Runs after the Writer in a bounded revision loop:
    Writer --> Critic --> (approved or max_revisions reached) --> END
                      --> (needs revision) --> Writer

Enforces:
- Strict numeric & superlative verification against cited chunks
- ``citation_coverage`` (cited factual sentences / total factual sentences)
- ``citation_support_rate`` (supported claims / total cited claims)
- Configurable minimum gates (default coverage >= 0.8, support >= 0.85)
- Relevance check flagging off-topic sections/claims (``type="off_topic"``)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
from typing import Any, Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from src.agents.writer import strip_references_section
from src.config import settings
from src.state import EvidenceChunk, ResearchState
from src.utils.aspects import (
    _ASPECT_KEYWORDS,
    has_primary_empirical_accuracy_source,
    is_comparison_query,
)
from src.utils.cache import get_cache
from src.utils.chunk_ranker import log_evidence_depth, tokenize
from src.utils.llm import build_chat_model, invoke_llm, track_llm_node

logger = logging.getLogger(__name__)

_CITE_TOKEN_RE = re.compile(r"\[([^\[\]\n()]+)\](?!\()")
_CHUNK_OR_SOURCE_RE = re.compile(r"^(S\d+)(?:-C(\d+))?$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMERIC_OR_PERCENT_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?")
_ABSOLUTE_SUPERLATIVE_RE = re.compile(
    r"\b(?:always|never|consistently\s+outperforms|universally|every\s+case|100%\s+consensus)\b",
    re.I,
)
_LIMITATIONS_OR_CONFLICTS_RE = re.compile(
    r"(?ims)^##\s+(?:Limitations\s*&\s*Gaps|Conflicting\s+Views|References)\b.*?(?=^##\s+|\Z)"
)

_CRITIC_PROMPT = """\
You are a rigorous Research Critic reviewing a draft research report.

Original research query:
{query}

--- DRAFT REPORT ---
{draft}
--- END DRAFT ---

--- CITED EVIDENCE CHUNKS ---
{cited_evidence_text}
--- END CITED EVIDENCE ---

Evaluate the draft carefully:
1. Check every claim that has a citation [Sx] or [Sx-Cy] against the CITED EVIDENCE CHUNKS above.
   Mark each cited claim as "supported", "partial", or "unsupported".
2. STRICT NUMERIC & SUPERLATIVE CHECK:
   For every claim containing a number, percentage (e.g. "90%"), or comparative superlative
   ("always", "consistently outperforms"), verify the literal figure or direct entailment appears
   in the cited chunk text. If NOT present or entailed, mark that claim "unsupported" and flag it.
3. RELEVANCE & EXECUTIVE SUMMARY LEAD CHECK:
   - Flag any section or claim that is NOT relevant to the user's query (e.g. an unrelated EU AI Act
     timeline in a RAG vs fine-tuning technical comparison) with type "off_topic".
   - The FIRST paragraph of ## Executive Summary MUST directly answer the core research query;
     flag summaries opening with a narrow tangent or isolated attack statistic as "weak_structure".
4. ASPECT COVERAGE, ONE-SIDED CLAIMS & SOURCE FIT:
   - Every required aspect of the query must be covered or explained in Limitations & Gaps ("missing_coverage").
   - Flag claims asserting a benefit or safety property of one approach without the counterpart risk
     present in the evidence (e.g. fine-tuning prevents document manipulation while ignoring training-data
     poisoning) with type "one_sided_claim".
   - Verify source citation fit: a narrow single-domain case study must NOT back a broad general claim,
     and cited chunks must match the specific claim topic ("source_mismatch").
5. Identify concrete issues across these types:
   - "unsupported_claim": claim goes beyond or lacks evidence in the cited chunk
   - "bad_citation": citation ID is missing, mismatched, uncited factual paragraph, or irrelevant chunk
   - "source_mismatch": cited source scope/topic does not fit the claim (e.g. narrow case study backing general claim)
   - "one_sided_claim": states benefit/safety of one approach omitting counterpart risk present in evidence
   - "missing_coverage": important aspect of the query is missing
   - "weak_structure": unclear organization, poor lead summary, or violates formatting expectations
   - "contradiction": claim contradicts another cited source or internal statement (including Limitations contradicting body)
   - "off_topic": section or claim does not address the user's query
6. Assign an overall_score from 1 to 10.
7. Set verdict to "approve" ONLY if there are zero unsupported numeric/superlative claims,
   zero off-topic sections, zero one-sided claims, zero source mismatches, full required-aspect coverage,
   high citation coverage, and strong support; otherwise set "revise"."""


# ── Pydantic Structured Output Models ────────────────────────


class CritiqueIssue(BaseModel):
    """A specific actionable issue identified in the report draft."""

    type: Literal[
        "unsupported_claim",
        "bad_citation",
        "source_mismatch",
        "one_sided_claim",
        "missing_coverage",
        "weak_structure",
        "contradiction",
        "off_topic",
    ]
    location: str = Field(description="Section heading or short quote where the issue occurs")
    explanation: str = Field(description="Why this is a problem")
    suggested_fix: str = Field(description="Concrete, targeted fix for the Writer")


class ClaimSupportCheck(BaseModel):
    """Support verification for a single cited claim in the draft."""

    claim: str = Field(description="Short summary of the claim in the draft")
    cited_ids: list[str] = Field(
        default_factory=list,
        description="Citation IDs attached to this claim (e.g. ['S1-C2'] or ['S1'])",
    )
    support: Literal["supported", "partial", "unsupported"]
    reason: str = Field(default="", description="Brief justification from the chunk text")


class CritiqueOutput(BaseModel):
    """Structured output returned by the Critic LLM."""

    overall_score: int = Field(ge=0, le=10)
    verdict: Literal["approve", "revise", "error"]
    issues: list[CritiqueIssue] = Field(default_factory=list)
    claim_checks: list[ClaimSupportCheck] = Field(default_factory=list)


# ── Helpers ──────────────────────────────────────────────────


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini Flash LLM instance for structured critique."""
    return build_chat_model(model=model, temperature=0.1, max_output_tokens=2048)


def extract_cited_chunks_for_draft(
    draft: str,
    evidence: dict[str, dict],
    analysis: dict | None = None,
    max_chunks_per_source: int = 3,
) -> tuple[list[str], list[str]]:
    """Extract only the EvidenceChunk IDs cited by ``draft`` to keep prompts compact."""
    body = strip_references_section(draft)
    cited_chunks: list[str] = []
    cited_sources: list[str] = []
    seen_chunks: set[str] = set()
    seen_sources: set[str] = set()

    analysis_chunks_by_source: dict[str, list[str]] = {}
    if isinstance(analysis, dict):
        for finding in analysis.get("key_findings", []):
            for cid in finding.get("cited_chunk_ids") or []:
                sid = str(cid).split("-")[0]
                analysis_chunks_by_source.setdefault(sid, []).append(cid)

    for match in _CITE_TOKEN_RE.finditer(body):
        for raw_token in match.group(1).split(","):
            token = raw_token.strip()
            m = _CHUNK_OR_SOURCE_RE.match(token)
            if not m:
                continue
            sid = m.group(1)
            if sid not in seen_sources:
                seen_sources.add(sid)
                cited_sources.append(sid)

            if m.group(2) is not None:
                if token in evidence and token not in seen_chunks:
                    seen_chunks.add(token)
                    cited_chunks.append(token)
            else:
                preferred = [
                    cid for cid in analysis_chunks_by_source.get(sid, []) if cid in evidence
                ]
                if not preferred:
                    preferred = [
                        cid
                        for cid in sorted(evidence.keys())
                        if evidence[cid].get("source_id") == sid
                    ][:max_chunks_per_source]
                for cid in preferred:
                    if cid not in seen_chunks:
                        seen_chunks.add(cid)
                        cited_chunks.append(cid)

    return cited_chunks, cited_sources


def compute_citation_support_rate(
    claim_checks: list[ClaimSupportCheck],
    cited_source_ids: list[str],
    verdict: str,
) -> float:
    """Compute ``supported_claims / total_cited_claims`` in ``[0.0, 1.0]``."""
    cited_checks = [c for c in claim_checks if c.cited_ids] or list(claim_checks)
    if not cited_checks:
        return 1.0 if (verdict == "approve" and cited_source_ids) else 0.0
    supported = sum(1 for c in cited_checks if c.support == "supported")
    return round(supported / len(cited_checks), 4)


def _extract_factual_sentences(draft_body: str) -> list[str]:
    """Extract factual body sentences (excluding headings, meta sections, and notices)."""
    prose = _LIMITATIONS_OR_CONFLICTS_RE.sub("", draft_body)
    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(prose):
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("#", "---", "```", "*Report generation")):
            continue
        if len(s.split()) < 4:
            continue
        sentences.append(s)
    return sentences


def compute_citation_coverage(draft_body: str) -> float:
    """Compute share of factual sentences containing at least one ``[Sx]`` / ``[Sx-Cy]`` citation."""
    sentences = _extract_factual_sentences(draft_body)
    if not sentences:
        return 0.0
    cited = sum(
        1
        for s in sentences
        if any(
            _CHUNK_OR_SOURCE_RE.match(tok.strip())
            for m in _CITE_TOKEN_RE.finditer(s)
            for tok in m.group(1).split(",")
        )
    )
    return round(cited / len(sentences), 4)


def _find_uncited_factual_paragraphs(draft_body: str) -> list[str]:
    """Find paragraphs with >= 2 factual sentences and zero citations."""
    prose = _LIMITATIONS_OR_CONFLICTS_RE.sub("", draft_body)
    uncited: list[str] = []
    for block in re.split(r"\n{2,}", prose):
        b = block.strip()
        if not b or b.startswith(("#", "---", "```")):
            continue
        sents = _extract_factual_sentences(b)
        if len(sents) < 2:
            continue
        has_cite = any(
            _CHUNK_OR_SOURCE_RE.match(tok.strip())
            for m in _CITE_TOKEN_RE.finditer(b)
            for tok in m.group(1).split(",")
        )
        if not has_cite:
            uncited.append(b[:140])
    return uncited


def _find_off_topic_sections(draft_body: str, query: str) -> list[tuple[str, str]]:
    """Detect body sections that appear unrelated to the user's research query."""
    query_tokens = set(tokenize(query))
    if len(query_tokens) < 2:
        return []

    prose = _LIMITATIONS_OR_CONFLICTS_RE.sub("", strip_references_section(draft_body))
    off_topic: list[tuple[str, str]] = []
    for match in re.finditer(r"(?ims)^(#{2,3}\s+([^\n]+))\n(.*?)(?=^#{1,3}\s+|\Z)", prose):
        heading = match.group(2).strip()
        if heading.lower() in {"executive summary", "key findings", "detailed analysis"}:
            continue
        section_text = match.group(3).strip()
        if len(section_text.split()) < 15:
            continue
        sec_tokens = set(tokenize(f"{heading} {section_text}"))
        if not (query_tokens & sec_tokens):
            off_topic.append((heading, section_text[:120]))
    return off_topic


def _find_unsupported_numeric_claims(
    draft_body: str,
    evidence: dict[str, dict],
) -> list[tuple[str, list[str], str]]:
    """Verify cited sentences with percentages, metrics, or absolute superlatives."""
    violations: list[tuple[str, list[str], str]] = []

    for raw_sentence in _SENTENCE_SPLIT_RE.split(draft_body):
        sentence = raw_sentence.strip()
        if not sentence or sentence.startswith("#"):
            continue

        cited_tokens: list[str] = []
        for match in _CITE_TOKEN_RE.finditer(sentence):
            for tok in match.group(1).split(","):
                tok = tok.strip()
                if _CHUNK_OR_SOURCE_RE.match(tok):
                    cited_tokens.append(tok)

        if not cited_tokens:
            continue

        chunk_texts: list[str] = []
        for tok in cited_tokens:
            m = _CHUNK_OR_SOURCE_RE.match(tok)
            if not m:
                continue
            if m.group(2) is not None:
                if tok in evidence:
                    chunk_texts.append(str(evidence[tok].get("text", "")))
            else:
                sid = m.group(1)
                for raw in evidence.values():
                    if raw.get("source_id") == sid:
                        chunk_texts.append(str(raw.get("text", "")))

        if not chunk_texts:
            continue

        combined_chunk_text = " ".join(chunk_texts).lower()
        sentence_wo_cites = _CITE_TOKEN_RE.sub("", sentence)

        missing_nums: list[str] = []
        for num_match in _NUMERIC_OR_PERCENT_RE.finditer(sentence_wo_cites):
            num_token = num_match.group(0)
            is_pct = num_token.endswith("%")
            digits = num_token.rstrip("%").replace(",", "")
            if not is_pct and len(digits) == 4 and digits.startswith(("19", "20")):
                continue
            if not is_pct and len(digits) <= 1:
                continue
            if (
                num_token.lower() not in combined_chunk_text
                and digits.lower() not in combined_chunk_text
            ):
                missing_nums.append(num_token)

        abs_matches = _ABSOLUTE_SUPERLATIVE_RE.findall(sentence_wo_cites)
        missing_abs = [
            phrase for phrase in abs_matches if phrase.lower() not in combined_chunk_text
        ]

        if missing_nums or missing_abs:
            reasons = []
            if missing_nums:
                reasons.append(f"figure(s) {missing_nums} not found in cited chunk(s)")
            if missing_abs:
                reasons.append(
                    f"superlative/absolute phrasing {missing_abs} not in cited chunk(s)"
                )
            violations.append((sentence, cited_tokens, "; ".join(reasons)))

    return violations


def _find_exec_summary_drift(draft_body: str, query: str) -> str | None:
    """Flag Executive Summaries whose first paragraph does not directly answer the core query."""
    match = re.search(
        r"(?ims)^##\s+Executive\s+Summary\s*\n+(.*?)(?=^##\s+|\Z)",
        draft_body,
    )
    if not match:
        return None

    blocks = [b.strip() for b in re.split(r"\n{2,}", match.group(1).strip()) if b.strip()]
    if not blocks:
        return "Executive Summary has no opening paragraph."

    lead_para = _CITE_TOKEN_RE.sub("", blocks[0]).strip()
    generic_words = {"applications", "application", "domain", "specific", "guide", "overview", "system"}
    query_core = set(tokenize(query)) - generic_words
    if len(query_core) < 2:
        return None

    lead_tokens = set(tokenize(lead_para))
    overlap = query_core & lead_tokens
    if len(overlap) < min(2, len(query_core)):
        return (
            "Executive Summary opening paragraph does not directly address the core query subjects "
            f"({', '.join(sorted(query_core))})."
        )
    return None


def _find_missing_required_aspects(
    draft_body: str,
    required_aspects: list[str],
) -> list[str]:
    """Return required aspects absent from both body prose and Limitations explanations."""
    if not required_aspects:
        return []
    body_tokens = set(tokenize(strip_references_section(draft_body)))
    missing: list[str] = []
    for aspect in required_aspects:
        low = aspect.lower().strip()
        if not low:
            continue
        aspect_toks = set(tokenize(low))
        kw_pool = set(aspect_toks)
        for known, kws in _ASPECT_KEYWORDS.items():
            if low == known or (aspect_toks & set(tokenize(known))):
                kw_pool |= kws
        if not (body_tokens & kw_pool):
            missing.append(aspect)
    return missing


_SAFETY_BENEFIT_RE = re.compile(
    r"\b(?:prevents?|eliminates?|immune\s+to|avoids?|protects?\s+against|"
    r"no\s+risk\s+of|cannot\s+suffer|completely\s+safe)\b",
    re.IGNORECASE,
)
_GENERAL_SCOPE_RE = re.compile(
    r"\b(?:in\s+general|generally|across\s+all|across\s+industries|universally|"
    r"always|for\s+all|enterprise-wide|most\s+organizations|all\s+llm\s+applications|"
    r"definitively)\b",
    re.IGNORECASE,
)
_NARROW_STUDY_RE = re.compile(
    r"\b(?:case\s+study|single[- ](?:company|hospital|clinic|team|domain)|"
    r"our\s+deployment\s+at|customer\s+pilot|pilot\s+at)\b",
    re.IGNORECASE,
)
_MULTI_DOMAIN_RE = re.compile(
    r"\b(?:survey|multi-domain|across\s+\d+\s+benchmarks?|meta-analysis)\b",
    re.IGNORECASE,
)


def _find_one_sided_claims(
    draft_body: str,
    evidence: dict[str, dict],
) -> list[tuple[str, str]]:
    """Flag benefit/safety claims omitting counterpart risks present in retrieved evidence."""
    prose = _LIMITATIONS_OR_CONFLICTS_RE.sub("", strip_references_section(draft_body))
    all_ev_text = " ".join(str(ch.get("text", "")) for ch in evidence.values()).lower()
    if not all_ev_text:
        return []

    approach_risks: list[tuple[str, tuple[str, ...], str]] = [
        (
            "fine-tuning",
            ("training-data poisoning", "data poisoning", "poisoning", "backdoor", "catastrophic forgetting"),
            "training-data poisoning / forgetting risks",
        ),
        (
            "rag",
            ("prompt injection", "document manipulation", "poisoned document", "retrieval failure"),
            "prompt injection / document manipulation risks",
        ),
    ]

    flagged: list[tuple[str, str]] = []
    for block in re.split(r"\n{2,}", prose):
        para = block.strip()
        if not para or para.startswith("#"):
            continue
        para_low = para.lower()
        for raw_sent in _SENTENCE_SPLIT_RE.split(para):
            sent = raw_sent.strip()
            if not sent or not _SAFETY_BENEFIT_RE.search(sent):
                continue
            sent_low = sent.lower()
            for approach, risk_terms, label in approach_risks:
                if approach in sent_low or ("fine" in sent_low and approach == "fine-tuning"):
                    ev_has_risk = any(term in all_ev_text for term in risk_terms)
                    para_mentions_risk = any(term in para_low for term in risk_terms)
                    if ev_has_risk and not para_mentions_risk:
                        flagged.append(
                            (
                                sent[:140],
                                f"One-sided {approach} safety/benefit claim omits {label} documented in evidence.",
                            )
                        )
                        break
    return flagged


def _find_source_citation_mismatches(
    draft_body: str,
    sources: dict[str, dict],
    evidence: dict[str, dict],
) -> list[tuple[str, str]]:
    """Verify cited source scope & topic relevance match each specific claim."""
    if not sources and not evidence:
        return []

    prose = _LIMITATIONS_OR_CONFLICTS_RE.sub("", strip_references_section(draft_body))
    mismatches: list[tuple[str, str]] = []

    for raw_sent in _SENTENCE_SPLIT_RE.split(prose):
        sent = raw_sent.strip()
        if not sent or sent.startswith("#"):
            continue

        cited_tokens: list[str] = []
        cited_sids: list[str] = []
        for match in _CITE_TOKEN_RE.finditer(sent):
            for tok in match.group(1).split(","):
                tok = tok.strip()
                m = _CHUNK_OR_SOURCE_RE.match(tok)
                if m:
                    cited_tokens.append(tok)
                    if m.group(1) not in cited_sids:
                        cited_sids.append(m.group(1))

        if not cited_tokens:
            continue

        # Gather source titles + cited chunk texts
        cited_texts: list[str] = []
        narrow_flags: list[bool] = []
        for sid in cited_sids:
            src = sources.get(sid) or {}
            title = str(src.get("title", ""))
            cited_texts.append(title)
            src_chunks = [
                str(ev.get("text", ""))
                for cid, ev in evidence.items()
                if cid in cited_tokens or ev.get("source_id") == sid
            ]
            combined_src = f"{title} {' '.join(src_chunks)}"
            is_narrow = bool(_NARROW_STUDY_RE.search(combined_src)) and not bool(
                _MULTI_DOMAIN_RE.search(combined_src)
            )
            narrow_flags.append(is_narrow)

        for tok in cited_tokens:
            if tok in evidence:
                cited_texts.append(str(evidence[tok].get("text", "")))

        if _GENERAL_SCOPE_RE.search(sent) and narrow_flags and all(narrow_flags):
            mismatches.append(
                (
                    sent[:140],
                    "Broad universal/general claim is backed only by narrow case-study source(s).",
                )
            )
            continue

        if cited_texts:
            claim_no_cites = _CITE_TOKEN_RE.sub("", sent)
            claim_tokens = {
                t for t in tokenize(claim_no_cites) if not t.isdigit() and len(t) >= 3
            }
            ev_tokens = set(tokenize(" ".join(cited_texts)))
            if len(claim_tokens) >= 4 and not (claim_tokens & ev_tokens):
                mismatches.append(
                    (
                        sent[:140],
                        f"Cited source(s) {cited_sids} lack topical relevance to the claim.",
                    )
                )

    return mismatches


def _format_cited_evidence(chunk_ids: list[str], evidence: dict[str, dict]) -> str:
    """Format only the cited evidence chunks for the Critic prompt."""
    if not chunk_ids:
        return "No cited evidence chunks found in draft."
    parts: list[str] = []
    for cid in chunk_ids:
        raw = evidence.get(cid)
        if not raw:
            continue
        chunk = EvidenceChunk.from_dict(raw)
        parts.append(f"[{chunk.chunk_id}] (Source {chunk.source_id}): {chunk.text}")
    return "\n\n".join(parts) if parts else "No cited evidence chunks found in draft."


# ── Main Node Function ───────────────────────────────────────


async def critic(state: ResearchState) -> dict[str, Any]:
    """Critique the current report draft and decide whether to approve or revise."""
    query = state.get("query", "")
    report = state.get("report", "")
    sources = dict(state.get("sources") or {})
    evidence = dict(state.get("evidence") or {})
    analysis = state.get("analysis")
    draft_version = state.get("draft_version", 1)
    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", settings.research.max_revisions)

    if not report.strip():
        logger.warning("critic: empty report, returning error verdict and marking degraded")
        reason = "Critic received an empty report to review"
        return {
            "critique": reason,
            "critique_history": [
                {
                    "draft_version": draft_version,
                    "overall_score": 0,
                    "verdict": "error",
                    "issues": [],
                    "claim_checks": [],
                    "unsupported_claims": [],
                    "citation_support_rate": 0.0,
                    "citation_coverage": 0.0,
                    "error": reason,
                }
            ],
            "citation_support_rate": 0.0,
            "citation_coverage": 0.0,
            "degraded": True,
            "degraded_reasons": [reason],
            "errors": [f"critic: {reason}"],
            "status": "degraded",
            "next": "__end__",
        }

    draft_body = strip_references_section(report)
    cited_chunk_ids, cited_source_ids = extract_cited_chunks_for_draft(
        report, evidence=evidence, analysis=analysis
    )
    if evidence:
        log_evidence_depth("critic", sources, evidence, cited_chunk_ids, logger)
    cited_evidence_text = _format_cited_evidence(cited_chunk_ids, evidence)

    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )
    digest = hashlib.sha256(
        f"{query}|{draft_body}|{','.join(cited_chunk_ids)}".encode("utf-8")
    ).hexdigest()[:24]
    cache_key = f"critic:v2:{digest}"

    cached = await cache.get("llm", cache_key)
    with track_llm_node("critic") as tracker:
        if cached is not None:
            logger.info("critic: returning cached critique")
            critique_obj = CritiqueOutput.model_validate(cached)
        else:
            prompt = _CRITIC_PROMPT.format(
                query=query,
                draft=draft_body,
                cited_evidence_text=cited_evidence_text,
            )

            try:
                raw_result = await invoke_llm(
                    node="critic",
                    prompt=prompt,
                    build_llm=_build_llm,
                    structured_schema=CritiqueOutput,
                )
                if isinstance(raw_result, CritiqueOutput):
                    critique_obj = raw_result
                elif isinstance(raw_result, dict):
                    critique_obj = CritiqueOutput.model_validate(raw_result)
                else:
                    critique_obj = CritiqueOutput.model_validate(raw_result.model_dump())
                await cache.set("llm", cache_key, critique_obj.model_dump())
            except Exception as exc:
                logger.exception("critic: LLM/claim-check failed: %s", exc)
                if not tracker.delta.get("per_node_failures", {}).get("critic"):
                    tracker.record_node_failure("critic")
                reason = f"Critic verification failed: {exc}"
                cov = compute_citation_coverage(draft_body)
                return {
                    "critique": reason,
                    "critique_history": [
                        {
                            "draft_version": draft_version,
                            "overall_score": 0,
                            "verdict": "error",
                            "issues": [],
                            "claim_checks": [],
                            "unsupported_claims": [],
                            "citation_support_rate": 0.0,
                            "citation_coverage": cov,
                            "error": str(exc),
                        }
                    ],
                    "citation_support_rate": 0.0,
                    "citation_coverage": cov,
                    "degraded": True,
                    "degraded_reasons": [reason],
                    "errors": [f"critic: {exc}"],
                    "llm_stats": tracker.delta,
                    "status": "degraded",
                    "next": "__end__",
                }

    issues = list(critique_obj.issues)
    claim_checks = list(critique_obj.claim_checks)
    verdict = critique_obj.verdict
    unsupported_claims: list[dict[str, Any]] = [
        {"quote": chk.claim, "cited_ids": chk.cited_ids, "reason": chk.reason}
        for chk in claim_checks
        if chk.support == "unsupported"
    ]

    # ── 1. Deterministic numeric / superlative audit ─────────
    numeric_violations = _find_unsupported_numeric_claims(draft_body, evidence)
    if numeric_violations:
        verdict = "revise"
        for sentence, cited_ids, reason in numeric_violations:
            issues.append(
                CritiqueIssue(
                    type="unsupported_claim",
                    location=sentence[:120],
                    explanation=f"Unsupported numeric or superlative claim: {reason}",
                    suggested_fix="Replace with exact figures supported by the cited chunk or mark [Unsupported].",
                )
            )
            unsupported_claims.append(
                {"quote": sentence[:180], "cited_ids": cited_ids, "reason": reason}
            )
            matched_existing = False
            for chk in claim_checks:
                if any(cid in chk.cited_ids for cid in cited_ids) and chk.support == "supported":
                    chk.support = "unsupported"
                    chk.reason = reason
                    matched_existing = True
                    break
            if not matched_existing:
                claim_checks.append(
                    ClaimSupportCheck(
                        claim=sentence[:140],
                        cited_ids=cited_ids,
                        support="unsupported",
                        reason=reason,
                    )
                )

    # ── 2. Uncited factual paragraph & coverage metrics ──────
    uncited_paragraphs = _find_uncited_factual_paragraphs(draft_body)
    for para_preview in uncited_paragraphs:
        issues.append(
            CritiqueIssue(
                type="bad_citation",
                location=para_preview,
                explanation="Uncited factual paragraph with no [Sx] or [Sx-Cy] citations.",
                suggested_fix="Add supporting [Sx-Cy] citations for every factual sentence.",
            )
        )

    # ── 3. Off-topic relevance check ─────────────────────────
    for heading, snippet in _find_off_topic_sections(draft_body, query):
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="off_topic",
                location=heading,
                explanation=f"Section '{heading}' appears unrelated to the query '{query[:60]}'.",
                suggested_fix="Remove off-topic content or tie it directly to the user's research question.",
            )
        )

    # ── 4. Executive Summary lead, Aspect coverage & Empirical priority ──
    exec_drift = _find_exec_summary_drift(draft_body, query)
    if exec_drift:
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="weak_structure",
                location="Executive Summary",
                explanation=exec_drift,
                suggested_fix="Rewrite the first paragraph to directly answer the core research question.",
            )
        )

    required_aspects = list(state.get("required_aspects") or [])
    for missing_aspect in _find_missing_required_aspects(draft_body, required_aspects):
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="missing_coverage",
                location="Key Findings / Detailed Analysis",
                explanation=f"Required aspect '{missing_aspect}' is missing from both the report body and Limitations.",
                suggested_fix=f"Add evidence-backed analysis of '{missing_aspect}' or explain its gap in Limitations.",
            )
        )

    if (
        sources
        and is_comparison_query(query)
        and not has_primary_empirical_accuracy_source(sources, evidence, required_aspects)
    ):
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="missing_coverage",
                location="Accuracy / Empirical Evidence",
                explanation="Comparison query lacks a primary empirical source covering accuracy.",
                suggested_fix="Incorporate a primary empirical paper (e.g. arXiv benchmark) for accuracy comparisons.",
            )
        )

    # ── 5. One-sided safety/benefit claims ───────────────────
    for loc, reason in _find_one_sided_claims(draft_body, evidence):
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="one_sided_claim",
                location=loc,
                explanation=reason,
                suggested_fix="Add the counterpart risk or limitation documented in the evidence.",
            )
        )

    # ── 6. Source citation scope & topical fit ───────────────
    for loc, reason in _find_source_citation_mismatches(draft_body, sources, evidence):
        verdict = "revise"
        issues.append(
            CritiqueIssue(
                type="source_mismatch",
                location=loc,
                explanation=reason,
                suggested_fix="Cite a broad primary/benchmark source matching the claim scope, or narrow the claim.",
            )
        )

    if any(i.type in {"off_topic", "one_sided_claim", "source_mismatch"} for i in issues):
        verdict = "revise"

    citation_coverage = compute_citation_coverage(draft_body)
    support_rate = compute_citation_support_rate(
        claim_checks,
        cited_source_ids=cited_source_ids,
        verdict=verdict,
    )

    min_support_rate = float(
        os.getenv("CRITIC_MIN_SUPPORT_RATE", str(settings.research.critic_min_support_rate))
    )
    min_coverage = float(
        os.getenv("CRITIC_MIN_COVERAGE", str(settings.research.critic_min_coverage))
    )

    if not cited_source_ids:
        verdict = "revise"
        if not any(i.type == "bad_citation" for i in issues):
            issues.append(
                CritiqueIssue(
                    type="bad_citation",
                    location="Report body",
                    explanation="Report contains zero verified source citations.",
                    suggested_fix="Add valid [Sx] or [Sx-Cy] citations from state.sources.",
                )
            )
    elif support_rate < min_support_rate or citation_coverage < min_coverage:
        verdict = "revise"

    will_revise = verdict == "revise" and revision_count < max_revisions
    next_node = "writer" if will_revise else "__end__"

    critique_entry = {
        "draft_version": draft_version,
        "overall_score": critique_obj.overall_score,
        "verdict": verdict,
        "issues": [issue.model_dump() for issue in issues],
        "claim_checks": [check.model_dump() for check in claim_checks],
        "unsupported_claims": unsupported_claims,
        "citation_support_rate": support_rate,
        "citation_coverage": citation_coverage,
    }

    summary_text = (
        f"Score {critique_obj.overall_score}/10 | verdict={verdict} | "
        f"issues={len(issues)} | support={support_rate:.0%} | coverage={citation_coverage:.0%}"
    )
    logger.info("critic: %s (next=%s)", summary_text, next_node)

    prior_failures = (state.get("llm_stats") or {}).get("per_node_failures") or {}
    is_degraded = bool(state.get("degraded")) or bool(prior_failures.get("analyst"))
    status_out = "revision_requested" if will_revise else ("degraded" if is_degraded else "critic_complete")

    return {
        "critique": summary_text,
        "critique_history": [critique_entry],
        "citation_support_rate": support_rate,
        "citation_coverage": citation_coverage,
        "degraded": is_degraded,
        "llm_stats": tracker.delta,
        "status": status_out,
        "next": next_node,
    }
