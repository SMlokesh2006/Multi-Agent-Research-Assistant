"""SEC EDGAR Retriever agent — fetches official SEC filings and extracts key sections.

Uses official SEC EDGAR endpoints only:
- ``www.sec.gov/files/company_tickers.json`` for ticker/company -> CIK resolution
- ``efts.sec.gov/LATEST/search-index`` for filing search
- ``www.sec.gov/Archives/edgar/data/...`` for filing retrieval

Requires ``SEC_USER_AGENT`` (with contact email) per SEC fair-access policy and
throttles requests via the dedicated ``edgar`` rate-limiter bucket (< 10 req/s).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import urlencode

import httpx
from bs4 import BeautifulSoup

from src.agents.content_reader import chunk_text
from src.config import settings
from src.state import ResearchState, SourceDocument
from src.utils.aspects import classify_aspect
from src.utils.cache import get_cache
from src.utils.rate_limiter import get_rate_limiter

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_EFTS_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
_MAX_RAW_HTML_CHARS = 2_000_000
_MAX_SECTION_CHARS = 120_000

_RECENCY_INTENT_RE = re.compile(
    r"\b(?:latest|current|most\s+recent|newest|recent|this\s+year)\b", re.I
)
_PRIOR_YEAR_INTENT_RE = re.compile(
    r"\b(?:compar(?:e|ing|ison)|prior\s+year|previous\s+year|year[- ]over[- ]year|yoy)\b",
    re.I,
)
_SUMMARY_RISK_RE = re.compile(
    r"(?im)^\s*(?:item\s+1a\s+summary|summary\s+of\s+risk\s+factors|risk\s+factor\s+summary)\b"
)

_RISK_CATEGORIES: list[tuple[str, re.Pattern[str]]] = [
    (
        "export_controls",
        re.compile(
            r"\b(?:export\s+control|license\s+requirement|bis\b|entity\s+list|trade\s+restriction|tariff|sanction)\b",
            re.I,
        ),
    ),
    (
        "customer_concentration",
        re.compile(
            r"\b(?:customer\s+concentration|limited\s+number\s+of\s+customers|significant\s+portion\s+of\s+revenue|major\s+customers|hyperscaler|cloud\s+service\s+provider)\b",
            re.I,
        ),
    ),
    (
        "geopolitics",
        re.compile(
            r"\b(?:geopolitic|taiwan|china|israel|conflict|regional\s+instability|foreign\s+government|cross-border)\b",
            re.I,
        ),
    ),
    (
        "supply_chain",
        re.compile(
            r"\b(?:supply\s+chain|foundry|tsmc|wafer|third-party\s+manufacturer|manufacturing\s+capacity|shortage|inventory|lead\s+time)\b",
            re.I,
        ),
    ),
    (
        "competition",
        re.compile(
            r"\b(?:competit|competitor|rival|market\s+share|alternative\s+architecture|custom\s+asic|in-house\s+silicon)\b",
            re.I,
        ),
    ),
    (
        "regulation",
        re.compile(
            r"\b(?:regulat|antitrust|privacy|gdpr|ai\s+act|compliance|litigation|intellectual\s+property|lawsuit)\b",
            re.I,
        ),
    ),
]

_DEFAULT_FORMS = ["10-K", "10-Q", "8-K"]
_NON_TICKER_UPPER = {
    "AI",
    "LLM",
    "RAG",
    "SEC",
    "EDGAR",
    "USA",
    "US",
    "USD",
    "CEO",
    "CFO",
    "IPO",
    "M&A",
    "EPS",
    "GDP",
    "API",
    "PDF",
    "HTML",
}

_SECTION_SPECS_10K = [
    ("Item 1A. Risk Factors", re.compile(r"(?im)^\s*item\s+1a\b[.\s:—-]*risk\s+factors?")),
    (
        "Item 7. MD&A",
        re.compile(
            r"(?im)^\s*item\s+7\b[.\s:—-]*(?:management.{0,5}s\s+discussion|md&a)"
        ),
    ),
    ("Item 1. Business", re.compile(r"(?im)^\s*item\s+1\b[.\s:—-]*business\b")),
]
_SECTION_SPECS_10Q = [
    ("Item 1A. Risk Factors", re.compile(r"(?im)^\s*item\s+1a\b[.\s:—-]*risk\s+factors?")),
    (
        "Item 2. MD&A",
        re.compile(
            r"(?im)^\s*item\s+2\b[.\s:—-]*(?:management.{0,5}s\s+discussion|md&a)"
        ),
    ),
    ("Item 1. Financial Statements", re.compile(r"(?im)^\s*item\s+1\b[.\s:—-]*financial")),
]
_NEXT_ITEM_RE = re.compile(r"(?im)^\s*(?:part\s+[ivx]+|item\s+\d+[a-z]?)\b[.\s:—-]")


def get_sec_user_agent() -> str:
    """Validate and return ``SEC_USER_AGENT`` required by SEC EDGAR."""
    ua = os.getenv("SEC_USER_AGENT", "").strip()
    if not ua or "@" not in ua:
        raise ValueError(
            "SEC_USER_AGENT environment variable is required by SEC EDGAR and must "
            "include a contact email (e.g. 'MyResearchApp/1.0 (you@example.com)')."
        )
    return ua


def _edgar_limiter():
    return get_rate_limiter(
        name="edgar",
        rpm=int(settings.edgar.rps_limit * 60),
        rps=settings.edgar.rps_limit,
        min_interval=1.0 / max(settings.edgar.rps_limit, 0.5),
        max_retries=4,
    )


def _edgar_cache():
    return get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )


async def fetch_company_tickers(
    user_agent: str,
    client: httpx.AsyncClient,
) -> dict[str, dict[str, str]]:
    """Fetch and index SEC ``company_tickers.json`` with caching."""
    cache = _edgar_cache()
    cached = await cache.get("edgar", "company_tickers_v1")
    if isinstance(cached, dict) and "by_ticker" in cached:
        return cached  # type: ignore[return-value]

    limiter = _edgar_limiter()

    async def _get() -> dict[str, Any]:
        resp = await client.get(_TICKERS_URL, headers={"User-Agent": user_agent})
        resp.raise_for_status()
        return resp.json()

    raw_data = await limiter.execute_with_retry(_get)
    by_ticker: dict[str, dict[str, str]] = {}
    by_name: dict[str, dict[str, str]] = {}

    for entry in raw_data.values():
        if not isinstance(entry, dict):
            continue
        ticker = str(entry.get("ticker", "")).strip().upper()
        title = str(entry.get("title", "")).strip()
        cik_raw = entry.get("cik_str")
        if cik_raw is None or not ticker:
            continue
        cik = str(cik_raw).zfill(10)
        record = {"cik": cik, "ticker": ticker, "company": title}
        by_ticker[ticker] = record
        if title:
            by_name[title.lower()] = record

    indexed = {"by_ticker": by_ticker, "by_name": by_name}
    await cache.set("edgar", "company_tickers_v1", indexed)
    return indexed


def match_company_in_tickers(
    query: str,
    tickers_index: dict[str, dict[str, Any]],
) -> dict[str, str] | None:
    """Resolve a ticker symbol or company name from ``query`` using cached SEC tickers."""
    by_ticker = tickers_index.get("by_ticker") or {}
    by_name = tickers_index.get("by_name") or {}

    # 1. Exact ticker token match (uppercase 1-5 char token not in common acronyms)
    for tok in re.findall(r"\b[A-Z]{1,5}\b", query):
        if tok in _NON_TICKER_UPPER:
            continue
        if tok in by_ticker:
            return by_ticker[tok]

    # 2. Company name substring match (strip common suffixes like Inc., Corp.)
    q_low = query.lower()
    best_match: dict[str, str] | None = None
    best_len = 0
    for full_name, record in by_name.items():
        short_name = re.sub(
            r"\b(inc\.?|corp\.?|corporation|co\.?|ltd\.?|llc|plc|holdings?|group)\b",
            "",
            full_name,
        ).strip(" ,.")
        for candidate in (full_name, short_name):
            if len(candidate) >= 3 and re.search(rf"\b{re.escape(candidate)}\b", q_low):
                if len(candidate) > best_len:
                    best_len = len(candidate)
                    best_match = record
    return best_match


def _extract_forms_from_query(query: str, explicit_forms: list[str] | None) -> list[str]:
    if explicit_forms:
        return explicit_forms
    found = re.findall(r"\b(10-K|10-Q|8-K)\b", query, flags=re.I)
    if found:
        return list(dict.fromkeys(f.upper() for f in found))
    return list(_DEFAULT_FORMS)


def _has_recency_intent(query: str) -> bool:
    return bool(_RECENCY_INTENT_RE.search(query or ""))


def _has_prior_year_intent(query: str) -> bool:
    return bool(_PRIOR_YEAR_INTENT_RE.search(query or "")) or settings.edgar.include_prior_year


async def search_edgar_filings(
    query: str,
    user_agent: str,
    client: httpx.AsyncClient,
    cik: str | None = None,
    forms: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    max_results: int = 3,
) -> list[dict[str, Any]]:
    """Search SEC EDGAR full-text index (``efts.sec.gov/LATEST/search-index``)."""
    resolved_forms = _extract_forms_from_query(query, forms)
    recency_mode = _has_recency_intent(query) and not (start_date or end_date)
    per_form_cap = (2 if _has_prior_year_intent(query) else 1) if recency_mode else max_results
    fetch_limit = max(max_results * 5, 15) if recency_mode else max_results

    params: dict[str, Any] = {
        "q": query,
        "forms": ",".join(resolved_forms),
    }
    if cik:
        params["ciks"] = cik.zfill(10)
    if start_date or end_date:
        params["dateRange"] = "custom"
        if start_date:
            params["startdt"] = start_date
        if end_date:
            params["enddt"] = end_date

    cache = _edgar_cache()
    cache_key = f"efts:v2:{urlencode(sorted(params.items()))}:{max_results}:{per_form_cap}"
    cached = await cache.get("edgar", cache_key)
    if isinstance(cached, dict) and "hits" in cached:
        return cached["hits"]

    url = f"{_EFTS_SEARCH_URL}?{urlencode(params)}"
    limiter = _edgar_limiter()

    async def _get() -> dict[str, Any]:
        resp = await client.get(url, headers={"User-Agent": user_agent})
        resp.raise_for_status()
        return resp.json()

    data = await limiter.execute_with_retry(_get)
    raw_hits = ((data.get("hits") or {}).get("hits") or [])[:fetch_limit]
    results: list[dict[str, Any]] = []

    for hit in raw_hits:
        src = hit.get("_source") or {}
        hit_id = str(hit.get("_id") or "")
        acc_no = str(src.get("adsh") or (hit_id.split(":")[0] if ":" in hit_id else hit_id)).strip()
        filename = hit_id.split(":", 1)[1].strip() if ":" in hit_id else ""

        ciks = src.get("ciks") or ([cik] if cik else [])
        hit_cik = str(ciks[0]).zfill(10) if ciks else (cik or "")
        names = src.get("display_names") or []
        company = str(names[0]) if names else ""
        form_type = str(src.get("form") or "")
        filing_date = str(src.get("file_date") or "")

        if hit_cik and acc_no:
            acc_nodash = re.sub(r"[^0-9]", "", acc_no)
            cik_int = str(int(hit_cik)) if hit_cik.isdigit() else hit_cik
            doc_path = filename if filename else f"{acc_no}-index.htm"
            doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc_path}"
        else:
            doc_url = ""

        if acc_no and doc_url:
            results.append(
                {
                    "cik": hit_cik,
                    "company": company,
                    "form_type": form_type,
                    "filing_date": filing_date,
                    "accession_number": acc_no,
                    "url": doc_url,
                }
            )

    # Always sort newest filing first so older 2013/2017 filings never outrank recent ones
    results.sort(key=lambda h: str(h.get("filing_date") or ""), reverse=True)

    if recency_mode:
        filtered: list[dict[str, Any]] = []
        counts_by_form: dict[str, int] = {}
        for item in results:
            ft = str(item.get("form_type") or "").upper()
            if counts_by_form.get(ft, 0) >= per_form_cap:
                continue
            counts_by_form[ft] = counts_by_form.get(ft, 0) + 1
            filtered.append(item)
        results = filtered[:max_results]
    else:
        results = results[:max_results]

    await cache.set("edgar", cache_key, {"hits": results})
    return results


def _html_to_clean_text(raw_html: str) -> str:
    """Convert SEC HTML/XBRL filing content into clean line-structured text."""
    bounded = raw_html[:_MAX_RAW_HTML_CHARS]
    soup = BeautifulSoup(bounded, "html.parser")
    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
    return "\n".join(line for line in lines if line)


def _looks_like_risk_heading(line: str) -> bool:
    s = line.strip()
    if not (10 <= len(s) <= 130) or s.endswith((".", ",", ";", ":")):
        return False
    words = s.split()
    if not (2 <= len(words) <= 15):
        return False
    if s.isupper():
        return True
    cap_words = sum(1 for w in words if w[0].isupper())
    return s[0].isupper() and (cap_words / len(words)) >= 0.6


def _partition_item1a_by_risk_categories(item1a_text: str) -> list[tuple[str, str]]:
    """Extract Summary of Risk Factors and group Item 1A text by risk category."""
    lines = item1a_text.splitlines()
    blocks: list[tuple[str, str]] = []

    # 1. Extract "Summary of Risk Factors" if present near the top of Item 1A
    summary_idx = None
    for idx, line in enumerate(lines[:120]):
        if _SUMMARY_RISK_RE.search(line):
            summary_idx = idx
            break
    if summary_idx is not None:
        summary_lines: list[str] = []
        for line in lines[summary_idx:]:
            if len("\n".join(summary_lines)) > 4500:
                break
            if len(summary_lines) >= 2 and _looks_like_risk_heading(line) and not _SUMMARY_RISK_RE.search(line):
                break
            summary_lines.append(line)
        summary_body = "\n".join(summary_lines).strip()
        if len(summary_body) >= 120:
            blocks.append(("Item 1A. Summary of Risk Factors", summary_body))

    # 2. Split Item 1A into heading-based or paragraph-based blocks and classify by risk category
    current_heading = ""
    current_buf: list[str] = []
    heading_blocks: list[tuple[str, str]] = []
    for line in lines:
        is_heading = _looks_like_risk_heading(line) or bool(
            15 <= len(line) <= 130
            and not line.endswith(".")
            and re.match(r"^(?:Risks?\s+Related|Changes\s+in|If\s+we|We\s+(?:may|face|depend|rely)|Our\s+)", line)
        )
        if is_heading and current_buf and len("\n".join(current_buf)) >= 60:
            heading_blocks.append((current_heading, "\n".join(current_buf).strip()))
            current_heading = line
            current_buf = [line]
        else:
            if not current_heading and is_heading:
                current_heading = line
            current_buf.append(line)
    if current_buf:
        heading_blocks.append((current_heading, "\n".join(current_buf).strip()))

    by_category: dict[str, list[str]] = {}
    for heading, body in heading_blocks:
        if len(body) < 80:
            continue
        combined = f"{heading}\n{body}"
        matched_any = False
        for cat_name, pat in _RISK_CATEGORIES:
            if pat.search(combined):
                by_category.setdefault(cat_name, []).append(body)
                matched_any = True
        if not matched_any:
            by_category.setdefault("general", []).append(body)

    for cat_name, _ in _RISK_CATEGORIES:
        if cat_name in by_category:
            cat_text = "\n\n".join(by_category[cat_name])[:15_000]
            blocks.append((f"Item 1A. Risk Factors ({cat_name})", cat_text))

    if "general" in by_category and len(blocks) < 3:
        blocks.append(("Item 1A. Risk Factors", "\n\n".join(by_category["general"])[:15_000]))

    return blocks or [("Item 1A. Risk Factors", item1a_text[:20_000])]


def extract_edgar_sections(raw_html: str, form_type: str = "10-K") -> list[tuple[str, str]]:
    """Extract key filing sections (Summary + categorized Item 1A, Item 7/2 MD&A, Item 1).

    Skips short Table-of-Contents matches and ensures breadth across risk categories.
    Returns an empty list if the document is empty or unparseable.
    """
    if not raw_html or not raw_html.strip():
        return []
    if raw_html.lstrip().startswith("%PDF") or "\x00" in raw_html[:1024]:
        return []

    clean_text = _html_to_clean_text(raw_html)
    if len(clean_text) < 100:
        return []

    specs = _SECTION_SPECS_10Q if "10-Q" in form_type.upper() else _SECTION_SPECS_10K
    extracted: list[tuple[str, str]] = []

    for section_name, pattern in specs:
        best_body = ""
        for match in pattern.finditer(clean_text):
            start = match.start()
            search_from = match.end() + 40
            next_match = _NEXT_ITEM_RE.search(clean_text, pos=search_from)
            end = next_match.start() if next_match else min(len(clean_text), start + _MAX_SECTION_CHARS)
            candidate = clean_text[start:end].strip()
            if len(candidate) >= 200 and len(candidate) > len(best_body):
                best_body = candidate[:_MAX_SECTION_CHARS]
        if best_body:
            if "1A" in section_name:
                extracted.extend(_partition_item1a_by_risk_categories(best_body))
            else:
                extracted.append((section_name, best_body[:20_000]))

    if not extracted:
        extracted.append((f"{form_type or 'Filing'} Excerpt", clean_text[:20_000]))

    return extracted


async def _fetch_filing_document(
    url: str,
    user_agent: str,
    client: httpx.AsyncClient,
) -> str | None:
    """Fetch a filing document from www.sec.gov with caching and rate limiting."""
    cache = _edgar_cache()
    cache_key = f"filing_doc:{url}"
    cached = await cache.get("edgar", cache_key)
    if isinstance(cached, dict) and "content" in cached:
        return cached["content"]

    limiter = _edgar_limiter()

    async def _get() -> str:
        resp = await client.get(url, headers={"User-Agent": user_agent})
        resp.raise_for_status()
        return resp.text

    content = await limiter.execute_with_retry(_get)
    await cache.set("edgar", cache_key, {"content": content[:_MAX_RAW_HTML_CHARS]})
    return content


def _make_source_id(branch_id: str, index: int) -> str:
    return f"{branch_id}_S{index}" if branch_id else f"S{index}"


async def edgar_retriever(
    state: ResearchState | str | dict[str, Any],
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Retrieve SEC EDGAR filings and extract prioritized sections into chunks."""
    user_agent = get_sec_user_agent()

    branch_id = ""
    forms_override: list[str] | None = None
    start_date: str | None = None
    end_date: str | None = None

    if isinstance(state, str):
        subquestions = [state]
    elif isinstance(state, dict) and "query" in state and "search_queries" not in state:
        subquestions = [str(state["query"])]
        branch_id = str(state.get("branch_id", ""))
        forms_override = state.get("forms")
        start_date = state.get("start_date")
        end_date = state.get("end_date")
    else:
        subquestions = list(state.get("search_queries") or [])
        if not subquestions and state.get("query"):
            subquestions = [str(state["query"])]
        branch_id = str(state.get("branch_id", ""))

    if not subquestions:
        logger.warning("edgar_retriever called with no queries")
        return {"sources": {}, "evidence": {}, "scraped_content": [], "errors": []}

    max_results = settings.edgar.max_results
    max_chunks = settings.edgar.max_chunks_per_filing

    sources_out: dict[str, dict[str, Any]] = {}
    evidence_out: dict[str, dict[str, Any]] = {}
    scraped_out: list[dict[str, Any]] = []
    seen_accessions: set[str] = set()
    source_counter = 0

    if isinstance(state, dict):
        for sid, src in (state.get("sources") or {}).items():
            acc = (src.get("metadata") or {}).get("accession_number")
            if acc:
                seen_accessions.add(re.sub(r"[^0-9]", "", str(acc)))
            m = re.fullmatch(r"S(\d+)", str(sid))
            if m:
                source_counter = max(source_counter, int(m.group(1)))

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=25.0, follow_redirects=True)

    try:
        tickers_index = await fetch_company_tickers(user_agent=user_agent, client=client)

        for subq in subquestions:
            matched_company = match_company_in_tickers(subq, tickers_index)
            cik = matched_company["cik"] if matched_company else None

            hits = await search_edgar_filings(
                query=subq,
                user_agent=user_agent,
                client=client,
                cik=cik,
                forms=forms_override,
                start_date=start_date,
                end_date=end_date,
                max_results=max_results,
            )

            for hit in hits:
                acc_norm = re.sub(r"[^0-9]", "", hit["accession_number"])
                if acc_norm in seen_accessions:
                    continue

                try:
                    raw_doc = await _fetch_filing_document(
                        hit["url"], user_agent=user_agent, client=client
                    )
                    sections = extract_edgar_sections(
                        raw_doc or "", form_type=hit.get("form_type", "10-K")
                    )
                    if not sections:
                        logger.warning(
                            "edgar_retriever: skipping unparseable/empty filing %s (%s)",
                            hit["accession_number"],
                            hit["url"],
                        )
                        continue
                except Exception as filing_exc:
                    logger.warning(
                        "edgar_retriever: failed to parse filing %s (%s): %s",
                        hit["accession_number"],
                        hit["url"],
                        filing_exc,
                    )
                    continue

                seen_accessions.add(acc_norm)
                source_counter += 1
                sid = _make_source_id(branch_id, source_counter)

                company_label = hit["company"] or (
                    matched_company["company"] if matched_company else "SEC Registrant"
                )
                title = f"{company_label} {hit['form_type']} ({hit['filing_date']})"
                q_aspect_map = state.get("query_aspect_map", {}) if isinstance(state, dict) else {}
                req_aspects = state.get("required_aspects", []) if isinstance(state, dict) else []
                aspect = q_aspect_map.get(subq) or classify_aspect(f"{subq} {title}", req_aspects)

                src_doc = SourceDocument(
                    source_id=sid,
                    source_type="edgar",
                    title=title,
                    url=hit["url"],
                    metadata={
                        "cik": hit["cik"],
                        "company": company_label,
                        "form_type": hit["form_type"],
                        "filing_date": hit["filing_date"],
                        "accession_number": hit["accession_number"],
                        "query": subq,
                        "aspect": aspect,
                    },
                )
                sources_out[sid] = src_doc.to_dict()

                chunk_count = 0
                combined_parts: list[str] = []
                # Distribute chunk budget evenly across extracted sections/risk categories
                # so Summary, every risk category, and MD&A all receive coverage.
                section_chunks_list: list[tuple[str, list[Any]]] = []
                for sec_name, sec_text in sections:
                    combined_parts.append(f"[{sec_name}]\n{sec_text[:1200]}")
                    section_chunks_list.append((sec_name, chunk_text(sec_text, source_id=sid)))

                idx = 0
                while chunk_count < max_chunks:
                    added_round = False
                    for sec_name, sec_chunks in section_chunks_list:
                        if chunk_count >= max_chunks:
                            break
                        if idx < len(sec_chunks):
                            ch = sec_chunks[idx]
                            chunk_count += 1
                            ch.chunk_id = f"{sid}-C{chunk_count}"
                            ch.location = sec_name
                            evidence_out[ch.chunk_id] = ch.to_dict()
                            added_round = True
                    if not added_round:
                        break
                    idx += 1

                summary_text = "\n\n".join(combined_parts)[:3000]
                scraped_out.append(
                    {
                        "url": hit["url"],
                        "title": title,
                        "raw_content": summary_text,
                        "summary": summary_text[:1000],
                        "word_count": len(summary_text.split()),
                        "extraction_method": "sec_edgar",
                        "source_id": sid,
                    }
                )
    except ValueError:
        raise
    except Exception as exc:
        logger.exception("edgar_retriever failed: %s", exc)
        raise RuntimeError(f"SEC EDGAR retrieval failed: {exc}") from exc
    finally:
        if owns_client:
            await client.aclose()

    logger.info(
        "edgar_retriever: returning %d sources, %d chunks",
        len(sources_out),
        len(evidence_out),
    )
    return {
        "sources": sources_out,
        "evidence": evidence_out,
        "scraped_content": scraped_out,
        "status": "search_complete",
        "errors": [],
    }
