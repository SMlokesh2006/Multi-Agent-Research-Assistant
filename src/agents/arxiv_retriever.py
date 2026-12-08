"""arXiv Retriever agent — fetches academic papers via the official arXiv Atom API.

Honors arXiv usage guidelines (~1 request per 3 seconds via dedicated
``arxiv`` rate-limiter bucket, descriptive User-Agent), parses Atom XML with
stdlib ``xml.etree.ElementTree``, caches responses in SQLite, creates
``SourceDocument(source_type="arxiv")`` entries, and chunks title + abstract
(plus optional HTML full text when ``ARXIV_FETCH_FULLTEXT=true``).
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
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

_ARXIV_API_URL = "https://export.arxiv.org/api/query"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "compare",
    "comparing",
    "comparison",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "using",
    "versus",
    "vs",
    "what",
    "when",
    "where",
    "which",
    "why",
    "with",
}


def _clean_ws(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _fetch_fulltext_enabled() -> bool:
    raw = os.getenv("ARXIV_FETCH_FULLTEXT")
    if raw is not None:
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return settings.arxiv.fetch_fulltext


def build_arxiv_queries(
    subquestion: str,
    categories: list[str] | None = None,
    field_prefix: str = "all",
) -> list[str]:
    """Turn a sub-question into 1-2 concise arXiv API search_query strings.

    Preserves explicit arXiv field prefixes (``all:``, ``ti:``, ``abs:``, ``cat:``)
    if already present, and appends optional category filters (e.g. ``cs.CL``).
    """
    raw = (subquestion or "").strip()
    if not raw:
        return []

    cats = categories if categories is not None else settings.arxiv.categories
    cat_clause = ""
    if cats:
        cat_terms = " OR ".join(f"cat:{c.strip()}" for c in cats if c.strip())
        if cat_terms:
            cat_clause = f" AND ({cat_terms})" if len(cats) > 1 else f" AND {cat_terms}"

    # Preserve caller-supplied arXiv query syntax directly
    if re.search(r"\b(?:all|ti|abs|au|cat):", raw):
        query = raw if ("cat:" in raw or not cat_clause) else f"({raw}){cat_clause}"
        return [query]

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9-]{1,}", raw)
    keywords: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        keywords.append(tok)

    if not keywords:
        keywords = tokens[:4]
    if not keywords:
        return []

    prefix = field_prefix if field_prefix in {"all", "ti", "abs"} else "all"
    primary_terms = keywords[:6]
    q1_core = " AND ".join(f"{prefix}:{kw}" for kw in primary_terms)
    queries = [f"({q1_core}){cat_clause}" if cat_clause else q1_core]

    # Second narrower title/abstract query when sub-question has rich keywords
    if len(keywords) >= 4:
        core_terms = keywords[:3]
        q2_core = " AND ".join(f"abs:{kw}" for kw in core_terms)
        q2 = f"({q2_core}){cat_clause}" if cat_clause else q2_core
        if q2 != queries[0]:
            queries.append(q2)

    return queries[:2]


def parse_arxiv_atom(xml_text: str) -> list[dict[str, Any]]:
    """Parse an arXiv Atom feed XML string into normalized entry dicts."""
    if not xml_text or not xml_text.strip():
        return []

    root = ET.fromstring(xml_text)
    entries: list[dict[str, Any]] = []

    for entry in root.findall(f"{_ATOM_NS}entry"):
        raw_id_url = _clean_ws(entry.findtext(f"{_ATOM_NS}id"))
        if not raw_id_url:
            continue

        arxiv_id_full = raw_id_url.rstrip("/").split("/")[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id_full)
        title = _clean_ws(entry.findtext(f"{_ATOM_NS}title"))
        abstract = _clean_ws(entry.findtext(f"{_ATOM_NS}summary"))
        published = _clean_ws(entry.findtext(f"{_ATOM_NS}published"))

        authors: list[str] = []
        for author_el in entry.findall(f"{_ATOM_NS}author"):
            name = _clean_ws(author_el.findtext(f"{_ATOM_NS}name"))
            if name:
                authors.append(name)

        categories: list[str] = []
        for cat_el in entry.findall(f"{_ATOM_NS}category"):
            term = (cat_el.attrib.get("term") or "").strip()
            if term and term not in categories:
                categories.append(term)
        primary_cat = entry.find(f"{_ARXIV_NS}primary_cat")
        if primary_cat is not None:
            p_term = (primary_cat.attrib.get("term") or "").strip()
            if p_term and p_term not in categories:
                categories.insert(0, p_term)

        abs_url = f"https://arxiv.org/abs/{arxiv_id}"
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
        for link_el in entry.findall(f"{_ATOM_NS}link"):
            rel = link_el.attrib.get("rel", "")
            link_title = link_el.attrib.get("title", "")
            href = (link_el.attrib.get("href") or "").strip()
            if not href:
                continue
            if link_title == "pdf":
                pdf_url = href
            elif rel == "alternate":
                abs_url = href

        entries.append(
            {
                "arxiv_id": arxiv_id,
                "arxiv_id_versioned": arxiv_id_full,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "published": published,
                "categories": categories,
                "url": abs_url,
                "pdf_url": pdf_url,
            }
        )

    return entries


def _parse_arxiv_html_sections(html_text: str) -> list[tuple[str, str]]:
    """Extract clean section tuples ``(section_name, text)`` from arXiv HTML."""
    soup = BeautifulSoup(html_text[:1_500_000], "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    sections: list[tuple[str, str]] = []
    for sec in soup.find_all("section"):
        heading = sec.find(["h1", "h2", "h3", "h4"])
        sec_name = _clean_ws(heading.get_text(" ", strip=True)) if heading else "Section"
        sec_text = sec.get_text(separator="\n", strip=True)
        if len(sec_text) >= 120:
            sections.append((sec_name, sec_text))

    if not sections:
        article = soup.find("article") or soup.body or soup
        text = article.get_text(separator="\n", strip=True)
        if len(text) >= 120:
            sections.append(("Full Text", text))

    return sections


async def _fetch_arxiv_atom(
    search_query: str,
    max_results: int,
    recency_bias: bool,
    client: httpx.AsyncClient,
) -> str:
    """Query export.arxiv.org with caching and the dedicated arXiv rate limiter."""
    sort_by = "submittedDate" if recency_bias else "relevance"
    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )
    cache_key = f"arxiv_atom:{search_query}:{max_results}:{sort_by}"
    cached = await cache.get("arxiv", cache_key)
    if isinstance(cached, dict) and "xml" in cached:
        logger.info("arxiv_retriever: cache hit for '%s'", search_query[:60])
        return cached["xml"]

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": sort_by,
        "sortOrder": "descending",
    }
    url = f"{_ARXIV_API_URL}?{urlencode(params)}"
    limiter = get_rate_limiter(
        name="arxiv",
        rpm=20,
        min_interval=settings.arxiv.min_interval_seconds,
        rps=1.0 / max(settings.arxiv.min_interval_seconds, 0.1),
        max_retries=4,
    )

    async def _get() -> str:
        resp = await client.get(url, headers={"User-Agent": settings.arxiv.user_agent})
        resp.raise_for_status()
        return resp.text

    xml_text = await limiter.execute_with_retry(_get)
    await cache.set("arxiv", cache_key, {"xml": xml_text})
    return xml_text


async def _fetch_arxiv_fulltext(
    arxiv_id: str,
    client: httpx.AsyncClient,
) -> list[tuple[str, str]]:
    """Optionally fetch and parse ``https://arxiv.org/html/<id>`` sections."""
    cache = get_cache(
        db_path=settings.cache.db_path,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )
    cache_key = f"arxiv_html:{arxiv_id}"
    cached = await cache.get("arxiv", cache_key)
    if isinstance(cached, dict) and "sections" in cached:
        return [tuple(item) for item in cached["sections"]]  # type: ignore[misc]

    limiter = get_rate_limiter(
        name="arxiv",
        rpm=20,
        min_interval=settings.arxiv.min_interval_seconds,
        rps=1.0 / max(settings.arxiv.min_interval_seconds, 0.1),
        max_retries=3,
    )
    url = f"https://arxiv.org/html/{arxiv_id}"

    async def _get_html() -> str | None:
        resp = await client.get(url, headers={"User-Agent": settings.arxiv.user_agent})
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.text

    try:
        html_text = await limiter.execute_with_retry(_get_html)
    except Exception as exc:
        logger.warning("arxiv_retriever: fulltext fetch skipped for %s: %s", arxiv_id, exc)
        return []

    if not html_text:
        return []

    sections = _parse_arxiv_html_sections(html_text)
    await cache.set("arxiv", cache_key, {"sections": [list(s) for s in sections]})
    return sections


def _make_source_id(branch_id: str, index: int) -> str:
    return f"{branch_id}_S{index}" if branch_id else f"S{index}"


async def arxiv_retriever(
    state: ResearchState | str | dict[str, Any],
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Retrieve arXiv papers and produce SourceDocuments + EvidenceChunks."""
    branch_id = ""
    if isinstance(state, str):
        subquestions = [state]
    elif isinstance(state, dict) and "query" in state and "search_queries" not in state:
        subquestions = [str(state["query"])]
        branch_id = str(state.get("branch_id", ""))
    else:
        subquestions = list(state.get("search_queries") or [])
        if not subquestions and state.get("query"):
            subquestions = [str(state["query"])]
        branch_id = str(state.get("branch_id", ""))

    if not subquestions:
        logger.warning("arxiv_retriever called with no queries")
        return {"sources": {}, "evidence": {}, "scraped_content": [], "errors": []}

    max_results = settings.arxiv.max_results
    recency_bias = settings.arxiv.recency_bias
    fetch_fulltext = _fetch_fulltext_enabled()

    sources_out: dict[str, dict[str, Any]] = {}
    evidence_out: dict[str, dict[str, Any]] = {}
    scraped_out: list[dict[str, Any]] = []
    seen_arxiv_ids: set[str] = set()
    source_counter = 0

    if isinstance(state, dict):
        for sid, src in (state.get("sources") or {}).items():
            aid = (src.get("metadata") or {}).get("arxiv_id")
            if aid:
                seen_arxiv_ids.add(re.sub(r"v\d+$", "", str(aid).lower()))
            m = re.fullmatch(r"S(\d+)", str(sid))
            if m:
                source_counter = max(source_counter, int(m.group(1)))

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=20.0, follow_redirects=True)

    try:
        for subq in subquestions:
            api_queries = build_arxiv_queries(subq)
            for api_q in api_queries:
                xml_text = await _fetch_arxiv_atom(
                    api_q,
                    max_results=max_results,
                    recency_bias=recency_bias,
                    client=client,
                )
                entries = parse_arxiv_atom(xml_text)

                for entry in entries:
                    aid_norm = entry["arxiv_id"].lower()
                    if aid_norm in seen_arxiv_ids:
                        continue
                    seen_arxiv_ids.add(aid_norm)

                    source_counter += 1
                    sid = _make_source_id(branch_id, source_counter)
                    q_aspect_map = state.get("query_aspect_map", {}) if isinstance(state, dict) else {}
                    req_aspects = state.get("required_aspects", []) if isinstance(state, dict) else []
                    aspect = q_aspect_map.get(subq) or classify_aspect(
                        f"{subq} {entry['title']}", req_aspects
                    )
                    src_doc = SourceDocument(
                        source_id=sid,
                        source_type="arxiv",
                        title=entry["title"],
                        url=entry["url"],
                        metadata={
                            "arxiv_id": entry["arxiv_id"],
                            "authors": entry["authors"],
                            "published": entry["published"],
                            "categories": entry["categories"],
                            "pdf_url": entry["pdf_url"],
                            "query": subq,
                            "aspect": aspect,
                        },
                    )
                    sources_out[sid] = src_doc.to_dict()

                    # Always chunk title + abstract
                    abstract_text = f"Title: {entry['title']}\n\nAbstract: {entry['abstract']}"
                    chunks = chunk_text(abstract_text, source_id=sid)
                    for ch in chunks:
                        ch.location = "Abstract"
                        evidence_out[ch.chunk_id] = ch.to_dict()

                    # Optional HTML full text
                    chunk_offset = len(chunks)
                    if fetch_fulltext:
                        sections = await _fetch_arxiv_fulltext(entry["arxiv_id"], client)
                        for sec_name, sec_text in sections:
                            sec_chunks = chunk_text(sec_text, source_id=sid)
                            for offset_idx, ch in enumerate(sec_chunks, 1):
                                chunk_offset += 1
                                ch.chunk_id = f"{sid}-C{chunk_offset}"
                                ch.location = sec_name
                                evidence_out[ch.chunk_id] = ch.to_dict()

                    scraped_out.append(
                        {
                            "url": entry["url"],
                            "title": entry["title"],
                            "raw_content": abstract_text,
                            "summary": entry["abstract"],
                            "word_count": len(abstract_text.split()),
                            "extraction_method": "arxiv_atom",
                            "source_id": sid,
                        }
                    )
    except Exception as exc:
        logger.exception("arxiv_retriever failed: %s", exc)
        raise RuntimeError(f"arXiv retrieval failed: {exc}") from exc
    finally:
        if owns_client:
            await client.aclose()

    logger.info(
        "arxiv_retriever: returning %d sources, %d chunks",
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
