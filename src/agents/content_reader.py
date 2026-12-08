"""Content Reader agent — extracts, chunks, and summarizes web page content.

Reads ``search_results`` from state, extracts full page text via the
Tavily Extract API (with httpx + BeautifulSoup fallback), registers/updates
SourceDocument entries, splits extracted text into quotable EvidenceChunks,
and uses Gemini Flash to produce a concise summary of each page.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from tavily import AsyncTavilyClient

from src.config import settings
from src.state import (
    EvidenceChunk,
    PageContent,
    ResearchState,
    SearchResult,
    SourceDocument,
    classify_source_tier,
    extract_domain,
    normalize_url,
)
from src.utils.cache import get_cache
from src.utils.chunk_ranker import rank_and_cap_search_candidates
from src.utils.llm import LLMCallError, build_chat_model, invoke_llm, track_llm_node

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")

_DEFAULT_CHUNK_SIZE = 900
_DEFAULT_CHUNK_OVERLAP = 100

_SUMMARISE_PROMPT = """\
You are a research assistant. Summarise the following web page content in
3-5 concise paragraphs. Preserve all important facts, statistics, and
quotes. Include the source context.

Title: {title}
URL: {url}

Content:
{content}

Provide a clear, information-dense summary:"""


# ── Helpers ──────────────────────────────────────────────────


def _build_tavily_client() -> AsyncTavilyClient:
    """Create a Tavily async client from settings."""
    if not settings.tavily.api_key:
        raise ValueError("TAVILY_API_KEY not set. Copy .env.example to .env and add your key.")
    return AsyncTavilyClient(api_key=settings.tavily.api_key)


def _build_llm(model: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini Flash LLM instance from settings."""
    return build_chat_model(model=model)


def chunk_text(
    text: str,
    source_id: str,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    overlap: int = _DEFAULT_CHUNK_OVERLAP,
) -> list[EvidenceChunk]:
    """Split extracted text into small, quotable EvidenceChunk items.

    Prefers paragraph/line boundaries and falls back to word boundaries
    for oversized blocks so every chunk stays compact and quotable.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    raw_chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) <= chunk_size:
            candidate = f"{current}\n\n{para}".strip() if current else para
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    raw_chunks.append(current)
                current = para
        else:
            if current:
                raw_chunks.append(current)
                current = ""
            # Split long paragraph on word boundaries
            start = 0
            while start < len(para):
                end = min(start + chunk_size, len(para))
                if end < len(para):
                    space_idx = para.rfind(" ", start, end)
                    if space_idx > start + chunk_size // 2:
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    raw_chunks.append(piece)
                if end >= len(para):
                    break
                start = max(end - overlap, start + 1)

    if current:
        raw_chunks.append(current)

    return [
        EvidenceChunk(
            chunk_id=f"{source_id}-C{idx}",
            source_id=source_id,
            text=chunk_body,
            location={"chunk_index": idx, "total_chunks": len(raw_chunks)},
        )
        for idx, chunk_body in enumerate(raw_chunks, 1)
    ]


def _resolve_source_id(
    url: str,
    title: str,
    existing_sources: dict[str, dict],
    sources_update: dict[str, dict],
) -> str:
    """Find the existing SourceDocument ID for a URL or allocate a new S-id."""
    norm = normalize_url(url)
    for sid, src in (*existing_sources.items(), *sources_update.items()):
        if normalize_url(src.get("url", "")) == norm:
            if title and not src.get("title"):
                updated = dict(src)
                updated["title"] = title
                sources_update[sid] = updated
            return sid

    max_num = 0
    for sid in (*existing_sources.keys(), *sources_update.keys()):
        match = re.fullmatch(r"S(\d+)", str(sid))
        if match:
            max_num = max(max_num, int(match.group(1)))
    new_sid = f"S{max_num + 1}"
    sources_update[new_sid] = SourceDocument(
        source_id=new_sid,
        source_type="web",
        title=title,
        url=url,
    ).to_dict()
    return new_sid


async def _extract_with_tavily(client: AsyncTavilyClient, urls: list[str]) -> dict[str, dict]:
    """Attempt to extract page content via Tavily Extract API."""
    extracted: dict[str, dict] = {}
    try:
        response = await client.extract(urls=urls)
        for item in response.get("results", []):
            url = item.get("url", "")
            if url and item.get("raw_content"):
                extracted[url] = {
                    "title": item.get("title", ""),
                    "raw_content": item["raw_content"],
                }
    except Exception as exc:
        logger.warning(f"Tavily extract failed: {exc}")
    return extracted


async def _extract_with_httpx(url: str) -> dict | None:
    """Fallback extraction using httpx + BeautifulSoup."""
    try:
        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "ResearchAssistant/1.0"},
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        text = soup.get_text(separator="\n", strip=True)

        if len(text) < 100:
            return None

        return {"title": title, "raw_content": text[:15_000]}

    except Exception as exc:
        logger.warning(f"httpx extraction failed for {url}: {exc}")
        return None


async def _summarise_content(
    llm: ChatGoogleGenerativeAI | None,
    url: str,
    title: str,
    raw_content: str,
) -> str:
    """Use Gemini Flash via the shared wrapper to summarise extracted page content."""
    prompt = _SUMMARISE_PROMPT.format(
        title=title,
        url=url,
        content=raw_content[:12_000],
    )
    builder = (lambda: llm) if llm is not None else _build_llm
    return await invoke_llm(
        node="content_reader",
        prompt=prompt,
        build_llm=builder,
        extract_text=True,
    )


# ── Main Node Function ───────────────────────────────────────


async def content_reader(state: ResearchState) -> dict[str, Any]:
    """Extract, chunk, and summarise content for the top search results."""
    raw_results = state.get("search_results", [])
    if not raw_results:
        logger.info("content_reader: no web search_results to process")
        return {
            "scraped_content": [],
            "sources": {},
            "evidence": {},
            "errors": [],
            "status": "content_read_complete",
        }

    search_results = [SearchResult.from_dict(r) for r in raw_results]
    denylist = settings.source_quality.domain_denylist
    search_results = [
        r
        for r in search_results
        if not any(
            extract_domain(r.url) == d or extract_domain(r.url).endswith(f".{d}")
            for d in denylist
        )
    ]

    seen: set[str] = {
        normalize_url(existing.get("url", ""))
        for existing in state.get("scraped_content", [])
        if existing.get("url")
    }
    unseen_candidates = [
        sr
        for sr in search_results
        if normalize_url(sr.url) and normalize_url(sr.url) not in seen
    ]

    ranked_candidates = rank_and_cap_search_candidates(
        unseen_candidates,
        query=state.get("query", ""),
        sources=dict(state.get("sources") or {}),
        subquestions=state.get("search_queries"),
        required_aspects=state.get("required_aspects"),
        max_candidates=settings.research.content_reader_max_sources,
    )
    if len(unseen_candidates) > len(ranked_candidates):
        logger.info(
            "content_reader: ranked & capped %d unseen URLs down to %d to save extraction/LLM calls",
            len(unseen_candidates),
            len(ranked_candidates),
        )

    selected_urls: list[tuple[str, str]] = []
    for sr in ranked_candidates:
        norm = normalize_url(sr.url)
        if norm and norm not in seen:
            seen.add(norm)
            selected_urls.append((sr.url, sr.title))

    if not selected_urls:
        logger.info("content_reader: all URLs already scraped")
        return {
            "scraped_content": [],
            "sources": {},
            "evidence": {},
            "status": "content_read_complete",
            "errors": [],
        }

    logger.info(f"content_reader: processing {len(selected_urls)} URLs")

    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
    )

    existing_sources: dict[str, dict] = dict(state.get("sources") or {})
    sources_update: dict[str, dict] = {}
    evidence_update: dict[str, dict] = {}
    pages: list[dict] = []
    errors: list[str] = []
    urls_needing_extraction: list[str] = []
    url_title_map: dict[str, str] = {}

    # ── Cache check ──────────────────────────────────────────
    for url, title in selected_urls:
        url_title_map[url] = title
        cached = await cache.get("page", url)
        if cached is not None:
            logger.info(f"content_reader: cache hit for {url[:80]}")
            resolved_title = cached.get("title") or title
            sid = _resolve_source_id(url, resolved_title, existing_sources, sources_update)
            cached_page = dict(cached)
            cached_page["source_id"] = sid
            pages.append(cached_page)

            chunk_source_text = cached_page.get("raw_content") or cached_page.get("summary", "")
            for chunk in chunk_text(chunk_source_text, sid):
                evidence_update[chunk.chunk_id] = chunk.to_dict()
        else:
            urls_needing_extraction.append(url)

    if not urls_needing_extraction:
        logger.info("content_reader: all pages served from cache")
        return {
            "scraped_content": pages,
            "sources": sources_update,
            "evidence": evidence_update,
            "status": "content_read_complete",
            "errors": [],
        }

    client = _build_tavily_client()

    # ── Tavily batch extraction ──────────────────────────────
    tavily_results = await _extract_with_tavily(client, urls_needing_extraction)
    remaining_urls = [u for u in urls_needing_extraction if u not in tavily_results]

    # ── Fallback extraction for misses ───────────────────────
    httpx_results: dict[str, dict] = {}
    for url in remaining_urls:
        result = await _extract_with_httpx(url)
        if result is not None:
            httpx_results[url] = result

    # ── Merge, chunk, and summarise ──────────────────────────
    all_extracted = {**tavily_results, **httpx_results}

    with track_llm_node("content_reader") as tracker:
        for url in urls_needing_extraction:
            if url not in all_extracted:
                error_msg = f"content_reader: failed to extract content from {url[:80]}"
                logger.warning(error_msg)
                errors.append(error_msg)
                continue

            data = all_extracted[url]
            title = data.get("title") or url_title_map.get(url, "")
            raw_content = data["raw_content"]
            extraction_method = "tavily" if url in tavily_results else "httpx"

            sid = _resolve_source_id(url, title, existing_sources, sources_update)

            for chunk in chunk_text(raw_content, sid):
                evidence_update[chunk.chunk_id] = chunk.to_dict()

            try:
                summary = await _summarise_content(None, url, title, raw_content)
            except LLMCallError as exc:
                logger.exception("content_reader: summarisation failed for %s: %s", url[:80], exc)
                raise type(exc)(
                    f"Content Reader failed summarising {url[:80]}: {exc.original_error or exc}",
                    node="content_reader",
                    model=exc.model,
                    status_code=exc.status_code,
                    attempts=exc.attempts,
                    original_error=exc.original_error,
                    is_retryable=exc.is_retryable,
                ) from exc

            page = PageContent(
                url=url,
                title=title,
                raw_content=raw_content[:10_000],
                summary=summary,
                word_count=len(raw_content.split()),
                extraction_method=extraction_method,
                source_id=sid,
            )
            page_dict = page.to_dict()
            await cache.set("page", url, page_dict)
            pages.append(page_dict)

    logger.info(
        f"content_reader: returning {len(pages)} pages, "
        f"{len(evidence_update)} chunks ({len(errors)} errors)"
    )
    existing_evidence = state.get("evidence") or {}
    new_chunk_ids = [cid for cid in evidence_update if cid not in existing_evidence]
    loop_logger.info(
        json.dumps(
            {
                "event": "content_extracted",
                "iteration": state.get("iteration", 0),
                "pages_processed": len(pages),
                "new_sources_added": len(sources_update),
                "new_chunks_added": len(new_chunk_ids),
                "total_sources": len(existing_sources) + len(sources_update),
                "total_chunks": len(existing_evidence) + len(new_chunk_ids),
            }
        )
    )

    return {
        "scraped_content": pages,
        "sources": sources_update,
        "evidence": evidence_update,
        "llm_stats": tracker.delta,
        "status": "content_read_complete",
        "errors": errors,
    }
