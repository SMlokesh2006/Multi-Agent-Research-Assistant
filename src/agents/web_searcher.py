"""Web Searcher agent — executes search queries via the Tavily API.

Reads ``search_queries`` from state, searches each query through Tavily,
caches results to avoid redundant API calls, deduplicates URLs across
queries, registers SourceDocument entries, and returns serialized
SearchResult and SourceDocument dicts.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from tavily import AsyncTavilyClient

from src.config import settings
from src.state import (
    ResearchState,
    SearchResult,
    SourceDocument,
    classify_source_tier,
    extract_domain,
    normalize_url,
)
from src.utils.aspects import classify_aspect
from src.utils.cache import get_cache

logger = logging.getLogger(__name__)
loop_logger = logging.getLogger("research.loop")


def _is_denylisted_domain(host: str) -> bool:
    denylist = settings.source_quality.domain_denylist
    return any(host == d or host.endswith(f".{d}") for d in denylist)


def _filter_search_results(results_data: list[dict]) -> list[dict]:
    """Drop denylisted domains (e.g. YouTube) and cap results per domain."""
    max_per_domain = settings.source_quality.max_results_per_domain
    tier_rank = {"primary": 0, "secondary": 1, "low": 2}

    # Prefer higher-tier sources first while preserving Tavily score within tier
    ranked = sorted(
        results_data,
        key=lambda item: (
            tier_rank.get(classify_source_tier(item.get("url", ""), "web"), 1),
            -float(item.get("score", 0.0)),
        ),
    )
    domain_counts: dict[str, int] = {}
    filtered: list[dict] = []
    for item in ranked:
        url = item.get("url", "")
        host = extract_domain(url)
        if not url or not host:
            continue
        if _is_denylisted_domain(host):
            logger.info("web_searcher: dropped denylisted domain %s (%s)", host, url[:60])
            continue
        if domain_counts.get(host, 0) >= max_per_domain:
            continue
        domain_counts[host] = domain_counts.get(host, 0) + 1
        filtered.append(item)
    return filtered


def _next_local_source_id(
    existing: dict[str, Any],
    pending: dict[str, Any],
    branch_id: str = "",
) -> str:
    """Return the next unused source ID (branch-scoped when running in parallel)."""
    if branch_id:
        idx = 1
        while f"{branch_id}_S{idx}" in pending or f"{branch_id}_S{idx}" in existing:
            idx += 1
        return f"{branch_id}_S{idx}"

    max_num = 0
    for sid in (*existing.keys(), *pending.keys()):
        match = re.fullmatch(r"S(\d+)", str(sid))
        if match:
            max_num = max(max_num, int(match.group(1)))
    return f"S{max_num + 1}"


def _build_tavily_client() -> AsyncTavilyClient:
    """Create a Tavily async client from settings."""
    if not settings.tavily.api_key:
        raise ValueError("TAVILY_API_KEY not set. Copy .env.example to .env and add your key.")
    return AsyncTavilyClient(api_key=settings.tavily.api_key)


async def web_searcher(state: ResearchState | str | dict) -> dict[str, Any]:
    """Search the web for one or more queries.

    This agent supports both sequential and parallel (fan-out) execution.
    If called with a string, it searches that single query.
    If called with ResearchState, it searches all ``state['search_queries']``.
    """
    branch_id = ""
    if isinstance(state, str):
        queries = [state]
    elif isinstance(state, dict) and "query" in state and "search_queries" not in state:
        queries = [state["query"]]
        branch_id = str(state.get("branch_id", ""))
    else:
        queries = state.get("search_queries", [])
        branch_id = str(state.get("branch_id", ""))

    if not queries:
        logger.warning("web_searcher called with no search_queries")
        return {"search_results": [], "sources": {}}

    logger.info(f"web_searcher: searching {len(queries)} queries")

    cache = get_cache(
        db_path=settings.cache.db_path,
        search_ttl_hours=settings.cache.search_ttl_hours,
        page_ttl_hours=settings.cache.page_ttl_hours,
        llm_ttl_hours=settings.cache.llm_ttl_hours,
        arxiv_ttl_hours=settings.cache.arxiv_ttl_hours,
        edgar_ttl_hours=settings.cache.edgar_ttl_hours,
    )
    client = _build_tavily_client()

    all_results: list[dict] = []
    sources_update: dict[str, dict] = {}
    seen_urls: set[str] = set()
    url_to_sid: dict[str, str] = {}
    errors: list[str] = []

    existing_sources: dict[str, dict] = {}
    if isinstance(state, dict):
        existing_sources = dict(state.get("sources") or {})
        for sid, src in existing_sources.items():
            norm = normalize_url(src.get("url", ""))
            if norm:
                seen_urls.add(norm)
                url_to_sid[norm] = sid
        for existing in state.get("search_results", []):
            norm = normalize_url(existing.get("url", ""))
            if norm:
                seen_urls.add(norm)

    for query in queries:
        try:
            cached = await cache.get("search", query)
            if cached is not None:
                logger.info(f"web_searcher: cache hit for '{query[:60]}'")
                results_data = cached
            else:
                logger.info(f"web_searcher: searching Tavily for '{query[:60]}'")
                response = await client.search(
                    query=query,
                    max_results=settings.tavily.max_results,
                    search_depth=settings.tavily.search_depth,
                    include_raw_content=settings.tavily.include_raw_content,
                )
                results_data = response.get("results", [])
                await cache.set("search", query, results_data)

            for item in _filter_search_results(results_data):
                url = item.get("url", "")
                norm_url = normalize_url(url)
                if not url or not norm_url or norm_url in seen_urls:
                    continue

                seen_urls.add(norm_url)
                title = item.get("title", "")
                score = float(item.get("score", 0.0))

                source_id = url_to_sid.get(norm_url)
                if not source_id:
                    source_id = _next_local_source_id(
                        existing_sources, sources_update, branch_id=branch_id
                    )
                    url_to_sid[norm_url] = source_id
                    q_aspect_map = state.get("query_aspect_map", {}) if isinstance(state, dict) else {}
                    req_aspects = state.get("required_aspects", []) if isinstance(state, dict) else []
                    aspect = q_aspect_map.get(query) or classify_aspect(
                        f"{query} {title}", req_aspects
                    )
                    source_doc = SourceDocument(
                        source_id=source_id,
                        source_type="web",
                        title=title,
                        url=url,
                        metadata={"query": query, "score": score, "aspect": aspect},
                    )
                    sources_update[source_id] = source_doc.to_dict()

                result = SearchResult(
                    url=url,
                    title=title,
                    snippet=item.get("content", ""),
                    score=score,
                    source_id=source_id,
                )
                all_results.append(result.to_dict())

        except Exception as exc:
            logger.exception("web_searcher: error searching '%s': %s", query[:60], exc)
            raise RuntimeError(f"Web search failed for '{query[:60]}': {exc}") from exc

    logger.info(
        f"web_searcher: returning {len(all_results)} unique results, "
        f"{len(sources_update)} sources"
    )
    loop_logger.info(
        json.dumps(
            {
                "event": "search_batch_complete",
                "queries": queries,
                "new_sources_local": len(sources_update),
                "new_results": len(all_results),
                "existing_sources_seen": len(existing_sources),
            }
        )
    )

    return {
        "search_results": all_results,
        "sources": sources_update,
        "status": "search_complete",
        "errors": errors,
    }
