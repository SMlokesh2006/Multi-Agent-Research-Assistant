r"""Manual smoke test for real arXiv and SEC EDGAR retrieval.

Usage (requires SEC_USER_AGENT env var for SEC EDGAR):
    $env:SEC_USER_AGENT = "MultiAgentResearchAssistant/1.0 (you@example.com)"
    .\.venv\Scripts\python.exe scripts\smoke_sources.py
"""

from __future__ import annotations

import asyncio
import os
import sys

from src.agents.arxiv_retriever import arxiv_retriever
from src.agents.edgar_retriever import edgar_retriever


async def main() -> None:
    print("=== 1. arXiv Smoke Test ===")
    arxiv_out = await arxiv_retriever(
        "retrieval augmented generation vs fine-tuning LLM benchmarks"
    )
    print(f"arXiv sources: {len(arxiv_out['sources'])}")
    print(f"arXiv chunks:  {len(arxiv_out['evidence'])}")
    for sid, src in list(arxiv_out["sources"].items())[:2]:
        print(f"  [{sid}] {src['title']} ({src['url']})")
    if arxiv_out["evidence"]:
        sample_cid, sample_chunk = next(iter(arxiv_out["evidence"].items()))
        print(f"  Sample chunk [{sample_cid}] ({sample_chunk.get('location')}):")
        print(f"  {sample_chunk['text'][:250]}...\n")

    print("=== 2. SEC EDGAR Smoke Test ===")
    if not os.getenv("SEC_USER_AGENT"):
        print("SEC_USER_AGENT is not set. Set it with your contact email to run EDGAR:")
        print('  $env:SEC_USER_AGENT = "ResearchSmokeTest/1.0 (you@example.com)"')
        sys.exit(1)

    edgar_out = await edgar_retriever("Apple AAPL 10-K risk factors")
    print(f"EDGAR sources: {len(edgar_out['sources'])}")
    print(f"EDGAR chunks:  {len(edgar_out['evidence'])}")
    for sid, src in list(edgar_out["sources"].items())[:2]:
        meta = src.get("metadata") or {}
        print(
            f"  [{sid}] {meta.get('company')} {meta.get('form_type')} "
            f"filed {meta.get('filing_date')} ({src['url']})"
        )
    if edgar_out["evidence"]:
        sample_cid, sample_chunk = next(iter(edgar_out["evidence"].items()))
        print(f"  Sample chunk [{sample_cid}] ({sample_chunk.get('location')}):")
        print(f"  {sample_chunk['text'][:250]}...")


if __name__ == "__main__":
    asyncio.run(main())
