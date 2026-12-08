"""Agent sub-package for the Multi-Agent Research Assistant.

Each agent is an async node function with the signature::

    async def agent_name(state: ResearchState) -> dict[str, Any]

Agents return partial state updates that LangGraph merges into the
shared :class:`~src.state.ResearchState`.
"""

from src.agents.analyst import analyst
from src.agents.arxiv_retriever import arxiv_retriever
from src.agents.content_reader import content_reader
from src.agents.critic import critic
from src.agents.edgar_retriever import edgar_retriever
from src.agents.gap_checker import gap_checker
from src.agents.human_review import human_review
from src.agents.source_selector import source_selector
from src.agents.supervisor import route_supervisor, supervisor
from src.agents.web_searcher import web_searcher
from src.agents.writer import writer

__all__ = [
    "analyst",
    "arxiv_retriever",
    "content_reader",
    "critic",
    "edgar_retriever",
    "gap_checker",
    "human_review",
    "route_supervisor",
    "source_selector",
    "supervisor",
    "web_searcher",
    "writer",
]
