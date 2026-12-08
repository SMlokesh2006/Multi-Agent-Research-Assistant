"""Central configuration for the Multi-Agent Research Assistant."""

import os
import sys
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class GeminiConfig:
    """Configuration for the Gemini Flash LLM."""

    model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    fallback_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "gemini-4-hydrogen").strip()
    )
    temperature: float = 0.3
    max_output_tokens: int = 8192
    rpm_limit: int = field(default_factory=lambda: int(os.getenv("GEMINI_RPM_LIMIT", "15")))
    max_attempts: int = field(default_factory=lambda: int(os.getenv("GEMINI_MAX_ATTEMPTS", "4")))
    retry_base_delay: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_RETRY_BASE_DELAY", "1.0"))
    )
    retry_max_delay: float = field(
        default_factory=lambda: float(os.getenv("GEMINI_RETRY_MAX_DELAY", "16.0"))
    )
    validate_on_startup: bool = field(
        default_factory=lambda: _parse_bool(
            os.getenv("GEMINI_VALIDATE_ON_STARTUP"), default=True
        )
    )


@dataclass(frozen=True)
class TavilyConfig:
    """Configuration for the Tavily search API."""

    api_key: str = field(default_factory=lambda: os.getenv("TAVILY_API_KEY", ""))
    max_results: int = 5
    search_depth: str = "advanced"  # "basic" (1 credit) or "advanced" (2 credits)
    include_raw_content: bool = False


@dataclass(frozen=True)
class ArxivConfig:
    """Configuration for the arXiv Atom API retriever."""

    max_results: int = field(default_factory=lambda: int(os.getenv("ARXIV_MAX_RESULTS", "5")))
    categories: list[str] = field(default_factory=lambda: _parse_csv(os.getenv("ARXIV_CATEGORIES")))
    fetch_fulltext: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ARXIV_FETCH_FULLTEXT"), default=False)
    )
    recency_bias: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("ARXIV_RECENCY_BIAS"), default=False)
    )
    cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("ARXIV_CACHE_TTL_HOURS", "24"))
    )
    min_interval_seconds: float = field(
        default_factory=lambda: float(os.getenv("ARXIV_MIN_INTERVAL_SECONDS", "3.0"))
    )
    user_agent: str = field(
        default_factory=lambda: os.getenv(
            "ARXIV_USER_AGENT",
            "MultiAgentResearchAssistant/0.1 (academic-research-client)",
        )
    )


@dataclass(frozen=True)
class EdgarConfig:
    """Configuration for the SEC EDGAR retriever."""

    max_results: int = field(default_factory=lambda: int(os.getenv("EDGAR_MAX_RESULTS", "3")))
    max_chunks_per_filing: int = field(
        default_factory=lambda: int(os.getenv("EDGAR_MAX_CHUNKS_PER_FILING", "30"))
    )
    include_prior_year: bool = field(
        default_factory=lambda: _parse_bool(os.getenv("EDGAR_INCLUDE_PRIOR_YEAR"), default=False)
    )
    cache_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("EDGAR_CACHE_TTL_HOURS", "720"))
    )
    tickers_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("EDGAR_TICKERS_TTL_HOURS", "168"))
    )
    rps_limit: float = field(default_factory=lambda: float(os.getenv("EDGAR_RPS_LIMIT", "5.0")))

    @property
    def user_agent(self) -> str:
        """Read SEC_USER_AGENT dynamically so env overrides and tests always take effect."""
        return os.getenv("SEC_USER_AGENT", "").strip()


_DEFAULT_DOMAIN_DENYLIST = ["youtube.com", "youtu.be", "vimeo.com", "tiktok.com"]
_DEFAULT_PRIMARY_DOMAINS = [
    "arxiv.org",
    "sec.gov",
    "aclanthology.org",
    "openreview.net",
    "proceedings.neurips.cc",
    "proceedings.mlr.press",
    "pytorch.org",
    "python.org",
    "w3.org",
    "nist.gov",
]
_DEFAULT_SECONDARY_DOMAINS = [
    "databricks.com",
    "anthropic.com",
    "openai.com",
    "research.google",
    "ai.meta.com",
    "aws.amazon.com",
    "cloud.google.com",
    "learn.microsoft.com",
    "microsoft.com",
    "huggingface.co",
    "nature.com",
    "science.org",
    "ieee.org",
    "acm.org",
    "reuters.com",
]
_DEFAULT_LOW_TIER_DOMAINS = [
    "medium.com",
    "linkedin.com",
    "dev.to",
    "substack.com",
    "github.com",
    "reddit.com",
    "quora.com",
    "hashnode.dev",
    "towardsdatascience.com",
]


@dataclass(frozen=True)
class SourceQualityConfig:
    """Configuration for source filtering, domain caps, and quality tiers."""

    domain_denylist: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("DOMAIN_DENYLIST"))
        or list(_DEFAULT_DOMAIN_DENYLIST)
    )
    max_results_per_domain: int = field(
        default_factory=lambda: int(os.getenv("MAX_RESULTS_PER_DOMAIN", "2"))
    )
    max_low_tier_sources: int = field(
        default_factory=lambda: int(os.getenv("MAX_LOW_TIER_SOURCES", "2"))
    )
    primary_domains: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("PRIMARY_DOMAINS"))
        or list(_DEFAULT_PRIMARY_DOMAINS)
    )
    secondary_domains: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("SECONDARY_DOMAINS"))
        or list(_DEFAULT_SECONDARY_DOMAINS)
    )
    low_tier_domains: list[str] = field(
        default_factory=lambda: _parse_csv(os.getenv("LOW_TIER_DOMAINS"))
        or list(_DEFAULT_LOW_TIER_DOMAINS)
    )


@dataclass(frozen=True)
class CacheConfig:
    """Configuration for the response cache."""

    db_path: str = "cache.db"
    search_ttl_hours: int = field(default_factory=lambda: int(os.getenv("CACHE_TTL_HOURS", "24")))
    page_ttl_hours: int = 168  # 7 days
    llm_ttl_hours: int = 72  # 3 days
    arxiv_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("ARXIV_CACHE_TTL_HOURS", "24"))
    )
    edgar_ttl_hours: int = field(
        default_factory=lambda: int(os.getenv("EDGAR_CACHE_TTL_HOURS", "720"))
    )


@dataclass(frozen=True)
class PersistenceConfig:
    """Configuration for session persistence."""

    checkpoint_db: str = "checkpoints.db"
    memory_db: str = "research_memory.db"


def _default_server_host() -> str:
    """Default to loopback on Windows to avoid firewall prompts and unreachable 0.0.0.0 URLs."""
    return os.getenv("SERVER_HOST", "127.0.0.1" if sys.platform == "win32" else "0.0.0.0")


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the FastAPI server."""

    host: str = field(default_factory=_default_server_host)
    port: int = field(default_factory=lambda: int(os.getenv("SERVER_PORT", "8000")))
    cors_origins: list[str] = field(default_factory=lambda: ["*"])


@dataclass(frozen=True)
class ResearchConfig:
    """Configuration for research pipeline bounds, chunk budgets, and Critic gates."""

    max_research_iterations: int = field(
        default_factory=lambda: int(os.getenv("MAX_RESEARCH_ITERATIONS", "3"))
    )
    max_revisions: int = field(default_factory=lambda: int(os.getenv("MAX_REVISIONS", "2")))
    critic_min_support_rate: float = field(
        default_factory=lambda: float(os.getenv("CRITIC_MIN_SUPPORT_RATE", "0.85"))
    )
    critic_min_coverage: float = field(
        default_factory=lambda: float(os.getenv("CRITIC_MIN_COVERAGE", "0.8"))
    )
    gap_similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("GAP_SIMILARITY_THRESHOLD", "0.6"))
    )
    analyst_max_chunks: int = field(
        default_factory=lambda: int(os.getenv("ANALYST_MAX_CHUNKS", "45"))
    )
    writer_max_chunks: int = field(
        default_factory=lambda: int(os.getenv("WRITER_MAX_CHUNKS", "45"))
    )
    max_chunks_per_source_prompt: int = field(
        default_factory=lambda: int(os.getenv("MAX_CHUNKS_PER_SOURCE_PROMPT", "5"))
    )
    max_aspect_source_share: float = field(
        default_factory=lambda: float(os.getenv("MAX_ASPECT_SOURCE_SHARE", "0.3"))
    )
    content_reader_max_sources: int = field(
        default_factory=lambda: int(os.getenv("CONTENT_READER_MAX_SOURCES", "8"))
    )
    analyst_max_sources: int = field(
        default_factory=lambda: int(os.getenv("ANALYST_MAX_SOURCES", "10"))
    )


@dataclass(frozen=True)
class Settings:
    """Root settings object aggregating all config sections."""

    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    tavily: TavilyConfig = field(default_factory=TavilyConfig)
    arxiv: ArxivConfig = field(default_factory=ArxivConfig)
    edgar: EdgarConfig = field(default_factory=EdgarConfig)
    source_quality: SourceQualityConfig = field(default_factory=SourceQualityConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    persistence: PersistenceConfig = field(default_factory=PersistenceConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)

    @property
    def max_revisions(self) -> int:
        return self.research.max_revisions

    @property
    def google_api_key(self) -> str:
        key = os.getenv("GOOGLE_API_KEY", "")
        if not key:
            raise ValueError("GOOGLE_API_KEY not set. Copy .env.example to .env and add your key.")
        return key

    @property
    def langsmith_enabled(self) -> bool:
        return bool(os.getenv("LANGSMITH_API_KEY"))


# ── Singleton ────────────────────────────────────────────────
settings = Settings()
