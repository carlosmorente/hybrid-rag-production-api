from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    model: str
    tier: str
    reason: str


COMPLEX_KEYWORDS = {"compare", "synthesize", "architecture", "trade-off", "analyze", "multi-step", "compara", "analiza"}


def route_query(query: str, context_tokens: int) -> RouteDecision:
    """Routes simple lookups to fast/cheap models and deep reasoning tasks to flagship models."""
    normalized = query.lower()
    has_reasoning_cue = any(kw in normalized for kw in COMPLEX_KEYWORDS)

    if context_tokens > 6000 or has_reasoning_cue or len(query.split()) > 35:
        return RouteDecision(
            model="gpt-4o",
            tier="reasoning",
            reason="High context length or multi-step analytical query detected.",
        )

    return RouteDecision(
        model="gpt-4o-mini",
        tier="fast",
        reason="Factual lookup suitable for low-latency inference.",
    )
