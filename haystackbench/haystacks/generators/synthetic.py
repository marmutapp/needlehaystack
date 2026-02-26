"""Synthetic paragraph generator for custom domain haystacks."""
from __future__ import annotations

import random
from typing import Optional


_TECH_SENTENCES = [
    "The system architecture relies on a distributed microservices pattern to ensure scalability.",
    "Throughput is measured in transactions per second and varies based on computational load.",
    "The algorithm achieves O(n log n) complexity in the average case through divide-and-conquer.",
    "Data is partitioned across multiple storage nodes using consistent hashing.",
    "The protocol implements exponential backoff to handle transient network failures gracefully.",
    "Latency measurements are recorded using monotonic clocks to avoid clock skew issues.",
    "The indexing layer uses an inverted index structure for efficient full-text search operations.",
    "Authentication tokens are signed using asymmetric cryptography with RSA-256 keys.",
    "The cache eviction policy follows a least-recently-used strategy with a configurable TTL.",
    "Message queuing decouples producers from consumers, enabling independent scaling.",
    "The compression algorithm reduces storage requirements by approximately forty percent.",
    "Circuit breakers prevent cascading failures by isolating degraded service dependencies.",
    "Replication is performed synchronously to ensure strong consistency guarantees.",
    "The query planner generates execution plans based on table statistics and cardinality estimates.",
    "Event sourcing enables full audit trails and temporal queries over historical state.",
]

_SCIENCE_SENTENCES = [
    "The experiment was conducted under controlled temperature conditions to minimize variance.",
    "Statistical significance was evaluated using a two-tailed t-test with alpha equal to 0.05.",
    "The sample was prepared using standard centrifugation protocols at 10,000 revolutions per minute.",
    "Observations were recorded at 30-second intervals throughout the 24-hour experimental period.",
    "The control group showed no statistically significant change from baseline measurements.",
    "Correlation coefficients were computed using Pearson's method for normally distributed data.",
    "The reaction kinetics follow a first-order rate law under the specified conditions.",
    "Electron microscopy revealed the presence of nanostructures with dimensions below 50 nanometers.",
    "The spectroscopic analysis confirmed the presence of characteristic absorption peaks.",
    "Gene expression levels were quantified using reverse transcription polymerase chain reaction.",
]

_GENERAL_SENTENCES = [
    "The committee reviewed the proposal and recommended further analysis before implementation.",
    "Historical records indicate that the organization was founded in the early twentieth century.",
    "The annual report highlighted improvements in operational efficiency and cost reduction.",
    "Participants were selected using stratified random sampling to ensure demographic diversity.",
    "The framework provides a structured approach to problem decomposition and solution design.",
    "Documentation was updated to reflect recent changes to the underlying specification.",
    "The evaluation criteria included both quantitative metrics and qualitative assessments.",
    "Coordination between teams improved significantly following the introduction of new workflows.",
]


def generate_synthetic_text(
    target_chars: int = 50000,
    domain: str = "general",
    seed: Optional[int] = None,
) -> str:
    """Generate synthetic text for use as a haystack.

    Args:
        target_chars: Approximate target character count.
        domain: Text domain — 'tech', 'science', or 'general'.
        seed: Random seed for reproducibility.

    Returns:
        Synthetic text string.
    """
    rng = random.Random(seed)

    if domain == "tech":
        sentences = _TECH_SENTENCES
    elif domain == "science":
        sentences = _SCIENCE_SENTENCES
    else:
        sentences = _GENERAL_SENTENCES + _TECH_SENTENCES

    paragraphs: list[str] = []
    total_chars = 0
    para_idx = 0

    while total_chars < target_chars:
        # Build a paragraph of 4-8 sentences
        num_sentences = rng.randint(4, 8)
        para_sentences = [rng.choice(sentences) for _ in range(num_sentences)]
        para = " ".join(para_sentences)
        paragraphs.append(para)
        total_chars += len(para)
        para_idx += 1

    return "\n\n".join(paragraphs)
