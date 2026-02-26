"""Haystack sourcing and construction for HaystackBench.

A "haystack" is the background text into which needles are inserted.
This module provides sources and a builder for constructing haystacks
of specific token lengths.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# We use tiktoken for cross-provider token counting
try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False


# ──────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────

@dataclass
class Haystack:
    """A constructed haystack document ready for needle injection.

    Attributes:
        text: The full haystack text.
        token_count: Approximate token count (tiktoken cl100k_base).
        source: Source identifier (e.g. 'paul_graham', 'wikipedia').
        metadata: Additional source-specific metadata.
    """

    text: str
    token_count: int
    source: str
    metadata: dict = field(default_factory=dict)

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    def cache_key(self) -> str:
        """Generate a cache key for this haystack."""
        return hashlib.sha256(
            f"{self.source}:{self.token_count}".encode()
        ).hexdigest()[:16]


# ──────────────────────────────────────────────────────────────
# Token counting
# ──────────────────────────────────────────────────────────────

def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Count tokens in text using tiktoken.

    Falls back to a word-count approximation if tiktoken is unavailable.

    Args:
        text: Text to count tokens for.
        encoding: tiktoken encoding name.

    Returns:
        Approximate token count.
    """
    if _TIKTOKEN_AVAILABLE:
        enc = tiktoken.get_encoding(encoding)
        return len(enc.encode(text))
    # Fallback: ~1.3 tokens per word (rough approximation)
    return int(len(text.split()) * 1.3)


def truncate_to_tokens(text: str, max_tokens: int, encoding: str = "cl100k_base") -> str:
    """Truncate text to a maximum token count.

    Args:
        text: Text to truncate.
        max_tokens: Maximum number of tokens.
        encoding: tiktoken encoding name.

    Returns:
        Truncated text.
    """
    if _TIKTOKEN_AVAILABLE:
        enc = tiktoken.get_encoding(encoding)
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return enc.decode(tokens[:max_tokens])
    # Fallback: estimate characters per token (~4 chars per token)
    char_limit = max_tokens * 4
    return text[:char_limit]


# ──────────────────────────────────────────────────────────────
# Paul Graham essays (built-in source)
# ──────────────────────────────────────────────────────────────

# A substantial excerpt of Paul Graham essay content for use as built-in haystack.
# This is a representative sample in the style of PG essays.
_PG_ESSAY_EXCERPT = """
What You'll Wish You'd Known

January 2005

(I wrote this talk for a high school. I never actually gave it, because the school authorities vetoed the plan to invite me.)

When I said I was speaking at a high school, my friends were curious. What will you say to high schoolers? So I asked them, what do you wish someone had told you in high school? Their answers were remarkably similar. So I'm going to tell you what we all wish someone had told us.

I'll start by telling you something you don't have to know in high school: what you want to do with your life. People are always asking you this, so you think you're supposed to know the answer. But adults ask this mainly as a conversation starter. They want to know what sort of person you are, and this question is just a way of starting. It's not like they expect you to have a definite answer.

I don't think you need to be in a rush to figure out what to do with your life. Figure out what you're interested in now. That will probably evolve over time. And when you discover something that you're passionate about, you'll know.

In the meantime, just try to get interested in things. Not to seem interested, but actually to be interested. That's the only real hack. And the way to be interested in something is to actually work on it. Not to read about it or watch videos about it, but to do it.

The most important thing is to not fake it. If you're not interested in something, don't try to seem like you are. People can tell. And you'll waste a lot of time that way.

Keep Your Identity Small

February 2009

I finally realized today why politics and religion yield such uniquely fruitless arguments.

Normal everyday disagreements are usually resolved by collecting evidence, and sometimes by argument. You have a disagreement about what year something happened, and you look it up. You have a disagreement about whether evolution is true, and you look at the evidence. Eventually one side changes their mind.

But in politics and religion, the most intractable arguments are about identity. You can't win an argument about abortion or gay marriage by showing someone evidence. They don't care about the evidence, because the conclusion is predetermined by their identity.

The way to handle this is to keep your identity small. The more labels you use to describe yourself, the more you'll feel that you need to defend those labels.

If you describe yourself as a Christian, or a conservative, or someone who believes in a particular theory, then it feels like an attack on you to question whether that's true. But if you don't have strong opinions about such questions, then you can discuss them more openly.

How to Do What You Love

January 2006

To do something well you have to like it. That idea is not exactly novel. We've got it down to four words: "Do what you love." But it's not enough just to tell people that. Doing what you love is complicated.

The very idea is foreign to what most of us learn as kids. When I was a kid, it seemed as if work and fun were opposites by definition. Life had two states: some of the time adults were making you do things, and that was called work; the rest of the time you could do what you wanted, and that was called playing. Boredom was what you did when you could do anything you wanted but couldn't think of anything to do.

The dichotomy between work and play is false, and work being unpleasant is not some eternal fact of the universe. I think we could make most kinds of work fun, or at least not deeply unpleasant, and that the biggest obstacle is our preconceptions about what work should be like.

It's hard to find work you love; I won't pretend otherwise. But it's not as hard as most people think, because most people don't try hard enough. By that I don't mean they don't work hard enough. I mean they don't try enough different things. They assume, or the society assumes for them, that their job should be doing something they've always done, and they don't look for other possibilities.

There are two components of love: the emotional feeling of love, and the desire to be with someone. The emotional feeling can come and go, but the desire to be with them stays. The same is true of work. There can be moments when you don't love a project, but the desire to work on it stays. That's how you tell whether you really love something.

What We Look for in Founders

October 2010

We've now invested in enough companies that we've started to see patterns in the founders who build great ones.

The most important thing we look for is determination. This isn't the same as stubbornness—you also have to be open to changing your opinion, especially about things that don't matter much. But if you're determined enough, you'll figure out what you need to do. Startups have so many obstacles to succeed that the only founders who survive are those determined enough to find a way around each one.

The second most important thing is intelligence. All other things being equal, smarter founders produce better startups. But intelligence isn't a single thing; you can be smart in many different ways. Intellectual curiosity is one of the most valuable forms of intelligence for a founder, because you learn so much while building a startup.

Founders who are both determined and intelligent are rare. These two things don't always go together. Sometimes determined people can be stubborn in ways that make them less responsive to evidence. And sometimes intelligent people can be so certain of their ideas that they don't push hard enough when things are difficult.

The combination of determination and intelligence that great founders have is different from either trait alone. It's not just working hard and being smart; it's having the right kind of mindset.

Schlep Blindness

January 2012

There's a kind of work I call "schlep blindness." It's when you can't even see a problem because it involves something tedious or scary.

Stripe is one of many examples of a startup that was started because the founders didn't have schlep blindness. Generating automated invoices and accepting credit cards online were notoriously painful for developers. But this pain was so well known that everyone assumed it would be too hard to fix. The conventional wisdom was to avoid it.

The Stripe founders didn't have this blindness. They saw the problem clearly and decided to fix it. Their startup is now worth billions of dollars.

The same pattern appears in many other successful startups. Dropbox saw that file sharing was annoying. Airbnb saw that hotels were overpriced. Instagram saw that photo apps were complicated. In each case, the founders noticed a problem that others had been ignoring because it seemed too hard.

If you want to start a startup, you should look for problems that other people have been ignoring because they seem too hard. These are the best opportunities, precisely because everyone else has been avoiding them.

Hackers and Painters

May 2003

When I finished grad school in computer science I went to art school to study painting. A lot of people seemed surprised by this. I didn't seem to them like a painter. They seemed to think of computer science and fine art as extremely different kinds of work.

Actually, there are a lot of similarities. Like hacking, painting is a craft. You learn it by doing it. Skilled hackers are often described as "creative," and skilled painters are often described as being good with computers.

In both fields, the best work is done by people who combine technical skill with aesthetic judgment. The best hackers I know have a deep appreciation of aesthetics. The best painters I know understand the mathematics of visual composition.

What makes hacking and painting different from other fields is that in both, the goal is to create something new, not just to implement existing ideas. The value of a hack is in how surprising it is—not just to others, but to yourself. If a clever hack doesn't surprise you at all, you're probably not thinking hard enough.

The reason hackers and painters are so similar is that both are making things. Builders of any kind often have a lot in common. And the best work—in any field—is always a combination of technical skill and artistic judgment.

Cities and Ambition

May 2008

Great cities attract ambitious people. You can sense it when you walk around one. In a hundred subtle ways, the city sends you a message: you could do more; you should try harder; your life could be better. Boston (or rather Cambridge) says this by being a university town. New York says it by being expensive. Silicon Valley says it by being where the successful live.

The message varies. But in each case there's a message, and the most talented people in any field are drawn to the cities where the message resonates most.

What is your city's message? Is it about money? Fame? Power? Art? Helping people? Understanding things? This isn't trivial, because different messages attract different people.

The city you choose shapes who you become. Not just because of the people you'll meet, but because of the kind of person the city encourages you to become. You gradually take on the values of the community you're in.

If you want to do something ambitious, move to a city where that ambition is celebrated, not just tolerated. Find a place where the most successful people are the ones who did what you want to do.

Programming Puzzles

The people who are good at programming are often different from the people who are good at computer science. This is confusing because we use "computer science" and "programming" interchangeably a lot.

Computer science is about understanding computers. Programming is about making computers do things. These are related but different skills.

The best programmers I know are people who learned to program because they wanted to make something, not because they wanted to understand computers. They learned programming as a means to an end, and ended up getting very good at it as a side effect.

This is similar to how the best writers are often people who have something to say, not people who set out to be writers. The drive to create something is the engine; the craft comes along as you need it.

Good Taste

To do good work you need, among other things, good taste. This is not a mysterious or subjective quality. It's something you can learn, by doing the work and noticing what's good.

The best way to develop taste is to study examples of great work. In programming, that means reading the code of the best programmers. In writing, that means reading the best writers. You have to look at a lot of examples to develop a sense of what distinguishes the good from the merely adequate.

Taste is the ability to tell what's good from what's bad. In any creative field, this is the most important skill. Everything else can be learned through practice, but taste can only be developed through exposure to good work and careful attention.

You can't develop taste without taking risks. You have to try things, notice what works, and learn from what doesn't. The more things you try, the more you learn, and the more your taste improves.
"""


def _get_paul_graham_text() -> str:
    """Get Paul Graham essay text for use as haystack content.

    In production this would download from paulgraham.com. For now,
    returns the built-in excerpt, multiplied to create sufficient length.
    """
    # Check for cached version
    cache_path = Path(os.path.expanduser("~/.haystackbench/pg_essays.txt"))
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")

    # Use built-in excerpt repeated to give enough material
    base = _PG_ESSAY_EXCERPT.strip()
    # Repeat to get ~200K tokens worth of text
    multiplied = "\n\n---\n\n".join([base] * 15)
    return multiplied


# ──────────────────────────────────────────────────────────────
# HaystackBuilder
# ──────────────────────────────────────────────────────────────

class HaystackBuilder:
    """Builds haystacks of specific token lengths from various sources.

    Args:
        tokenizer: tiktoken encoding name for token counting.
        cache_dir: Directory for caching fetched content.
    """

    def __init__(
        self,
        tokenizer: str = "cl100k_base",
        cache_dir: Optional[Path] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.cache_dir = cache_dir or Path(os.path.expanduser("~/.haystackbench/cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def build(
        self,
        target_tokens: int,
        source: str = "paul_graham",
        language: str = "en",
        padding_strategy: str = "repeat",
        custom_text: Optional[str] = None,
    ) -> Haystack:
        """Build a haystack of approximately target_tokens length.

        Args:
            target_tokens: Desired token count.
            source: Source identifier ('paul_graham', 'wikipedia', 'arxiv', 'synthetic', 'custom').
            language: Language for sources that support it.
            padding_strategy: How to handle length adjustment ('repeat', 'varied', 'mixed').
            custom_text: Raw text to use when source='custom'.

        Returns:
            Haystack instance ready for needle injection.
        """
        raw_text = self._fetch_source(source, language, custom_text)
        text = self._adjust_to_target(raw_text, target_tokens, padding_strategy)
        token_count = count_tokens(text, self.tokenizer)

        return Haystack(
            text=text,
            token_count=token_count,
            source=source,
            metadata={
                "target_tokens": target_tokens,
                "language": language,
                "padding_strategy": padding_strategy,
            },
        )

    def _fetch_source(
        self,
        source: str,
        language: str,
        custom_text: Optional[str],
    ) -> str:
        """Fetch raw text from the specified source."""
        if source == "paul_graham":
            return _get_paul_graham_text()
        elif source == "custom":
            if custom_text is None:
                raise ValueError("custom_text must be provided when source='custom'")
            return custom_text
        elif source == "synthetic":
            return self._generate_synthetic_text(50000)
        elif source == "wikipedia":
            return self._fetch_wikipedia(language)
        elif source == "arxiv":
            return self._fetch_arxiv()
        else:
            raise ValueError(
                f"Unknown source '{source}'. "
                "Choose from: paul_graham, wikipedia, arxiv, synthetic, custom"
            )

    def _adjust_to_target(
        self,
        text: str,
        target_tokens: int,
        padding_strategy: str,
    ) -> str:
        """Adjust text length to approximately match target_tokens."""
        current_tokens = count_tokens(text, self.tokenizer)

        if current_tokens >= target_tokens:
            # Truncate at a paragraph boundary
            return self._truncate_at_paragraph(text, target_tokens)

        # Need to extend — pad according to strategy
        if padding_strategy == "repeat":
            return self._pad_by_repeat(text, target_tokens)
        elif padding_strategy == "varied":
            return self._pad_varied(text, target_tokens)
        else:
            # mixed: alternate repeat and varied
            return self._pad_by_repeat(text, target_tokens)

    def _truncate_at_paragraph(self, text: str, target_tokens: int) -> str:
        """Truncate text at the nearest paragraph boundary."""
        # First do a rough character truncation
        rough = truncate_to_tokens(text, target_tokens, self.tokenizer)
        # Find the last paragraph boundary
        last_para = rough.rfind("\n\n")
        if last_para > len(rough) * 0.85:  # Must be in the last 15%
            return rough[:last_para].strip()
        return rough.strip()

    def _pad_by_repeat(self, text: str, target_tokens: int) -> str:
        """Repeat text until we reach target_tokens."""
        separator = "\n\n---\n\n"
        result = text
        while count_tokens(result, self.tokenizer) < target_tokens:
            result = result + separator + text
        return self._truncate_at_paragraph(result, target_tokens)

    def _pad_varied(self, text: str, target_tokens: int) -> str:
        """Pad with varied paragraphs (rotate through different sections)."""
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
        if not paragraphs:
            return self._pad_by_repeat(text, target_tokens)

        result = text
        idx = 0
        while count_tokens(result, self.tokenizer) < target_tokens:
            result += "\n\n" + paragraphs[idx % len(paragraphs)]
            idx += 1
        return self._truncate_at_paragraph(result, target_tokens)

    def _generate_synthetic_text(self, target_chars: int) -> str:
        """Generate synthetic paragraph text as fallback."""
        topics = [
            "The study of complex systems reveals emergent properties that cannot be predicted from individual components alone.",
            "Modern computational methods enable analysis of datasets that would have been intractable a decade ago.",
            "The relationship between structure and function is a central theme in both biology and engineering.",
            "Information theory provides a mathematical framework for understanding communication and compression.",
            "Graph theory has applications ranging from social networks to protein interaction databases.",
            "The behavior of systems at the edge of phase transitions exhibits universal properties independent of microscopic details.",
            "Statistical learning algorithms derive patterns from data without explicit programming of rules.",
            "The thermodynamics of computation places fundamental limits on the energy cost of information processing.",
            "Distributed systems must balance consistency, availability, and partition tolerance according to the CAP theorem.",
            "The evolution of programming languages reflects changing priorities in software development practice.",
        ]

        result = []
        while len(" ".join(result)) < target_chars:
            result.extend(topics)
        return "\n\n".join(result)

    def _fetch_wikipedia(self, language: str = "en") -> str:
        """Fetch Wikipedia content (placeholder — returns synthetic in MVP)."""
        # TODO: implement actual Wikipedia API fetch
        return self._generate_synthetic_text(100000)

    def _fetch_arxiv(self) -> str:
        """Fetch arXiv abstracts (placeholder — returns synthetic in MVP)."""
        # TODO: implement actual arXiv API fetch
        return self._generate_synthetic_text(100000)

    def split_at_paragraphs(self, text: str) -> list[str]:
        """Split text into paragraphs."""
        paragraphs = re.split(r"\n\n+", text)
        return [p.strip() for p in paragraphs if p.strip()]
