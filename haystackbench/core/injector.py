"""Depth-based needle injection into haystacks.

The injector places needles at specific depth positions within a haystack,
always at paragraph boundaries for clean insertion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from haystackbench.core.haystack import Haystack, count_tokens, truncate_to_tokens

if TYPE_CHECKING:
    from haystackbench.core.needle import Needle, RelationalNeedle


@dataclass
class InjectionPoint:
    """Metadata about where a needle was injected.

    Attributes:
        needle_text: The needle that was injected.
        requested_depth: The depth that was requested (0.0-1.0).
        actual_depth: The actual depth after paragraph boundary adjustment.
        char_position: Character position in the final document.
        token_position: Approximate token position.
    """

    needle_text: str
    requested_depth: float
    actual_depth: float
    char_position: int
    token_position: int


@dataclass
class InjectedDocument:
    """The result of injecting needles into a haystack.

    Attributes:
        text: Full document text with needle(s) injected.
        token_count: Approximate token count of the full document.
        injection_points: Metadata about each injection.
        haystack_source: Source of the haystack.
        context_length: Target context length.
    """

    text: str
    token_count: int
    injection_points: list[InjectionPoint] = field(default_factory=list)
    haystack_source: str = ""
    context_length: int = 0


class Injector:
    """Injects needles into haystacks at specified depth positions.

    Depth 0.0 = beginning of document, 1.0 = end of document.
    Injection always occurs at paragraph boundaries for clean insertion.

    Args:
        tokenizer: tiktoken encoding name for token position calculation.
    """

    def __init__(self, tokenizer: str = "cl100k_base") -> None:
        self.tokenizer = tokenizer

    def inject(
        self,
        haystack: Haystack,
        needle: "Needle",
        depth: float,
        target_tokens: int,
    ) -> InjectedDocument:
        """Inject a single needle at the specified depth.

        Args:
            haystack: The background text haystack.
            needle: The needle to inject.
            depth: Depth position (0.0=start, 1.0=end).
            target_tokens: Target total token count for the document.

        Returns:
            InjectedDocument with the needle embedded.
        """
        return self.inject_multiple(
            haystack=haystack,
            needles=[needle],
            depths=[depth],
            target_tokens=target_tokens,
        )

    def inject_multiple(
        self,
        haystack: Haystack,
        needles: list["Needle"],
        depths: list[float],
        target_tokens: int,
    ) -> InjectedDocument:
        """Inject multiple needles at specified depths.

        Needles are inserted from deepest to shallowest to preserve
        accurate depth positioning after each insertion.

        Args:
            haystack: The background text haystack.
            needles: List of needles to inject.
            depths: Corresponding depth positions for each needle.
            target_tokens: Target total token count.

        Returns:
            InjectedDocument with all needles embedded.
        """
        if len(needles) != len(depths):
            raise ValueError(
                f"needles and depths must have the same length, "
                f"got {len(needles)} needles and {len(depths)} depths"
            )
        for d in depths:
            if not 0.0 <= d <= 1.0:
                raise ValueError(f"Depth must be in [0.0, 1.0], got {d}")

        # Adjust haystack to target length (leave room for needle text)
        needle_tokens = sum(count_tokens(n.text, self.tokenizer) for n in needles)
        haystack_tokens = target_tokens - needle_tokens - len(needles)  # separators
        haystack_text = truncate_to_tokens(haystack.text, haystack_tokens, self.tokenizer)

        # Split into paragraphs
        paragraphs = self._split_paragraphs(haystack_text)
        if not paragraphs:
            paragraphs = [haystack_text]

        # Sort needles by depth (deepest first for stable insertion)
        needle_depth_pairs = sorted(zip(needles, depths), key=lambda x: x[1], reverse=True)

        injection_points: list[InjectionPoint] = []

        # Work from deepest to shallowest to maintain index stability
        for needle, depth in needle_depth_pairs:
            insert_idx = self._find_insert_index(paragraphs, depth)
            actual_depth = insert_idx / max(len(paragraphs), 1)

            # Insert needle as its own paragraph
            paragraphs.insert(insert_idx, needle.text)

            injection_points.append(InjectionPoint(
                needle_text=needle.text,
                requested_depth=depth,
                actual_depth=actual_depth,
                char_position=0,  # Computed after join
                token_position=0,  # Computed after join
            ))

        final_text = "\n\n".join(paragraphs)

        # Compute actual character positions
        for point in injection_points:
            idx = final_text.find(point.needle_text)
            if idx >= 0:
                point.char_position = idx
                point.token_position = count_tokens(final_text[:idx], self.tokenizer)

        # Final token count
        token_count = count_tokens(final_text, self.tokenizer)

        return InjectedDocument(
            text=final_text,
            token_count=token_count,
            injection_points=injection_points,
            haystack_source=haystack.source,
            context_length=target_tokens,
        )

    def inject_relational(
        self,
        needles: list["RelationalNeedle"],
        shuffle: bool = True,
    ) -> InjectedDocument:
        """Create an ATC document from purely relational needles (no filler).

        For ATC tasks, there is no haystack — the entire document is the
        set of relational assertions, optionally shuffled.

        Args:
            needles: List of relational needle assertions.
            shuffle: If True, shuffle the needles to prevent trivial scanning.

        Returns:
            InjectedDocument containing only the relational assertions.
        """
        import random
        needle_list = list(needles)
        if shuffle:
            random.shuffle(needle_list)

        lines = [n.text for n in needle_list]
        text = "\n".join(lines)
        token_count = count_tokens(text, self.tokenizer)

        injection_points = [
            InjectionPoint(
                needle_text=n.text,
                requested_depth=i / max(len(needle_list) - 1, 1),
                actual_depth=i / max(len(needle_list) - 1, 1),
                char_position=text.find(n.text),
                token_position=0,
            )
            for i, n in enumerate(needle_list)
        ]

        return InjectedDocument(
            text=text,
            token_count=token_count,
            injection_points=injection_points,
            haystack_source="relational",
            context_length=token_count,
        )

    def _split_paragraphs(self, text: str) -> list[str]:
        """Split text into non-empty paragraphs."""
        import re
        raw = re.split(r"\n\n+", text)
        return [p.strip() for p in raw if p.strip()]

    def _find_insert_index(self, paragraphs: list[str], depth: float) -> int:
        """Find the paragraph index at which to insert for a given depth.

        Args:
            paragraphs: Current list of paragraphs.
            depth: Target depth (0.0=before first, 1.0=after last).

        Returns:
            Integer index at which to insert the needle paragraph.
        """
        n = len(paragraphs)
        if n == 0:
            return 0
        if depth <= 0.0:
            return 0
        if depth >= 1.0:
            return n

        # Linear interpolation over paragraph positions
        target_idx = round(depth * n)
        return max(0, min(target_idx, n))

    def compute_depths_uniform(self, num_needles: int) -> list[float]:
        """Compute uniformly distributed depths for N needles.

        Args:
            num_needles: Number of needles to distribute.

        Returns:
            List of depths evenly spaced from 0.05 to 0.95.
        """
        if num_needles == 1:
            return [0.5]
        step = 0.9 / (num_needles - 1)
        return [round(0.05 + i * step, 4) for i in range(num_needles)]

    def compute_depths_random(self, num_needles: int, seed: int | None = None) -> list[float]:
        """Compute randomly distributed depths for N needles.

        Args:
            num_needles: Number of needles.
            seed: Random seed for reproducibility.

        Returns:
            List of random depths in (0.0, 1.0).
        """
        import random
        rng = random.Random(seed)
        depths = sorted(rng.uniform(0.05, 0.95) for _ in range(num_needles))
        return [round(d, 4) for d in depths]

    def compute_depths_bookends(self, num_needles: int) -> list[float]:
        """Place first needle near start, last near end, rest uniformly.

        Args:
            num_needles: Number of needles.

        Returns:
            List of depths with bookend placement.
        """
        if num_needles == 1:
            return [0.5]
        if num_needles == 2:
            return [0.05, 0.95]
        middle = self.compute_depths_uniform(num_needles - 2)
        # Scale middle to avoid the bookends
        middle_scaled = [0.15 + d * 0.7 for d in middle]
        return [0.05] + middle_scaled + [0.95]

    def compute_depths_centered(
        self, num_needles: int, base_depth: float, spread: float = 0.6
    ) -> list[float]:
        """Distribute N needles evenly centered around base_depth.

        The needles span a window of width ``spread`` centered on
        ``base_depth``.  The window is automatically shrunk if it would
        otherwise extend outside [0.02, 0.98] (e.g. base_depth=0.1 with
        spread=0.6 → window is [0.02, 0.18] rather than [-0.2, 0.4]).

        Args:
            num_needles: Number of needles to place.
            base_depth: Centre point (0.0–1.0) from the depth sweep.
            spread: Total window width (default 0.6 = 60 % of document).

        Returns:
            Sorted list of depths, all in [0.02, 0.98].
        """
        if num_needles == 1:
            return [round(max(0.02, min(0.98, base_depth)), 4)]

        half = spread / 2
        # Shrink so the window stays inside [0.02, 0.98]
        half = min(half, base_depth - 0.02, 0.98 - base_depth)
        half = max(half, 0.0)

        lo = base_depth - half
        hi = base_depth + half

        step = (hi - lo) / (num_needles - 1)
        return [round(lo + i * step, 4) for i in range(num_needles)]
