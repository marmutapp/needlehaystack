"""Needle generation system for HaystackBench.

Needles are the synthetic facts inserted into haystacks during NIAH evaluation.
This module provides factory classes for generating various types of needles.
"""

from __future__ import annotations

import hashlib
import random
import string
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# ──────────────────────────────────────────────────────────────
# Vocabulary for synthetic needle generation
# Chosen to sound fictional / science-fiction-ish to avoid
# contamination with real-world LLM training data.
# ──────────────────────────────────────────────────────────────

_ENTITY_PREFIXES = [
    "Zyr", "Vel", "Kor", "Thal", "Nex", "Pyr", "Ixo", "Drav",
    "Quil", "Fren", "Xand", "Yorn", "Brix", "Cael", "Dort", "Elv",
    "Feth", "Gral", "Hurn", "Iph", "Jorn", "Keth", "Lyv", "Morn",
    "Naph", "Orv", "Peth", "Ralv", "Sorn", "Teph", "Urk", "Volv",
    "Walp", "Xerp", "Ylph", "Zolp",
]

_ENTITY_SUFFIXES = [
    "anthex", "alorn", "onix", "ethra", "ydrome", "elion", "arax",
    "imath", "ophex", "udrak", "erthan", "umeth", "alath", "orvex",
    "ixal", "erond", "yphos", "alom", "ethix", "orvan",
]

_ENTITY_DISAMBIGUATORS = [
    "-1", "-2", "-3", "-4", "-5", "-6", "-7", "-8", "-9",
    " Alpha", " Beta", " Gamma", " Delta", " Prime", " II", " III", " IV",
]

_ATTRIBUTES = [
    "orbital period", "resonance frequency", "thermal coefficient",
    "migration index", "absorption rate", "crystalline density",
    "phase velocity", "quantum yield", "entropy factor", "binding constant",
    "refractive index", "luminous flux", "magnetic moment", "decay constant",
    "activation energy", "diffusion coefficient", "polarization angle",
    "latent heat", "molar mass", "vapour pressure",
]

_ATTRIBUTE_UNITS = {
    "orbital period": "standard cycles",
    "resonance frequency": "Hz",
    "thermal coefficient": "K⁻¹",
    "migration index": "",
    "absorption rate": "mol/s",
    "crystalline density": "g/cm³",
    "phase velocity": "m/s",
    "quantum yield": "",
    "entropy factor": "J/K",
    "binding constant": "M⁻¹",
    "refractive index": "",
    "luminous flux": "lm",
    "magnetic moment": "μB",
    "decay constant": "s⁻¹",
    "activation energy": "kJ/mol",
    "diffusion coefficient": "m²/s",
    "polarization angle": "°",
    "latent heat": "kJ/kg",
    "molar mass": "g/mol",
    "vapour pressure": "kPa",
}

_PERSON_FIRST_NAMES = [
    "Aldric", "Brenna", "Caelan", "Dorith", "Elowyn", "Farek",
    "Gisara", "Haldor", "Imara", "Jorath", "Kessa", "Lorvin",
    "Myren", "Nalara", "Orveth", "Pelara", "Quinal", "Resov",
    "Selura", "Taveth", "Uvara", "Velind", "Wexar", "Xelora",
    "Yvorn", "Zarith", "Aethan", "Brisov", "Cyrath", "Doreth",
    "Eldrin", "Fyrath", "Gervin", "Holara", "Isoval", "Jethran",
]

_PERSON_LAST_NAMES = [
    "Vorthane", "Kelindra", "Selphar", "Morvath", "Dranix", "Helovar",
    "Quilmeth", "Yornath", "Brixoph", "Caelveth", "Dorpeth", "Elpharan",
    "Forthane", "Graldix", "Hurmath", "Iphoran", "Jornath", "Kethelv",
    "Lyvoran", "Morneith", "Naphoth", "Orvelath", "Pethoran", "Ralveth",
]

_RELATIONSHIP_TYPES = {
    "parent": ("is the parent of", "child", "parent"),
    "manager": ("is the manager of", "reports to", "manager"),
    "precedes": ("directly precedes", "follows", "predecessor"),
    "mentors": ("mentors", "is mentored by", "mentor"),
    "owns": ("owns", "is owned by", "owner"),
}


# ──────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────

@dataclass
class Needle:
    """A single needle to be inserted into a haystack.

    Attributes:
        text: The full sentence to insert.
        entity: The fictional entity name. Empty string for custom needles.
        attribute: The property/attribute being stated. Empty string for custom needles.
        value: The ground-truth value (as string).
        question: Optional question to ask the model. If set, overrides the
            default entity/attribute prompt. Useful for custom needles.
        needle_id: Unique identifier for this needle.
    """

    text: str
    entity: str
    attribute: str
    value: str
    question: str = field(default="")
    needle_id: str = field(default_factory=lambda: _make_id())

    def __str__(self) -> str:
        return self.text

    @property
    def expected_answer(self) -> str:
        """The answer the model should return."""
        return self.value


@dataclass
class KVNeedle(Needle):
    """A key-value pair needle."""

    key: str = ""

    @classmethod
    def from_kv(cls, key: str, value: str) -> "KVNeedle":
        text = f"{key}: {value}"
        return cls(text=text, entity=key, attribute="value", value=value, key=key)


@dataclass
class RelationalNeedle:
    """A single relationship assertion (for ATC tasks).

    Attributes:
        subject: The subject entity.
        predicate: The relationship verb phrase.
        obj: The object entity.
        text: The full sentence.
    """

    subject: str
    predicate: str
    obj: str
    text: str
    needle_id: str = field(default_factory=lambda: _make_id())

    def __str__(self) -> str:
        return self.text


@dataclass
class RelationalNeedleSet:
    """A collection of related relational needles for ATC tasks.

    Attributes:
        needles: All relationship assertions.
        query_entity: The entity the model is asked about.
        answer_entity: The correct answer entity.
        hop_depth: Number of hops required to answer.
        structure: Graph structure type.
    """

    needles: list[RelationalNeedle]
    query_entity: str
    answer_entity: str
    hop_depth: int
    structure: str  # "chain", "tree", "dag"
    query_relationship: str = "grandparent"


def _make_id() -> str:
    """Generate a short unique ID."""
    return hashlib.md5(
        "".join(random.choices(string.ascii_letters + string.digits, k=16)).encode()
    ).hexdigest()[:12]


def _generate_entity_name(rng: random.Random) -> str:
    """Generate a synthetic fictional entity name."""
    prefix = rng.choice(_ENTITY_PREFIXES)
    suffix = rng.choice(_ENTITY_SUFFIXES)
    disambig = rng.choice(_ENTITY_DISAMBIGUATORS)
    return f"{prefix}{suffix}{disambig}"


def _generate_person_name(rng: random.Random) -> str:
    """Generate a synthetic fictional person name."""
    first = rng.choice(_PERSON_FIRST_NAMES)
    last = rng.choice(_PERSON_LAST_NAMES)
    return f"{first} {last}"


def _generate_value(rng: random.Random, value_range: tuple[int, int]) -> str:
    """Generate a synthetic numeric value."""
    low, high = value_range
    # Mix integer and float values
    if rng.random() < 0.6:
        return str(rng.randint(low, high))
    else:
        return f"{rng.uniform(low, high):.2f}"


def _format_needle_text(entity: str, attribute: str, value: str) -> str:
    """Format a needle sentence."""
    unit = _ATTRIBUTE_UNITS.get(attribute, "")
    if unit:
        return f"The {attribute} of {entity} is {value} {unit}."
    return f"The {attribute} of {entity} is {value}."


# ──────────────────────────────────────────────────────────────
# NeedleFactory
# ──────────────────────────────────────────────────────────────

class NeedleFactory:
    """Factory for generating needles of all types.

    Args:
        seed: Random seed for reproducibility. If None, uses system entropy.
        value_range: Tuple of (min, max) for numeric value generation.
        domain: Domain hint for needle vocabulary selection.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        value_range: tuple[int, int] = (1, 999),
        domain: str = "general",
    ) -> None:
        self._rng = random.Random(seed)
        self.value_range = value_range
        self.domain = domain

    def generate_single(
        self,
        template: Optional[str] = None,
        entity: Optional[str] = None,
        attribute: Optional[str] = None,
        value: Optional[str] = None,
    ) -> Needle:
        """Generate a single synthetic needle.

        Args:
            template: Optional Jinja2-style template string. If provided, overrides
                automatic generation. Use {entity}, {attribute}, {value} placeholders.
            entity: Optional fixed entity name.
            attribute: Optional fixed attribute name.
            value: Optional fixed value.

        Returns:
            A Needle instance ready for injection.
        """
        ent = entity or _generate_entity_name(self._rng)
        attr = attribute or self._rng.choice(_ATTRIBUTES)
        val = value or _generate_value(self._rng, self.value_range)

        if template:
            text = template.format(entity=ent, attribute=attr, value=val)
        else:
            text = _format_needle_text(ent, attr, val)

        return Needle(text=text, entity=ent, attribute=attr, value=val)

    def generate_batch(
        self,
        count: int,
        ensure_unique: bool = True,
    ) -> list[Needle]:
        """Generate a batch of needles with guaranteed unique entity-attribute pairs.

        Args:
            count: Number of needles to generate.
            ensure_unique: If True, all entity-attribute pairs will be unique.

        Returns:
            List of Needle instances.
        """
        needles: list[Needle] = []
        seen_pairs: set[tuple[str, str]] = set()

        attempts = 0
        max_attempts = count * 20

        while len(needles) < count and attempts < max_attempts:
            attempts += 1
            needle = self.generate_single()
            pair = (needle.entity, needle.attribute)

            if ensure_unique and pair in seen_pairs:
                continue

            seen_pairs.add(pair)
            needles.append(needle)

        if len(needles) < count:
            raise RuntimeError(
                f"Could not generate {count} unique needles after {max_attempts} attempts. "
                "Try reducing ensure_unique=True or increasing the vocabulary."
            )

        return needles

    def generate_numeric_batch(
        self,
        count: int,
        attribute: Optional[str] = None,
    ) -> list[Needle]:
        """Generate needles with numeric values for M-RS reasoning tasks.

        All needles share the same attribute but have different entities and values.
        The values are guaranteed to be integers for reliable arithmetic.

        Args:
            count: Number of needles to generate.
            attribute: Shared attribute name. If None, randomly selected.

        Returns:
            List of Needle instances all sharing the same attribute.
        """
        attr = attribute or self._rng.choice(_ATTRIBUTES)
        entities: set[str] = set()
        needles: list[Needle] = []

        while len(needles) < count:
            ent = _generate_entity_name(self._rng)
            if ent in entities:
                continue
            entities.add(ent)

            val = str(self._rng.randint(*self.value_range))
            text = _format_needle_text(ent, attr, val)
            needles.append(Needle(text=text, entity=ent, attribute=attr, value=val))

        return needles

    def generate_kv_pairs(
        self,
        count: int,
        key_length: int = 8,
    ) -> list[KVNeedle]:
        """Generate key-value pair needles for KV retrieval tasks.

        Keys are UUID-like identifiers to prevent semantic shortcuts.

        Args:
            count: Number of KV pairs to generate.
            key_length: Length of the generated key identifier.

        Returns:
            List of KVNeedle instances.
        """
        needles: list[KVNeedle] = []
        used_keys: set[str] = set()

        while len(needles) < count:
            key = "kv_" + "".join(
                self._rng.choices(string.ascii_lowercase + string.digits, k=key_length)
            )
            if key in used_keys:
                continue
            used_keys.add(key)

            value = "".join(
                self._rng.choices(string.ascii_uppercase + string.digits, k=6)
            )
            needles.append(KVNeedle.from_kv(key, value))

        return needles

    def generate_relational_chain(
        self,
        hop_depth: int = 3,
        structure: str = "chain",
        relationship_type: str = "parent",
    ) -> RelationalNeedleSet:
        """Generate a set of relational needles for ATC tasks.

        Args:
            hop_depth: Number of hops the model must traverse to answer.
            structure: Graph structure — "chain", "tree", or "dag".
            relationship_type: Type of relationship (key from _RELATIONSHIP_TYPES).

        Returns:
            RelationalNeedleSet with all assertions and query/answer metadata.
        """
        if structure == "chain":
            return self._generate_chain(hop_depth, relationship_type)
        elif structure == "tree":
            return self._generate_tree(hop_depth, relationship_type)
        elif structure == "dag":
            return self._generate_dag(hop_depth, relationship_type)
        else:
            raise ValueError(f"Unknown structure '{structure}'. Choose: chain, tree, dag")

    def _generate_chain(
        self,
        hop_depth: int,
        relationship_type: str,
    ) -> RelationalNeedleSet:
        """Generate a linear chain of relationships."""
        rel_info = _RELATIONSHIP_TYPES.get(relationship_type, _RELATIONSHIP_TYPES["parent"])
        predicate, _, _ = rel_info

        # Generate a chain of unique people
        total_people = hop_depth + 1
        people: list[str] = []
        seen: set[str] = set()
        while len(people) < total_people:
            name = _generate_person_name(self._rng)
            if name not in seen:
                seen.add(name)
                people.append(name)

        # Shuffle so they're not in order in the document
        people_shuffled = people[:]
        self._rng.shuffle(people_shuffled)

        needles: list[RelationalNeedle] = []
        for i in range(hop_depth):
            parent = people[i]
            child = people[i + 1]
            text = f"{parent} {predicate} {child}."
            needles.append(RelationalNeedle(
                subject=parent,
                predicate=predicate,
                obj=child,
                text=text,
            ))

        # Shuffle the needles within the document
        self._rng.shuffle(needles)

        # Query: find the ancestor at hop_depth hops from the last person
        query_entity = people[-1]  # The leaf
        answer_entity = people[0]  # The root

        # Determine the relationship name for the query
        if hop_depth == 1:
            query_relationship = relationship_type
        elif hop_depth == 2:
            query_relationship = f"grand{relationship_type}"
        else:
            query_relationship = f"great-{'great-' * (hop_depth - 3)}grand{relationship_type}" if hop_depth >= 3 else relationship_type

        return RelationalNeedleSet(
            needles=needles,
            query_entity=query_entity,
            answer_entity=answer_entity,
            hop_depth=hop_depth,
            structure="chain",
            query_relationship=query_relationship,
        )

    def _generate_tree(
        self,
        depth: int,
        relationship_type: str,
    ) -> RelationalNeedleSet:
        """Generate a binary tree of relationships.

        For trees, the query asks for a specific ancestor of a leaf node.
        """
        rel_info = _RELATIONSHIP_TYPES.get(relationship_type, _RELATIONSHIP_TYPES["parent"])
        predicate, _, _ = rel_info

        # Generate enough unique names for a complete binary tree of given depth
        total_nodes = (2 ** (depth + 1)) - 1
        people: list[str] = []
        seen: set[str] = set()
        while len(people) < total_nodes:
            name = _generate_person_name(self._rng)
            if name not in seen:
                seen.add(name)
                people.append(name)

        # Build relationships (parent = people[i], children = people[2i+1], people[2i+2])
        needles: list[RelationalNeedle] = []
        for i in range((total_nodes - 1) // 2):
            parent = people[i]
            left_child = people[2 * i + 1]
            right_child = people[2 * i + 2] if (2 * i + 2) < total_nodes else None

            text = f"{parent} {predicate} {left_child}."
            needles.append(RelationalNeedle(subject=parent, predicate=predicate, obj=left_child, text=text))

            if right_child:
                text2 = f"{parent} {predicate} {right_child}."
                needles.append(RelationalNeedle(subject=parent, predicate=predicate, obj=right_child, text=text2))

        self._rng.shuffle(needles)

        # Query a random leaf node
        leaf_start = (total_nodes - 1) // 2
        leaf = people[self._rng.randint(leaf_start, total_nodes - 1)]
        root = people[0]

        return RelationalNeedleSet(
            needles=needles,
            query_entity=leaf,
            answer_entity=root,
            hop_depth=depth,
            structure="tree",
            query_relationship=f"root ancestor",
        )

    def _generate_dag(
        self,
        depth: int,
        relationship_type: str,
    ) -> RelationalNeedleSet:
        """Generate a DAG (directed acyclic graph) of relationships.

        The DAG has multiple paths from root to leaves, testing whether the
        model can find the common ancestor.
        """
        rel_info = _RELATIONSHIP_TYPES.get(relationship_type, _RELATIONSHIP_TYPES["parent"])
        predicate, _, _ = rel_info

        # Simple diamond DAG: A → B, A → C, B → D, C → D
        # Scaled by depth
        total_nodes = depth * 2 + 2
        people: list[str] = []
        seen: set[str] = set()
        while len(people) < total_nodes:
            name = _generate_person_name(self._rng)
            if name not in seen:
                seen.add(name)
                people.append(name)

        root = people[0]
        leaf = people[-1]

        needles: list[RelationalNeedle] = []
        # Build two parallel paths from root to leaf
        mid_count = total_nodes - 2
        path1 = [root] + people[1 : mid_count // 2 + 1] + [leaf]
        path2 = [root] + people[mid_count // 2 + 1 : -1] + [leaf]

        for path in (path1, path2):
            for i in range(len(path) - 1):
                parent, child = path[i], path[i + 1]
                # Avoid duplicate edges
                text = f"{parent} {predicate} {child}."
                rel = RelationalNeedle(subject=parent, predicate=predicate, obj=child, text=text)
                if not any(n.subject == parent and n.obj == child for n in needles):
                    needles.append(rel)

        self._rng.shuffle(needles)

        return RelationalNeedleSet(
            needles=needles,
            query_entity=leaf,
            answer_entity=root,
            hop_depth=depth,
            structure="dag",
            query_relationship="common ancestor",
        )

    def generate_conflicting_pair(
        self,
        entity: Optional[str] = None,
        attribute: Optional[str] = None,
    ) -> tuple[Needle, Needle]:
        """Generate two contradictory needles about the same entity-attribute pair.

        Returns:
            Tuple of (needle_a, needle_b) with different values for the same entity/attribute.
        """
        ent = entity or _generate_entity_name(self._rng)
        attr = attribute or self._rng.choice(_ATTRIBUTES)

        val_a = _generate_value(self._rng, self.value_range)
        # Ensure val_b is clearly different from val_a
        val_b = val_a
        while val_b == val_a:
            val_b = _generate_value(self._rng, self.value_range)

        needle_a = Needle(
            text=_format_needle_text(ent, attr, val_a),
            entity=ent,
            attribute=attr,
            value=val_a,
        )
        needle_b = Needle(
            text=_format_needle_text(ent, attr, val_b),
            entity=ent,
            attribute=attr,
            value=val_b,
        )
        return needle_a, needle_b
