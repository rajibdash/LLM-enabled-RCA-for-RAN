# Author: Rajib Dash
"""Find out which network entities are connected.

Connections are either stated by the user or worked out from ordinary
records: cells of the same site, cells behind the same link, and cells that
see each other as neighbors.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ran_rca.common.models import EvidenceGroup

#: Attributes that name the place an entity belongs to.
_SITE_KEYS = ("site_id", "serving_gnodeb_id")


@dataclass
class EntityFacts:
    """What the records of one entity say about its place in the network."""

    named: set[str] = field(default_factory=set)
    sites: set[tuple[str, str]] = field(default_factory=set)
    pcis: set[int] = field(default_factory=set)
    neighbor_pcis: set[int] = field(default_factory=set)


def _items(value: Any) -> list[Any]:
    """Return a value as a list; ``None`` and empty text become an empty one."""
    if value is None or value == "":
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _pcis(value: Any) -> set[int]:
    """Read physical cell identities (0 to 1007), also when stored as text."""
    found = set()
    for item in _items(value):
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if not isinstance(item, bool) and number.is_integer() and 0 <= number <= 1007:
            found.add(int(number))
    return found


def collect_facts(group: EvidenceGroup) -> EntityFacts:
    """Gather the facts about one entity from its evidence."""
    facts = EntityFacts()
    for evidence in group.evidences:
        facts.named.update(map(str, _items(evidence.get("connected_to"))))
        for key in _SITE_KEYS:
            facts.sites.update((key, str(item)) for item in _items(evidence.get(key)))
        facts.pcis |= _pcis(evidence.get("serving_pci"))
        facts.neighbor_pcis |= _pcis(evidence.get("neighbor_pcis"))
    return facts


def find_connections(entity: str, facts: Mapping[str, EntityFacts]) -> dict[str, str]:
    """Return the entities connected to ``entity``, each with the reason."""
    # A PCI is reused across a network, so it identifies a cell only if just
    # one entity has it. An entity with several serving PCIs, such as a drive
    # test through many cells, is not a cell.
    owners = Counter(pci for item in facts.values() if len(item.pcis) == 1 for pci in item.pcis)

    def sees(first: EntityFacts, second: EntityFacts) -> bool:
        """True if the first lists the second as a neighbor cell."""
        return len(second.pcis) == 1 and any(
            owners[pci] == 1 and pci in first.neighbor_pcis for pci in second.pcis
        )

    own, found = facts[entity], {}
    for name, other in facts.items():
        if name == entity:
            continue
        if name in own.named or entity in other.named:
            found[name] = "connected"
        elif own.sites & other.sites:
            found[name] = "same site"
        elif shared := own.named & other.named:
            found[name] = f"both connected to {min(shared)}"
        elif sees(own, other) or sees(other, own):
            found[name] = "neighbor cell"
    return found
