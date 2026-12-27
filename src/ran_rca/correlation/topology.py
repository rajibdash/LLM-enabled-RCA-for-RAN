# Author: Rajib Dash
"""Find out which network entities are connected.

Connections are either stated by the user or worked out from ordinary
records: cells of the same site, cells behind the same link, and cells that
see each other as neighbors.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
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


class Connections:
    """Looks up connected entities without comparing every pair."""

    def __init__(self, facts: Mapping[str, EntityFacts]) -> None:
        """Index the facts of all entities."""
        self._facts = facts
        self._position = {name: number for number, name in enumerate(facts)}
        self._at_site: dict[tuple[str, str], list[str]] = {}
        self._naming: dict[str, list[str]] = {}
        self._listing_pci: dict[int, list[str]] = {}
        # A PCI is reused across a network, so it identifies a cell only if just
        # one entity has it. An entity with several serving PCIs, such as a drive
        # test through many cells, is not a cell.
        self._with_pci: dict[int, list[str]] = {}
        for name, item in facts.items():
            for site in item.sites:
                self._at_site.setdefault(site, []).append(name)
            for other in item.named:
                self._naming.setdefault(other, []).append(name)
            for pci in item.neighbor_pcis:
                self._listing_pci.setdefault(pci, []).append(name)
            if len(item.pcis) == 1:
                self._with_pci.setdefault(next(iter(item.pcis)), []).append(name)

    def of(self, entity: str) -> dict[str, str]:
        """Return the entities connected to ``entity``, each with the reason."""
        own = self._facts[entity]
        found: dict[str, str] = {}

        def note(names: Iterable[str], reason: str) -> None:
            """Remember the first reason found for each entity."""
            for name in names:
                if name != entity and name in self._facts:
                    found.setdefault(name, reason)

        note(own.named, "connected")
        note(self._naming.get(entity, ()), "connected")
        for site in own.sites:
            note(self._at_site.get(site, ()), "same site")
        for shared in sorted(own.named):
            note(self._naming[shared], f"both connected to {shared}")
        for pci in own.neighbor_pcis:
            if len(owners := self._with_pci.get(pci, [])) == 1:
                note(owners, "neighbor cell")
        for pci in own.pcis:
            if self._with_pci.get(pci) == [entity]:
                note(self._listing_pci.get(pci, ()), "neighbor cell")
        return dict(sorted(found.items(), key=lambda item: self._position[item[0]]))


def find_connections(entity: str, facts: Mapping[str, EntityFacts]) -> dict[str, str]:
    """Return the entities connected to ``entity``, each with the reason.
    To ask for many entities, create ``Connections`` once instead."""
    return Connections(facts).of(entity)
