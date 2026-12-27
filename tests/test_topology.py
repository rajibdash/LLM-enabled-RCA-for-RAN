# Author: Rajib Dash
"""Tests for finding out which entities are connected."""
from collections import Counter
from random import Random

import pytest

from ran_rca.api.live import LiveMonitor
from ran_rca.api.pipeline import run_incidents
from ran_rca.correlation.topology import Connections, EntityFacts


def _record(entity, **fields):
    """Build one record of an entity."""
    return {"entity_id": entity, "timestamp": 0, "layer": "physical", "ue_speed_kmh": 90, **fields}


def _reasons(*records):
    """Return why the first incident is related to others."""
    return run_incidents(list(records), "x")[0].related_reasons


@pytest.mark.parametrize(
    ("first", "second", "reason"),
    [
        ({"connected_to": "b"}, {}, "connected"),
        ({}, {"connected_to": ["a"]}, "connected"),
        ({"site_id": "S1"}, {"site_id": "S1"}, "same site"),
        ({"serving_gnodeb_id": 277}, {"serving_gnodeb_id": "277"}, "same site"),
        ({"connected_to": ["link-7"]}, {"connected_to": ["link-7", "z"]}, "both connected to link-7"),
        ({"serving_pci": 1, "neighbor_pcis": [2]}, {"serving_pci": 2}, "neighbor cell"),
        ({"serving_pci": 1}, {"serving_pci": 2, "neighbor_pcis": ["1"]}, "neighbor cell"),
    ],
)
def test_connections_are_found(first, second, reason):
    """Stated and worked-out connections both count, in either direction."""
    assert _reasons(_record("a", **first), _record("b", **second)) == {"x/b": reason}


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ({}, {}),
        ({"site_id": "S1"}, {"site_id": "S2"}),
        ({"site_id": ""}, {"site_id": ""}),
        ({"site_id": 277}, {"serving_gnodeb_id": 277}),  # Different kinds of numbers
        ({"neighbor_pcis": [2]}, {"neighbor_pcis": [2]}),  # A common neighbor is not enough
        ({"neighbor_pcis": [True, "x", 5000]}, {"serving_pci": 1}),
    ],
)
def test_unrelated_entities_stay_apart(first, second):
    """Faults at the same moment are not enough."""
    assert _reasons(_record("a", **first), _record("b", **second)) == {}


def test_a_pci_used_twice_identifies_no_cell():
    """PCIs repeat across a network, so a guess would often be wrong."""
    a = _record("a", serving_pci=1, neighbor_pcis=[2])
    assert _reasons(a, _record("b", serving_pci=2), _record("c", serving_pci=2)) == {}


def test_a_drive_test_through_many_cells_is_not_a_cell():
    """Several serving PCIs mean that the entity moved."""
    a = _record("a", serving_pci=1, neighbor_pcis=[2, 3])
    assert _reasons(a, _record("b", serving_pci=2), _record("b", serving_pci=3)) == {}


def test_report_and_live_feed_give_the_reason():
    """Both ways of running the pipeline find the same connection."""
    records = [_record("a", site_id="S1"), _record("b", site_id="S1")]
    assert "Related incidents: x/b (same site)" in run_incidents(records, "x")[0].explain()
    monitor = LiveMonitor("x")
    for record in records:
        monitor.add(record)
    assert [r.related_reasons for r in monitor.update()] == [{"x/b": "same site"}, {"x/a": "same site"}]


def test_index_gives_the_same_result_as_comparing_every_pair():
    """The faster lookup must not change which entities are connected."""
    random = Random(1)
    facts = {
        f"e{i}": EntityFacts(
            named={f"e{random.randrange(40)}" for _ in range(random.randrange(3))},
            sites={("site_id", str(random.randrange(12)))} if random.random() < 0.5 else set(),
            pcis={random.randrange(30) for _ in range(random.randrange(3))},
            neighbor_pcis={random.randrange(30) for _ in range(random.randrange(4))},
        )
        for i in range(30)
    }
    owners = Counter(pci for item in facts.values() if len(item.pcis) == 1 for pci in item.pcis)

    def sees(first, second):
        """True if the first lists the second, whose PCI is unique."""
        return len(second.pcis) == 1 and any(owners[p] == 1 and p in first.neighbor_pcis for p in second.pcis)

    index, reasons = Connections(facts), set()
    for name, own in facts.items():
        expected = {}
        for other, item in facts.items():
            if other == name:
                continue
            if other in own.named or name in item.named:
                expected[other] = "connected"
            elif own.sites & item.sites:
                expected[other] = "same site"
            elif shared := own.named & item.named:
                expected[other] = f"both connected to {min(shared)}"
            elif sees(own, item) or sees(item, own):
                expected[other] = "neighbor cell"
        assert list(index.of(name).items()) == list(expected.items())
        reasons |= {reason.split(" to ")[0] for reason in expected.values()}
    assert reasons == {"connected", "same site", "both connected", "neighbor cell"}
