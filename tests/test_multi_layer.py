# Author: Rajib Dash
"""Tests for records that cover more than one network layer."""
import logging

import pytest

from ran_rca.api.pipeline import run_pipeline
from ran_rca.common.models import EvidenceGroup, EvidenceLayer
from ran_rca.correlation.correlator import find_cross_layer_groups
from ran_rca.ingestion.normalizer import normalize_record
from ran_rca.prompts.templates import format_evidence_block


def _record(layer, **fields):
    """Build one record with the given ``layer`` field."""
    return {"entity_id": "cell-1", "timestamp": 0, "layer": layer, **fields}


def _group(layer):
    """Build a group holding a single normalized record."""
    group = EvidenceGroup(entity_id="cell-1")
    group.add(normalize_record(_record(layer)))
    return group


@pytest.mark.parametrize(
    ("layer", "verified"),
    [("physical", False), ("mac_rlc", True), (["physical", "mac_rlc"], True)],
)
def test_cause_is_verified_when_its_layer_is_listed(layer, verified):
    """M1 belongs to MAC/RLC, so it is verified only if that layer is listed."""
    top = run_pipeline([_record(layer, scheduled_rbs=100)]).ranked_hypotheses[0]
    assert (top.code, top.verified) == ("M1", verified)


def test_layer_list_accepts_aliases_and_merges_repeats():
    """Order is kept, and names for the same layer count once."""
    evidence = normalize_record(_record(["L1", "mac", "rlc", "rrc"]))
    assert evidence.layer == EvidenceLayer.PHYSICAL
    assert evidence.layers == (EvidenceLayer.PHYSICAL, EvidenceLayer.MAC_RLC, EvidenceLayer.RRC)


def test_unrecognized_names_are_logged_and_left_out(caplog):
    """A misspelled name does not affect the valid ones."""
    with caplog.at_level(logging.WARNING):
        evidence = normalize_record(_record(["fizzical", "rrc"]))
    assert evidence.layers == (EvidenceLayer.RRC,)
    assert "fizzical" in caplog.text


@pytest.mark.parametrize("layer", [None, "", [], ["unknown"], ["fizzical"]])
def test_no_usable_layer_means_unknown(layer):
    """Without a usable name, the layer is unknown."""
    assert normalize_record(_record(layer)).layers == (EvidenceLayer.UNKNOWN,)


def test_one_multi_layer_record_counts_as_cross_layer():
    """Correlation and the M8 check both see all listed layers."""
    group = _group(["physical", "transport"])
    assert find_cross_layer_groups({"cell-1": [group]}) == {"cell-1": [group]}
    codes = [h.code for h in run_pipeline([_record(["physical", "transport"])]).ranked_hypotheses]
    assert codes == ["M8"]


def test_prompt_shows_every_layer():
    """The prompt text names all layers of a record."""
    assert "layer=physical+rrc" in format_evidence_block(normalize_record(_record(["physical", "rrc"])))
