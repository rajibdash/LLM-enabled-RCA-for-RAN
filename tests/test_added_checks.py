# Author: Rajib Dash
"""Tests for the checks this project adds to the paper's causes."""
import pytest

from ran_rca.api.config import load_config
from ran_rca.api.pipeline import run_pipeline
from ran_rca.reasoning.causes import ADDED_CHECKS, CHECK_TO_CAUSE, SAME_FAULT, count_faults
from ran_rca.reasoning.checks import DiagnosticThresholds
from ran_rca.reasoning.decision_path import remaining_causes
from ran_rca.reasoning.engine import ReasoningEngine
from ran_rca.retrieval.retriever import KnowledgeBase


def _diagnose(*rows, **options):
    """Diagnose rows of attributes that cover all radio layers."""
    records = [
        {"entity_id": "c", "timestamp": i, "layer": ["physical", "mac", "rrc"], **row}
        for i, row in enumerate(rows)
    ]
    return run_pipeline(records, **options).ranked_hypotheses


@pytest.mark.parametrize(
    ("name", "bad", "limit", "code"),
    [
        ("serving_ss_sinr_db", -0.1, 0, "R1"),
        ("dl_bler_pct", 20.1, 20, "R2"),
        ("mimo_rank", 1.4, 1.5, "R3"),
        ("vswr", 1.6, 1.5, "R4"),
        ("rlf_count", 3, 2, "R5"),
        ("serving_ss_rsrp_dbm", -111, -110, "R6"),
        ("prb_utilization_pct", 91, 90, "R7"),
        ("pdcch_utilization_pct", 91, 90, "R8"),
        ("ul_interference_dbm", -104, -105, "R9"),
        ("sync_lost", True, False, "R10"),
        ("sync_lost", "TRUE", "false", "R10"),
        ("handover_failure_pct", 5.1, 5, "R11"),
        ("missing_neighbor_count", 1, 0, "R12"),
        ("branch_rssi_dbm", [-80, -87], [-80, -86], "R15"),
        ("energy_saving_active", True, False, "R17"),
    ],
)
def test_each_check_fires_only_beyond_its_limit(name, bad, limit, code):
    """The cause is verified beyond the limit and absent at it."""
    top = _diagnose({name: bad})[0]
    assert (top.code, top.score, top.verified) == (code, 1.0, True)
    assert top.supporting_evidence
    assert _diagnose({name: limit})[0].code == "M0"


def test_checks_without_data_are_not_shown():
    """False must mean "measured and fine", not "unknown"."""
    assert not ADDED_CHECKS & set(_diagnose({"ue_speed_kmh": 90})[0].checks)
    assert _diagnose({"vswr": 1.1})[0].checks["vswr_check"] is False


@pytest.mark.parametrize(
    "row", [{"vswr": 0}, {"dl_bler_pct": 150}, {"mimo_rank": 0}, {"serving_ss_sinr_db": "n/a"}]
)
def test_impossible_values_are_ignored(row):
    """Placeholders in exports must not look like faults."""
    assert _diagnose(row)[0].code == "M0"


def test_varying_values_are_averaged():
    """One short dip is not a fault, but one high VSWR reading is."""
    assert _diagnose({"serving_ss_sinr_db": -5}, {"serving_ss_sinr_db": 15})[0].code == "M0"
    assert _diagnose({"vswr": 1.1}, {"vswr": 2.0})[0].code == "R4"


def test_effect_ranks_below_its_root_cause():
    """Too much tilt lowers the SINR. Low SINR confirms rather than weakens it."""
    found = _diagnose({"mechanical_downtilt_deg": 30, "serving_ss_sinr_db": -6, "dl_bler_pct": 40})
    assert [(h.code, round(h.score, 2)) for h in found] == [("M3", 1.0), ("R1", 0.7), ("R2", 0.7)]


def test_hardware_fault_competes_with_other_causes():
    """High VSWR is a cause of its own, so it adds ambiguity."""
    found = _diagnose({"mechanical_downtilt_deg": 30, "vswr": 2.4})
    assert {h.code: h.score for h in found} == {"M3": 0.85, "R4": 0.85}


def test_paper_path_is_unchanged():
    """The ordered mode has only the paper's causes."""
    assert remaining_causes({}) == ["M3", "M5", "M7", "M8"]
    top = _diagnose({"vswr": 3, "serving_ss_sinr_db": -9}, engine=ReasoningEngine(ordered=True))[0]
    assert top.code == "M0" and not ADDED_CHECKS & set(top.checks)


def test_only_db_limits_may_be_negative(tmp_path):
    """A SINR limit below zero is normal; other negative limits are mistakes."""
    path = tmp_path / "s.yaml"
    path.write_text("thresholds: {low_sinr_db: -3}")
    engine = load_config(str(path)).build_engine()
    assert _diagnose({"serving_ss_sinr_db": -2}, engine=engine)[0].code == "M0"
    path.write_text("thresholds: {high_vswr: -1}")
    with pytest.raises(ValueError, match="high_vswr"):
        load_config(str(path))


@pytest.mark.parametrize(
    ("text", "code"),
    [("VSWR alarm on sector 2", "R4"), ("Repeated radio link failures", "R5"), ("Poor SINR reported", "R1"),
     ("GPS signal lost", "R10"), ("Sleeping cell suspected", "R16"), ("Coverage hole near mall", "R6")],
)
def test_text_can_suggest_them(text, code):
    """Alarm text names the cause without verifying it."""
    top = _diagnose({"description": text})[0]
    assert (top.code, top.verified) == (code, False)


@pytest.mark.parametrize(
    ("row", "code"),
    [
        ({"serving_ss_sinr_db": 20, "dl_mcs": 5}, "R13"),
        ({"serving_ss_sinr_db": 5, "dl_mcs": 5}, "M0"),  # Low modulation fits a modest signal.
        ({"dl_mcs": 5}, "M0"),
        ({"active_carriers": 1, "expected_carriers": 2}, "R14"),
        ({"active_carriers": 2, "expected_carriers": 2}, "M0"),
        ({"active_carriers": 1}, "M0"),
        ({"cell_traffic_gb": 0, "usual_cell_traffic_gb": 50}, "R16"),
        ({"cell_traffic_gb": 20, "usual_cell_traffic_gb": 50}, "M0"),
        ({"cell_traffic_gb": 0, "usual_cell_traffic_gb": 0}, "M0"),
        ({"branch_rssi_dbm": [-80]}, "M0"),
        ({"branch_rssi_dbm": [-80, "n/a", -81]}, "M0"),
        ({"serving_ss_rsrp_dbm": -999}, "M0"),
        ({"energy_saving_active": "maybe"}, "M0"),
    ],
)
def test_checks_that_need_context(row, code):
    """These compare two values, so one alone proves nothing."""
    assert _diagnose(row)[0].code == code


def test_plan_differences_are_named():
    """The report says which setting differs, and ignores formatting."""
    top = _diagnose(
        {"planned_channel_bandwidth_mhz": 100, "planned_beam_scenario": "Default", "planned_x": 1},
        {"channel_bandwidth_mhz": "20", "beam_scenario": "DEFAULT"},
    )[0]
    assert top.code == "R18"
    assert "channel_bandwidth_mhz is 20, planned 100" in top.supporting_evidence
    assert not any("beam_scenario" in item for item in top.supporting_evidence)


def test_only_the_latest_setting_is_compared_with_the_plan():
    """A setting that has been corrected is no longer a difference."""
    rows = [{"planned_height": 30, "height": 20}, {"height": 30.0}]
    assert _diagnose(*rows)[0].code == "M0"


def test_measured_backhaul_fault_replaces_the_transport_hint():
    """M8 says less than R19, so the two do not compete."""
    records = [
        {"entity_id": "c", "timestamp": 0, "layer": ["physical", "transport"], "backhaul_utilization_pct": 98}
    ]
    found = run_pipeline(records).ranked_hypotheses
    assert [(h.code, h.score) for h in found] == [("R19", 1.0)]
    assert run_pipeline(records, engine=ReasoningEngine(ordered=True)).top_hypothesis.code == "M8"


def test_every_cause_has_knowledge_and_settings_match_the_defaults():
    """No cause may lack its explanation, and the sample file must not drift."""
    knowledge = KnowledgeBase()
    assert all(knowledge.search_by_tag(cause[3]) for cause in CHECK_TO_CAUSE.values())
    assert load_config("configs/pipeline.yaml").thresholds == DiagnosticThresholds()


@pytest.mark.parametrize(
    ("bad", "fine", "code"),
    [
        ({"mechanical_downtilt_deg": 0, "digital_tilt_deg": 1}, {"mechanical_downtilt_deg": 0}, "R20"),
        ({"mechanical_downtilt_deg": -3, "digital_tilt_deg": 4},
         {"mechanical_downtilt_deg": 0, "digital_tilt_deg": 255}, "R20"),
        ({"mechanical_azimuth_deg": 350, "ue_bearing_deg": 170},
         {"mechanical_azimuth_deg": 350, "ue_bearing_deg": 20}, "R21"),
        ({"serving_ss_sinr_db": 14, "ul_sinr_db": -2}, {"serving_ss_sinr_db": 14, "ul_sinr_db": 5}, "R22"),
        ({"beam_failure_count": 3}, {"beam_failure_count": 2}, "R23"),
        ({"neighbor_pcis": [7, 8, 7]}, {"neighbor_pcis": [7, 8]}, "R24"),
        ({"serving_ss_rsrp_dbm": -90, "neighbor_rsrp_dbm": [-90, -95, -96]},
         {"serving_ss_rsrp_dbm": -90, "neighbor_rsrp_dbm": [-90, -95, -97]}, "R25"),
        ({"pucch_utilization_pct": 95}, {"pucch_utilization_pct": 90}, "R26"),
        ({"prach_failure_pct": 11}, {"prach_failure_pct": 10}, "R26"),
        ({"downlink_throughput_mbps": 95, "rate_limit_mbps": 100},
         {"downlink_throughput_mbps": 90, "rate_limit_mbps": 100}, "R27"),
        ({"license_usage_pct": 120}, {"license_usage_pct": 80}, "R28"),
        ({"cqi": 4, "serving_ss_sinr_db": 20}, {"cqi": 4, "serving_ss_sinr_db": 3}, "R29"),
        ({"rlc_retransmission_pct": 3}, {"rlc_retransmission_pct": 2}, "R30"),
        ({"nr_traffic_share_pct": 10, "serving_ss_sinr_db": 20},
         {"nr_traffic_share_pct": 10, "serving_ss_sinr_db": 2}, "R31"),
        ({"prb_utilization_pct": 80, "neighbor_prb_utilization_pct": 30},
         {"prb_utilization_pct": 60, "neighbor_prb_utilization_pct": 30}, "R32"),
        ({"hardware_alarm": True}, {"hardware_alarm": False}, "R33"),
        ({"unit_temperature_c": 90}, {"unit_temperature_c": 999}, "R34"),
        ({"supply_voltage_v": -42}, {"supply_voltage_v": -48}, "R35"),
        ({"on_battery": True}, {"on_battery": False}, "R35"),
        ({"software_crashed": True}, {"software_crashed": False}, "R36"),
        ({"downlink_throughput_mbps": 500, "throughput_before_upgrade_mbps": 700},
         {"downlink_throughput_mbps": 600, "throughput_before_upgrade_mbps": 700}, "R36"),
        ({"son_change_count": 5}, {"son_change_count": 4}, "R37"),
        ({"core_load_pct": 95}, {"core_load_pct": 50}, "R42"),
        ({"downlink_throughput_mbps": 50, "subscription_limit_mbps": 50},
         {"downlink_throughput_mbps": 50, "subscription_limit_mbps": 0}, "R43"),
        ({"tcp_retransmission_pct": 5}, {"tcp_retransmission_pct": 1}, "R44"),
        ({"ue_throttled": True}, {"ue_throttled": False}, "R45"),
        ({"downlink_throughput_mbps": 148, "ue_max_throughput_mbps": 150},
         {"downlink_throughput_mbps": 100, "ue_max_throughput_mbps": 150}, "R45"),
        ({"anchor_rsrp_dbm": -118}, {"anchor_rsrp_dbm": -100}, "R54"),
        ({"anchor_sinr_db": -3}, {"anchor_sinr_db": 0}, "R54"),
        ({"anchor_prb_utilization_pct": 96}, {"anchor_prb_utilization_pct": 90}, "R55"),
        ({"nr_addition_failure_pct": 20}, {"nr_addition_failure_pct": 5}, "R56"),
        ({"nr_leg_failure_count": 3}, {"nr_leg_failure_count": 2}, "R56"),
        ({"anchor_handover_count": 3}, {"anchor_handover_count": 2}, "R57"),
        ({"anchor_rlf_count": 3}, {"anchor_rlf_count": 2}, "R57"),
    ],
)
def test_each_check_separates_bad_from_fine(bad, fine, code):
    """Each fault is found, and a similar harmless record is not."""
    assert _diagnose(bad)[0].code == code
    assert _diagnose(fine)[0].code == "M0"


@pytest.mark.parametrize(
    ("bad", "fine", "code"),
    [
        ({"backhaul_jitter_ms": 9}, {"backhaul_delay_ms": 8}, "R38"),
        ({"fronthaul_utilization_pct": 95}, {"fronthaul_error_count": 2}, "R39"),
        ({"dscp": 0, "expected_dscp": 46}, {"dscp": 46, "expected_dscp": 46}, "R40"),
        ({"microwave_rx_dbm": -55, "microwave_normal_rx_dbm": -40}, {"microwave_rx_dbm": -55}, "R41"),
    ],
)
def test_transport_faults_replace_the_hint(bad, fine, code):
    """Next to radio data, a transport fault is named; otherwise M8 hints."""
    for row, expected in ((bad, code), (fine, "M8")):
        records = [{"entity_id": "c", "timestamp": 0, "layer": ["physical", "transport"], **row}]
        assert [h.code for h in run_pipeline(records).ranked_hypotheses] == [expected]


def test_direction_and_tilt_are_compared_within_one_cell():
    """Values of different cells in one combined incident do not mix."""
    records = [
        {"entity_id": "a", "timestamp": 0, "layer": "physical", "mechanical_azimuth_deg": 0,
         "mechanical_downtilt_deg": 0},
        {"entity_id": "b", "timestamp": 1, "layer": "physical", "ue_bearing_deg": 180, "digital_tilt_deg": 1},
    ]
    assert run_pipeline(records).top_hypothesis.code == "M0"


def test_cause_codes_are_unique_and_complete():
    """M1 to M8 and R1 to R57 each belong to exactly one check."""
    codes = [cause[0] for cause in CHECK_TO_CAUSE.values()]
    assert sorted(codes) == sorted([f"M{i}" for i in range(1, 9)] + [f"R{i}" for i in range(1, 58)])


def test_healthy_cell_with_every_field_raises_no_alarm():
    """With all data supplied and normal, every check runs and none fires."""
    healthy = {
        "downlink_throughput_mbps": 800, "neighbor_throughput_mbps": 500, "ue_speed_kmh": 5,
        "scheduled_rbs": 220, "handover_count": 0, "ue_distance_km": 0.3, "mechanical_downtilt_deg": 4,
        "digital_tilt_deg": 3, "antenna_height_m": 30, "mechanical_azimuth_deg": 120, "ue_bearing_deg": 100,
        "serving_pci": 10, "neighbor_pcis": [21, 32], "serving_ss_rsrp_dbm": -80,
        "neighbor_rsrp_dbm": [-95, -99],
        "serving_ss_sinr_db": 22, "ul_sinr_db": 15, "dl_bler_pct": 9, "mimo_rank": 3.1, "vswr": 1.2,
        "rlf_count": 0, "prb_utilization_pct": 50, "neighbor_prb_utilization_pct": 45,
        "pdcch_utilization_pct": 40, "ul_interference_dbm": -114, "sync_lost": False,
        "handover_failure_pct": 0.5, "missing_neighbor_count": 0, "dl_mcs": 23, "active_carriers": 2,
        "expected_carriers": 2, "branch_rssi_dbm": [-80, -81, -80, -82], "cell_traffic_gb": 30,
        "usual_cell_traffic_gb": 35, "energy_saving_active": False, "planned_mechanical_downtilt_deg": 4,
        "backhaul_packet_loss_pct": 0, "backhaul_utilization_pct": 40, "beam_failure_count": 0,
        "pucch_utilization_pct": 30, "prach_failure_pct": 1, "rate_limit_mbps": 2000, "baseband_load_pct": 40,
        "license_usage_pct": 50, "cqi_age_ms": 40, "cqi": 13, "rlc_retransmission_pct": 0.1,
        "nr_traffic_share_pct": 90, "hardware_alarm": False, "unit_temperature_c": 50, "on_battery": False,
        "supply_voltage_v": -53, "software_crashed": False, "throughput_before_upgrade_mbps": 810,
        "son_change_count": 0, "backhaul_delay_ms": 5, "backhaul_jitter_ms": 1, "fronthaul_error_count": 0,
        "fronthaul_utilization_pct": 40, "path_mtu_bytes": 1600, "required_mtu_bytes": 1600, "dscp": 46,
        "expected_dscp": 46, "microwave_rx_dbm": -41, "microwave_normal_rx_dbm": -40, "core_load_pct": 40,
        "subscription_limit_mbps": 1000, "server_delay_ms": 30, "tcp_retransmission_pct": 0.1,
        "ue_throttled": False, "ue_max_throughput_mbps": 2000,
        "deployment_mode": "NSA", "anchor_rsrp_dbm": -85, "anchor_sinr_db": 12,
        "anchor_prb_utilization_pct": 45, "anchor_handover_count": 0, "anchor_rlf_count": 0,
        "nr_addition_failure_pct": 1, "nr_leg_failure_count": 0,
    }
    healthy["ul_interference_by_symbol_dbm"] = [-114] * 12
    # A few more records, so that interference can be compared with load.
    rows = [{**healthy, "prb_utilization_pct": 30 + 6 * i} for i in range(7)]
    top = _diagnose(*rows)[0]
    # These three depend on an alarm, so without one they do not appear.
    alarm_only = {"unit_locked_check", "link_alarm_check", "site_check"}
    assert set(top.checks) == set(CHECK_TO_CAUSE) - alarm_only
    assert [name for name, fired in top.checks.items() if fired] == []


BUSY = {
    "scheduled_rbs": 60, "prb_utilization_pct": 97, "pdcch_utilization_pct": 95,
    "neighbor_prb_utilization_pct": 20, "baseband_load_pct": 94,
}


def test_checks_of_one_fault_support_each_other():
    """A busy cell triggers five checks. That is one fault, not five."""
    found = _diagnose(BUSY)
    assert {h.code for h in found} == {"M1", "R7", "R8", "R28", "R32"}
    assert all(h.score == 1.0 and h.verified for h in found)
    assert "Fits with R7: The cell is overloaded" in found[0].supporting_evidence


def test_a_group_counts_once_against_another_fault():
    """Speed competes with one fault, not with five checks."""
    found = _diagnose({**BUSY, "ue_speed_kmh": 90})
    assert {h.score for h in found} == {0.85}
    # With equal scores, the better supported fault comes first.
    assert found[-1].code == "M4"


def test_unrelated_faults_still_compete():
    """Grouping must not hide real ambiguity."""
    found = _diagnose({"ue_speed_kmh": 90, "vswr": 3, "sync_lost": True})
    assert {h.code: h.score for h in found} == {"M4": 0.7, "R4": 0.7, "R10": 0.7}


def test_faults_are_linked_only_through_a_check_that_fired():
    """Overheating and a power problem are one fault only with an alarm."""
    apart = {"temperature_check", "power_check"}
    assert count_faults(apart) == 2
    assert count_faults(apart | {"hardware_check"}) == 1
    assert count_faults([]) == 0
    assert set().union(*SAME_FAULT) <= set(CHECK_TO_CAUSE)


FLAT, SLOPED = [-95] * 12, [-88 - 2 * i for i in range(12)]


def _interference(levels, symbols=None, sync_lost=False, loads=range(10, 80, 10)):
    """Return the causes for interference levels measured at rising load."""
    rows = [
        {"prb_utilization_pct": load, "ul_interference_dbm": level, "sync_lost": sync_lost,
         "ul_interference_by_symbol_dbm": symbols}
        for load, level in zip(loads, levels, strict=False)
    ]
    return [h.code for h in _diagnose(*rows)]


RISING = [-116, -112, -108, -104, -100, -96, -92]
STEADY = [-95, -94, -95, -94, -95, -94, -95]


@pytest.mark.parametrize(
    ("arguments", "first"),
    [
        ({"levels": RISING}, "R48"),  # Follows the load: made by the cell itself
        ({"levels": STEADY, "symbols": FLAT}, "R49"),  # Everything else ruled out
        ({"levels": STEADY, "symbols": SLOPED}, "R50"),  # Strongest at the start
        ({"levels": STEADY, "symbols": FLAT, "sync_lost": True}, "R10"),
        ({"levels": STEADY}, "R9"),  # No symbol data: the source stays open
        ({"levels": STEADY, "symbols": FLAT, "loads": [50] * 7}, "R9"),  # Load never changes
        ({"levels": RISING[-3:]}, "R9"),  # Too few records
        ({"levels": [v - 15 for v in RISING]}, "M0"),  # Rises, but stays harmless
    ],
)
def test_sources_of_uplink_interference_are_told_apart(arguments, first):
    """Only the pattern shows the source; without it, R9 reports the effect."""
    codes = _interference(**arguments)
    assert codes[0] == first
    assert not {"R48", "R49", "R50"} & set(codes[1:])


@pytest.mark.parametrize(
    ("row", "found"),
    [
        ({"serving_ss_rsrp_dbm": -118, "ue_distance_km": 0.2}, True),
        ({"serving_ss_rsrp_dbm": -118, "ue_distance_km": 0.9}, False),
        ({"serving_ss_rsrp_dbm": -118}, False),
    ],
)
def test_weak_signal_close_to_the_site_is_blocked(row, found):
    """Far away, a weak signal is normal."""
    assert ("R46" in [h.code for h in _diagnose(row)]) is found


@pytest.mark.parametrize(("signal", "load", "found"), [(-80, 90, True), (-115, 90, False), (-80, 20, False)])
def test_busy_neighbors_explain_poor_quality_only_with_a_strong_signal(signal, load, found):
    """A weak signal or idle neighbors point elsewhere."""
    row = {"serving_ss_rsrp_dbm": signal, "serving_ss_sinr_db": -4, "neighbor_prb_utilization_pct": load}
    assert ("R47" in [h.code for h in _diagnose(row)]) is found


def test_block_errors_of_an_idle_cell_are_ignored():
    """With almost no traffic, a high error rate means nothing."""

    def fired(*rows):
        """Run the check on records with an error rate and a load."""
        records = [
            {"entity_id": "c", "timestamp": i, "dl_bler_pct": rate, "prb_utilization_pct": load}
            for i, (rate, load) in enumerate(rows)
        ]
        return run_pipeline(records).ranked_hypotheses[0].checks.get("bler_check")

    assert fired((100, 0.1)) is None  # Nothing can be said
    assert fired((100, 0.1), (5, 40)) is False
    assert fired((0, 0.1), (30, 40)) is True
    assert fired((30, None)) is True  # Load unknown


CROWD = {"active_users": 40, "downlink_throughput_mbps": 3, "prb_utilization_pct": 55}


@pytest.mark.parametrize(
    ("changes", "overloaded"),
    [
        ({}, True),  # Half the blocks are free on average, but users are slow
        ({"prb_utilization_pct": None}, True),  # Load unknown
        ({"active_users": 19}, False),
        ({"downlink_throughput_mbps": 5}, False),
        ({"downlink_throughput_mbps": None}, False),  # Only the load can be judged
        ({"prb_utilization_pct": 39}, False),  # Capacity is free: look behind the radio
        ({"serving_ss_rsrp_dbm": -111}, False),  # The signal explains the speed
        ({"serving_ss_sinr_db": -1}, False),
        ({"serving_ss_rsrp_dbm": -90, "serving_ss_sinr_db": 12}, True),
        # Usual values replace the fixed limits, in both directions.
        ({"usual_active_users": 35}, False),
        ({"usual_downlink_throughput_mbps": 4}, False),
        ({"active_users": 9, "usual_active_users": 6}, True),
        (
            {"downlink_throughput_mbps": 69, "usual_downlink_throughput_mbps": 100},
            True,
        ),
        ({"active_users": 1.5, "usual_active_users": 0.5}, False),  # Still nearly empty
        ({"usual_active_users": 0, "usual_downlink_throughput_mbps": 0}, True),  # Unusable
    ],
)
def test_crowded_cell_is_overloaded_before_it_is_full(changes, overloaded):
    """Many users with little speed each are congestion below 90% load."""
    top = _diagnose({**CROWD, **changes})[0]
    assert top.checks["load_check"] is overloaded
    assert not overloaded or (top.code, top.verified) == ("R7", True)


def test_one_user_filling_a_cell_is_no_overload():
    """A single large download uses all resource blocks without a crowd."""
    assert _diagnose({"prb_utilization_pct": 97, "active_users": 1})[0].code == "M0"
    assert _diagnose({"prb_utilization_pct": 97, "active_users": 2})[0].code == "R7"
    assert _diagnose({"prb_utilization_pct": 97})[0].code == "R7"  # Number unknown
