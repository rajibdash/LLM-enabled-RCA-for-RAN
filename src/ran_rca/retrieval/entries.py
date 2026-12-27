# Author: Rajib Dash
"""Built-in knowledge for the causes R20 to R57, as (tag, title, text).

Written for this project from general radio network knowledge.
"""
from __future__ import annotations

ENTRIES: tuple[tuple[str, str, str], ...] = (
    (
        "low_downtilt",
        "Too little downtilt",
        "An antenna that points almost to the horizon serves distant users and disturbs "
        "neighboring cells. Compare the tilt with the plan and the distance to the next site.",
    ),
    (
        "swapped_sectors",
        "Swapped sectors or feeders",
        "If users are mostly behind the antenna that serves them, feeders may be swapped or the "
        "recorded azimuth wrong. Reflections can look similar in dense cities.",
    ),
    (
        "uplink_coverage",
        "Uplink weaker than downlink",
        "The phone hears the cell but the cell hardly hears the phone. Check phone power limits, "
        "receive branches, uplink interference and the band used for the uplink.",
    ),
    (
        "beam_management",
        "Beam failures",
        "The phone keeps losing its beam. Check beam settings, blocked paths and fast movement.",
    ),
    (
        "pci_confusion",
        "PCI confusion",
        "The serving cell cannot tell two neighbors with the same PCI apart. Replan one of them. "
        "The same PCI on different frequencies is harmless.",
    ),
    (
        "overlapping_coverage",
        "Overlapping coverage",
        "Without a dominant cell, neighbors interfere and phones change cell often. Adjust tilt, "
        "direction or power so that one cell leads.",
    ),
    (
        "uplink_control_channel",
        "Uplink control or random access shortage",
        "Phones cannot get access or send confirmations in time. Check the number of users and "
        "the PUCCH and PRACH configuration.",
    ),
    (
        "rate_limit",
        "Scheduler, QoS or slice limit",
        "The user gets exactly what the configured limit allows. Check whether the limit is "
        "intended.",
    ),
    (
        "baseband_capacity",
        "Baseband or license limit",
        "The site cannot process or is not licensed for more traffic, even if radio resources are "
        "free.",
    ),
    (
        "channel_quality_report",
        "Wrong or late channel quality reports",
        "The cell chooses the data rate from these reports. Check the reporting period, lost "
        "uplink reports and phone behavior.",
    ),
    (
        "rlc_retransmission",
        "RLC retransmissions",
        "Data is lost even after the faster retransmissions below RLC. Check for poor signal, "
        "uplink problems and RLC timers.",
    ),
    (
        "dual_connectivity_split",
        "Poor split between 4G and 5G",
        "Check the split settings, thresholds and flow control between the 4G and 5G parts.",
    ),
    (
        "load_balancing",
        "Poor load balancing",
        "Users stay on a busy cell while another is almost empty. Check the load balancing and "
        "cell reselection settings.",
    ),
    (
        "hardware_fault",
        "Hardware fault",
        "The radio unit, amplifier or baseband unit reports a fault. Look up the alarm in the "
        "vendor's documentation.",
    ),
    (
        "overheating",
        "Overheating",
        "Equipment lowers its power or shuts down when too hot. Check fans, filters, air "
        "conditioning and sunlight.",
    ),
    (
        "power_supply",
        "Power supply problem",
        "On battery or low voltage, a site may switch off carriers. Check mains power, rectifiers "
        "and batteries.",
    ),
    (
        "software_fault",
        "Software fault or failed upgrade",
        "Compare the performance before and after the change, check known issues and consider "
        "going back to the earlier version.",
    ),
    (
        "self_optimization",
        "Optimization functions working against each other",
        "If settings change again and again, two functions may undo each other's work. Check the "
        "change history and give them clear limits.",
    ),
    (
        "backhaul_delay",
        "Backhaul delay or jitter",
        "Delay slows down TCP and coordination between cells. Check the route, queues and "
        "overloaded links.",
    ),
    (
        "fronthaul",
        "Fronthaul problem",
        "The link between the radio and baseband units loses data. Check optics, fibers, "
        "connectors and link capacity.",
    ),
    (
        "mtu_or_marking",
        "Wrong MTU size or QoS marking",
        "Packets that are too large are split or dropped, and wrongly marked packets get the "
        "wrong priority. Check every device on the path.",
    ),
    (
        "microwave_fading",
        "Microwave link fading",
        "A lower receive level forces the link to a slower rate. Compare with rain at that time, "
        "and check antenna alignment.",
    ),
    (
        "core_overload",
        "Core network overload",
        "The user plane function cannot forward the traffic fast enough. Check whether many cells "
        "are affected at once.",
    ),
    (
        "subscription_limit",
        "Subscription speed limit",
        "The user gets the speed that was paid for, or a data allowance is used up. This is not a "
        "network fault.",
    ),
    (
        "slow_server",
        "Slow server or TCP problems",
        "If other services are fast for the same user, the cause is outside the mobile network.",
    ),
    (
        "phone_limit",
        "Phone limits",
        "The phone has reached the highest speed it supports, or slows down because of heat or "
        "battery saving. This is not a network fault.",
    ),
    (
        "blocked_path",
        "Blocked signal path",
        "The signal is weak although the user is close to the site. Look for buildings, trees or "
        "walls in between. Low transmit power and indoor users look similar.",
    ),
    (
        "neighbor_load",
        "Interference from busy neighbor cells",
        "The signal is strong but its quality is poor while neighbors are busy. Reduce overlap or "
        "coordinate the use of resources between the cells.",
    ),
    (
        "passive_intermodulation",
        "Passive intermodulation",
        "Bad connectors, loose metal parts or rust mix the cell's own transmit signals into the "
        "uplink. Confirm with a PIM test on site.",
    ),
    (
        "external_interference",
        "External interference",
        "The interference does not follow the cell's load, timing is in order and there is no "
        "sign of distant cells. Search with a spectrum analyzer and report illegal transmitters.",
    ),
    (
        "atmospheric_ducting",
        "Atmospheric ducting",
        "Signals from cells far away arrive late and disturb the first uplink symbols most. It "
        "depends on the weather and usually affects many TDD sites at once.",
    ),
    (
        "unit_locked",
        "Locked radio unit",
        "An operator has locked the unit, so it does not transmit. Check for planned work and "
        "unlock it when the work is finished.",
    ),
    (
        "link_alarm",
        "Faulty transmission link",
        "Signal loss, framing errors or many bit errors on a link. Check fibers, connectors, "
        "optical modules, microwave links and the equipment at the other end.",
    ),
    (
        "site_conditions",
        "Harmful conditions at the site",
        "Fire, smoke, water, ice, storm, vibration or cold can damage equipment or shut it "
        "down. Look after the safety of people first, then send someone to the site.",
    ),
    (
        "anchor_signal",
        "Weak 4G anchor signal",
        "In non-standalone 5G, the phone needs a good 4G connection to keep 5G. Check coverage and "
        "interference of the 4G cell, and whether a better 4G band can be the anchor.",
    ),
    (
        "anchor_load",
        "Overloaded 4G anchor cell",
        "The 4G cell carries the control messages of non-standalone 5G and often part of the data. "
        "Spread the anchor users over more 4G carriers, or move them to standalone 5G.",
    ),
    (
        "nr_addition",
        "5G not added or often lost",
        "Check 5G coverage, the 4G to 5G neighbor relations, the measurement settings for adding 5G "
        "and the X2 link between the 4G and 5G nodes.",
    ),
    (
        "anchor_change",
        "Unstable 4G anchor connection",
        "When the anchor cell changes or its radio link fails, the 5G part may be released and added "
        "again. Check the 4G handover settings and coverage.",
    ),
)
