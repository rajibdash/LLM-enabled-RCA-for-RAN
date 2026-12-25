# Author: Rajib Dash
"""Built-in knowledge for the causes R20 to R45, as (tag, title, text).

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
)
