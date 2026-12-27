# Author: Rajib Dash
"""Example sentences for each cause, in everyday words.

The text search compares a ticket with these sentences. They were written for
this project and do not come from real tickets.
"""
from __future__ import annotations

#: Label of sentences that describe no network fault.
NO_FAULT = "NONE"

EXAMPLES: dict[str, tuple[str, ...]] = {
    "M1": (
        "The user is given only a small part of the radio capacity",
        "The scheduler assigns too few resource blocks",
        "Not enough airtime for each user in this cell",
    ),
    "M2": (
        "The phone keeps jumping between cells",
        "The device switches back and forth from one mast to another",
        "Constant cell changes interrupt the connection",
    ),
    "M3": (
        "The antenna is tilted too far towards the ground",
        "The panel points down too steeply after the work",
        "Too much tilt, so the edge of the cell has no signal",
    ),
    "M4": (
        "Slow internet while travelling at high speed on a train",
        "Problems only when driving fast on the highway",
        "The user is moving very quickly",
    ),
    "M5": (
        "Two neighboring cells use conflicting cell identities",
        "The reference signals of two cells collide because of their PCI",
    ),
    "M6": (
        "The cell reaches users many kilometers away",
        "Distant users connect to this cell although others are closer",
        "The signal travels too far beyond the planned area",
    ),
    "M7": (
        "The phone stays on a slow cell although a neighbor would be faster",
        "A better cell nearby is not used",
    ),
    "R3": (
        "The phone receives only one data stream at a time",
        "MIMO does not work and only one layer is used",
    ),
    "R4": (
        "Water in the antenna connector",
        "The feeder cable is damaged",
        "Animals bit through the antenna cable",
        "A loose connector on the antenna line reflects power",
    ),
    "R5": (
        "The phone loses the radio connection again and again and must reconnect",
        "Repeated dropped radio links",
    ),
    "R6": (
        "No reception in the basement",
        "Weak signal inside the building",
        "There is a coverage hole in this area",
        "Almost no bars at the edge of the village",
        "Behind the mountain there is no signal",
    ),
    "R7": (
        "Too many people use the cell at the same time",
        "The cell is overcrowded during the concert",
        "Big crowd at the event and the internet crawls",
        "The network is full every evening",
    ),
    "R9": (
        "High noise level on the uplink receiver",
        "Something disturbs the signals from the phones",
    ),
    "R10": (
        "The GPS receiver of the site has failed",
        "The base station lost its clock",
        "The site has no time synchronization any more",
    ),
    "R11": (
        "Handovers to the next cell often fail",
        "The call breaks when moving to the next cell because the handover fails",
    ),
    "R12": (
        "A neighbor cell is missing in the neighbor list",
        "The new site was not entered as a neighbor",
        "Nobody defined the relation to the adjacent cell",
    ),
    "R14": (
        "Carrier aggregation does not work and only one carrier is used",
        "The second carrier is missing",
    ),
    "R15": (
        "One antenna branch is dead",
        "One receive path is much weaker than the others",
    ),
    "R16": (
        "The cell looks fine but has no users",
        "There are no alarms but no traffic since last night",
        "The cell is asleep and serves nobody",
    ),
    "R17": (
        "Carriers are switched off at night to save energy",
        "The power saving function shuts down a layer",
        "Cells go to sleep to reduce the electricity bill",
    ),
    "R18": (
        "A setting was changed by mistake",
        "A wrong parameter was entered during the change",
        "The configuration does not match the plan",
    ),
    "R19": (
        "The fiber to the site was cut by construction work",
        "The transmission line to the station is congested",
        "The connection between the site and the core loses packets",
    ),
    "R20": (
        "The antenna is not tilted enough and points to the horizon",
    ),
    "R21": (
        "The antenna cables of two sectors were swapped",
        "The sectors are connected the wrong way round",
        "The antenna points in the wrong direction",
    ),
    "R23": (
        "The phone keeps losing its beam",
    ),
    "R24": (
        "Two neighbors have the same PCI and handovers go to the wrong one",
        "The same cell identity is used twice nearby",
    ),
    "R25": (
        "Many cells are equally strong and none dominates",
        "Several overlapping cells disturb each other in this place",
    ),
    "R26": (
        "Phones cannot get access because the access channel is full",
        "Too many phones try to connect at once and are rejected",
    ),
    "R27": (
        "A policy in the network caps the speed",
        "The slice or quality profile limits the data rate",
    ),
    "R28": (
        "The baseband processor is at its limit",
        "The capacity license of the site is used up",
    ),
    "R32": (
        "One cell is full while the neighbor is empty",
        "Users are spread unevenly between the cells",
    ),
    "R33": (
        "The radio unit is defective",
        "The amplifier has failed and must be exchanged",
        "A hardware module is broken",
    ),
    "R34": (
        "The equipment is too hot",
        "The fan has stopped and the temperature is rising",
        "The air conditioning in the shelter has failed",
    ),
    "R35": (
        "Power outage at the site",
        "The site runs on batteries",
        "The generator did not start after the blackout",
        "The mains supply is gone",
    ),
    "R36": (
        "The problem began after a software update",
        "The new release makes the node crash",
        "After the upgrade the performance is worse",
        "The base station reboots by itself",
    ),
    "R37": (
        "Two optimization functions work against each other",
        "Automatic optimization changes the settings again and again",
    ),
    "R38": (
        "High delay on the link behind the site",
        "The latency on the transport network varies strongly",
    ),
    "R39": (
        "The link between the radio unit and the baseband unit has errors",
        "The optical module on the fronthaul is dirty",
    ),
    "R40": (
        "Packets are too large and get split",
        "The quality marking of the packets is wrong",
    ),
    "R41": (
        "The microwave link fails when it rains",
        "The radio relay is weak in bad weather",
        "The dish to the next site is out of alignment",
    ),
    "R42": (
        "The core network is overloaded",
        "The gateway in the data center cannot handle the traffic",
        "Users in the whole country are slow at the same time",
    ),
    "R43": (
        "The customer has a slow tariff",
        "The data allowance is used up",
        "The contract only includes a low speed",
    ),
    "R44": (
        "Only one website is slow and everything else is fast",
        "The server of the video service is overloaded",
        "A single app does not load",
    ),
    "R45": (
        "The phone is too old for high speeds",
        "The phone overheats and slows down",
        "The device does not support 5G",
    ),
    "R46": (
        "A new building blocks the signal",
        "Trees have grown in front of the antenna",
    ),
    "R48": (
        "Rusty metal near the antenna creates interference",
        "Loose screws on the mast mix the signals",
    ),
    "R49": (
        "A jammer disturbs the network",
        "An illegal repeater causes interference",
        "An unknown transmitter disturbs the receivers",
    ),
    "R50": (
        "Signals from very distant cells arrive because of the weather",
    ),
    "R51": (
        "The unit was locked for maintenance and not unlocked",
        "An operator has blocked the radio unit",
    ),
    "R52": (
        "The transmission link reports loss of signal",
        "The line to the site is down",
    ),
    "R53": (
        "The site is flooded",
        "There was a fire in the equipment room",
        "Ice has formed on the mast",
        "Storm damage at the site",
    ),
    "R8": (
        "The control channel is full",
        "There is no room left to schedule more phones",
    ),
    "R13": (
        "The signal is strong but the cell uses a slow data rate",
        "Wrong modulation is chosen although conditions are good",
    ),
    "R22": (
        "The cell can hardly hear the phone",
        "The phone receives well but its own signal is too weak",
    ),
    "R29": (
        "Quality reports from the phones arrive too late",
        "The phone reports wrong signal quality",
    ),
    "R30": (
        "Data has to be sent again and again",
        "Many packets are lost and repeated on the radio link",
    ),
    "R31": (
        "Most traffic goes over 4G although 5G is available",
        "5G is hardly used",
    ),
    "R47": (
        "Busy neighbor cells disturb this cell",
        "The signal is strong but the quality is bad because neighbors transmit a lot",
    ),
    "NONE": (
        "The customer asks about the invoice",
        "Question about the contract",
        "The customer wants a new SIM card",
        "Everything works fine again",
        "The problem no longer occurs",
        "Routine maintenance finished without findings",
        "Inspection planned for next week",
        "Test results are normal, speed is good",
        "The customer says thank you",
        "Address change",
        "Please send the report",
        "Opening hours of the store",
        "The site was cleaned and painted",
        "New password needed for the system",
        "Batteries and fans were checked and are fine",
    ),
}
