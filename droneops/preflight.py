"""Deterministic Part 107 + Remote ID preflight checker for a planned mission.

The checks are plain if-statements, each tied to the regulation section it comes from, so the
result never depends on the language model. The LLM is only used afterwards (optional) to write a
plain-English briefing from these findings plus the retrieved rule text.

Scope: commercial / certificated flights under Part 107. Recreational flights under 49 U.S.C.
44809 follow different rules and are only flagged, not checked in detail.
"""
from __future__ import annotations

import datetime as dt
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"

# 14 CFR 107.205: the sections a certificate of waiver can cover.
WAIVABLE = {"107.25", "107.29", "107.31", "107.33", "107.35", "107.37", "107.39", "107.41", "107.51",
            "107.145"}
CONTROLLED = {"B", "C", "D", "E-surface"}
NIGHT_TRAINING_CUTOFF = dt.date(2021, 4, 6)


@dataclass
class Mission:
    name: str = "mission"
    operation: str = "part107"           # "part107" | "recreational"
    date: dt.date = field(default_factory=dt.date.today)
    takeoff_weight_lb: float = 2.0
    max_altitude_ft_agl: float = 200
    structure_height_ft: float | None = None   # tallest structure the flight stays near
    within_400ft_of_structure: bool = False
    max_groundspeed_mph: float = 30
    time_of_day: str = "day"              # "day" | "civil_twilight" | "night"
    anti_collision_light_sm: float = 0    # how far away the strobe is visible, statute miles
    visibility_sm: float = 10
    cloud_below_ft: float | None = None   # vertical gap from the aircraft up to the cloud base
    cloud_horizontal_ft: float | None = None
    airspace: str = "G"                   # "B" | "C" | "D" | "E-surface" | "G"
    atc_authorization: bool = False       # LAANC or DroneZone authorization
    restricted_or_tfr: bool = False       # prohibited/restricted area or TFR on the route
    permission_from_controlling_agency: bool = False
    bvlos: bool = False
    visual_observer: bool = False
    aircraft_count: int = 1
    over_people: str = "none"             # "none" | "participants" | "non_participants" | "crowd"
    category: int | None = None           # operations-over-people category 1-4
    exposed_rotating_parts: bool = True
    from_moving_vehicle: str = "no"       # "no" | "land_or_water" | "aircraft"
    sparsely_populated: bool = False
    carrying_property_for_hire: bool = False
    remote_id: str = "standard"           # "standard" | "module" | "none"
    in_fria: bool = False                 # FAA-recognized identification area
    pilot_certificate: bool = True        # Part 107 remote pilot certificate
    last_test_or_training: dt.date | None = None
    hazardous_material: bool = False
    transponder_or_adsb_on: bool = False
    waivers: list[str] = field(default_factory=list)   # e.g. ["107.31"]

    @classmethod
    def from_toml(cls, path: Path) -> "Mission":
        data = tomllib.loads(path.read_text())
        known = set(cls.__dataclass_fields__)
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown mission fields: {', '.join(sorted(unknown))}")
        return cls(**data)


@dataclass
class Finding:
    status: str
    rule: str          # section number, e.g. "107.51(b)"
    message: str

    @property
    def section(self) -> str:
        return self.rule.split("(")[0]

    @property
    def source_id(self) -> str:
        return f"14 CFR {self.section}"


def _f(status, rule, msg):
    return Finding(status, rule, msg)


def check(m: Mission) -> list[Finding]:
    out: list[Finding] = []
    add = out.append

    if m.operation == "recreational":
        add(_f(INFO, "107.1(b)(2)", "Recreational flights under 49 U.S.C. 44809 are outside Part 107. "
               "Check the 44809(a) limits (TRUST test, registration, 400 ft in Class G, authorization in "
               "controlled airspace). This checker covers Part 107 only."))
        return out

    # Aircraft
    if m.takeoff_weight_lb >= 55:
        add(_f(FAIL, "107.3", f"{m.takeoff_weight_lb:g} lb is not a small unmanned aircraft (must be under "
               "55 lb on takeoff, everything on board included). Part 107 does not apply."))
    if m.hazardous_material:
        add(_f(FAIL, "107.36", "A small unmanned aircraft may not carry hazardous material."))
    if m.transponder_or_adsb_on:
        add(_f(FAIL, "107.52", "Transponder or ADS-B Out must be off unless the FAA authorizes it "
               "(107.52, 107.53)."))

    # Pilot
    if not m.pilot_certificate:
        add(_f(FAIL, "107.12", "The remote pilot in command needs a remote pilot certificate with a "
               "small UAS rating (or someone without one must fly under direct supervision)."))
    if m.last_test_or_training is None:
        add(_f(WARN, "107.65", "No knowledge test / recurrent training date given. It must be within "
               "the previous 24 calendar months."))
    else:
        months = (m.date.year - m.last_test_or_training.year) * 12 + m.date.month - m.last_test_or_training.month
        if months > 24:
            add(_f(FAIL, "107.65", f"Last knowledge test or recurrent training was {months} calendar months "
                   "ago; it must be within the previous 24 calendar months."))
        else:
            add(_f(PASS, "107.65", f"Aeronautical knowledge recency OK ({months} calendar months ago)."))

    # Altitude, speed, weather (107.51)
    if m.max_altitude_ft_agl <= 400:
        add(_f(PASS, "107.51(b)", f"Altitude {m.max_altitude_ft_agl:g} ft AGL is within 400 ft."))
    elif m.within_400ft_of_structure and m.structure_height_ft is not None \
            and m.max_altitude_ft_agl <= m.structure_height_ft + 400:
        add(_f(PASS, "107.51(b)", f"{m.max_altitude_ft_agl:g} ft AGL is allowed because the flight stays "
               f"within 400 ft of a {m.structure_height_ft:g} ft structure and no more than 400 ft above it."))
    else:
        add(_f(FAIL, "107.51(b)", f"{m.max_altitude_ft_agl:g} ft AGL is above the 400 ft limit (the only "
               "exception is within a 400 ft radius of a structure, up to 400 ft above its top)."))
    if m.max_groundspeed_mph > 100:
        add(_f(FAIL, "107.51(a)", f"Groundspeed {m.max_groundspeed_mph:g} mph exceeds 87 knots (100 mph)."))
    if m.visibility_sm < 3:
        add(_f(FAIL, "107.51(c)", f"Flight visibility {m.visibility_sm:g} SM is below the 3 statute mile minimum."))
    if m.cloud_below_ft is not None and m.cloud_below_ft < 500:
        add(_f(FAIL, "107.51(d)", f"Only {m.cloud_below_ft:g} ft below the clouds; need at least 500 ft."))
    if m.cloud_horizontal_ft is not None and m.cloud_horizontal_ft < 2000:
        add(_f(FAIL, "107.51(d)", f"Only {m.cloud_horizontal_ft:g} ft from clouds horizontally; need 2,000 ft."))

    # Night / twilight (107.29)
    if m.time_of_day in ("night", "civil_twilight"):
        if m.anti_collision_light_sm < 3:
            add(_f(FAIL, "107.29", f"{m.time_of_day.replace('_', ' ').title()} flight needs lighted "
                   "anti-collision lighting visible for at least 3 statute miles."))
        else:
            add(_f(PASS, "107.29", "Anti-collision lighting visible for 3+ statute miles."))
        if m.time_of_day == "night" and m.last_test_or_training and m.last_test_or_training <= NIGHT_TRAINING_CUTOFF:
            add(_f(FAIL, "107.29(a)(1)", "Night flight needs the knowledge test or training completed after "
                   "April 6, 2021."))

    # Airspace (107.41, 107.45, 107.47)
    if m.airspace in CONTROLLED:
        if m.atc_authorization:
            add(_f(PASS, "107.41", f"Class {m.airspace} airspace with ATC authorization."))
        else:
            add(_f(FAIL, "107.41", f"Class {m.airspace} airspace needs prior ATC authorization (e.g. LAANC)."))
    elif m.airspace != "G":
        add(_f(WARN, "107.41", f"Unrecognized airspace {m.airspace!r}; use B, C, D, E-surface or G."))
    if m.restricted_or_tfr and not m.permission_from_controlling_agency:
        add(_f(FAIL, "107.45", "Prohibited/restricted area or TFR on the route: needs permission from the "
               "using or controlling agency (107.45, 107.47)."))

    # Line of sight, crew (107.31, 107.33, 107.35)
    if m.bvlos:
        add(_f(FAIL, "107.31", "Beyond visual line of sight: the pilot or a visual observer must see the "
               "aircraft for the entire flight, unaided except for corrective lenses."))
    if m.aircraft_count > 1:
        add(_f(FAIL, "107.35", f"One person may not fly or act as RPIC/VO for {m.aircraft_count} aircraft "
               "at the same time."))
    if m.visual_observer:
        add(_f(INFO, "107.33", "Visual observer: keep effective communication with the RPIC at all times."))

    # Moving vehicle (107.25)
    if m.from_moving_vehicle == "aircraft":
        add(_f(FAIL, "107.25(a)", "No operating from a moving aircraft."))
    elif m.from_moving_vehicle == "land_or_water":
        if not m.sparsely_populated or m.carrying_property_for_hire:
            add(_f(FAIL, "107.25(b)", "From a moving land or water vehicle only over a sparsely populated "
                   "area and not carrying another person's property for hire."))
        else:
            add(_f(PASS, "107.25(b)", "Moving vehicle over a sparsely populated area, no property for hire."))

    # Over people (107.39, Subpart D)
    if m.over_people in ("non_participants", "crowd"):
        cat = m.category
        if cat is None:
            add(_f(FAIL, "107.39", "Flying over non-participants needs an operations-over-people category "
                   "(1-4) unless they are under a covered structure or in a stationary vehicle."))
        elif cat == 1 and (m.takeoff_weight_lb > 0.55 or m.exposed_rotating_parts):
            add(_f(FAIL, "107.110", "Category 1 needs 0.55 lb or less and no exposed rotating parts that "
                   "could lacerate skin."))
        elif cat == 3 and m.over_people == "crowd":
            add(_f(FAIL, "107.125(b)", "Category 3 may not fly over open-air assemblies of people."))
        else:
            add(_f(PASS, "107.39", f"Over people under Category {cat}; aircraft must meet that category."))
        if m.over_people == "crowd" and m.remote_id not in ("standard", "module"):
            add(_f(FAIL, "107.110(b)", "Sustained flight over open-air assemblies needs Remote ID "
                   "(89.110 or 89.115(a))."))

    # Remote ID (Part 89)
    if m.remote_id == "standard":
        add(_f(PASS, "89.110", "Standard Remote ID aircraft: broadcasts from takeoff to shutdown."))
    elif m.remote_id == "module":
        msg = "Remote ID broadcast module: the pilot must keep the aircraft in sight the whole flight."
        add(_f(FAIL if m.bvlos else PASS, "89.115(a)", msg))
    elif m.in_fria:
        add(_f(PASS, "89.115(b)", "No Remote ID, inside an FAA-recognized identification area (stay inside "
               "it and keep the aircraft in sight)."))
    else:
        add(_f(FAIL, "89.105", "No Remote ID: needs a standard Remote ID aircraft, a broadcast module, or "
               "a flight inside an FAA-recognized identification area."))

    add(_f(INFO, "107.49", "Before flight: assess weather, airspace, people and hazards; brief the crew; "
           "check control links, power, and any payload."))

    # Waivers turn a FAIL on a waivable section into a WARN (holder must follow the waiver's terms).
    for f in out:
        if f.status == FAIL and f.section in m.waivers and f.section in WAIVABLE:
            f.status = WARN
            f.message += f" Covered by your waiver for {f.section}; follow its conditions."
        elif f.status == FAIL and f.section in WAIVABLE:
            f.message += " (Waivable under 107.205.)"
    return out


def verdict(findings: list[Finding]) -> str:
    if any(f.status == FAIL for f in findings):
        return "NO-GO"
    if any(f.status == WARN for f in findings):
        return "GO WITH CAUTION"
    return "GO"


def render(m: Mission, findings: list[Finding]) -> str:
    icon = {PASS: "ok  ", WARN: "warn", FAIL: "FAIL", INFO: "info"}
    lines = [f"Preflight: {m.name}  ->  {verdict(findings)}", ""]
    order = {FAIL: 0, WARN: 1, PASS: 2, INFO: 3}
    for f in sorted(findings, key=lambda f: order[f.status]):
        lines.append(f"  [{icon[f.status]}] 14 CFR {f.rule:<12} {f.message}")
    return "\n".join(lines)


BRIEF_PROMPT = """Write a short preflight briefing (under 150 words) for the remote pilot.
Start with the verdict. Explain each FAIL and WARN in plain words and what would fix it,
citing the numbered rule sources like [2]. Use only the findings and sources below.

Verdict: {verdict}
Findings:
{findings}"""


def briefing_messages(m: Mission, findings: list[Finding], hits) -> list[dict]:
    from .answer import SYSTEM, format_sources
    fl = "\n".join(f"- {f.status} 14 CFR {f.rule}: {f.message}" for f in findings if f.status != PASS)
    q = BRIEF_PROMPT.format(verdict=verdict(findings), findings=fl or "- none")
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n\n{format_sources(hits)}\n\n{q}"}]
