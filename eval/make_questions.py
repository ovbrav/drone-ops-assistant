"""Writes eval/questions.jsonl. Each fact is a list of regex alternatives; ALL facts must match.

split: "dev" questions may be looked at while tuning prompts/k; "test" questions are only scored.
"""
import json
from pathlib import Path

R = "14 CFR "
Q = []
def q(split, question, gold, facts, answerable=True, kind="rules"):
    Q.append(dict(id=f"q{len(Q)+1:03d}", split=split, kind=kind, question=question, gold=gold,
                  facts=facts, answerable=answerable))

# ---------- Part 107 rules ----------
q("dev", "What is the maximum altitude for a Part 107 drone flight?", [R+"107.51"], [[r"400\s*(feet|ft|foot)"]])
q("test", "Can I fly higher than 400 feet if I'm inspecting a tall tower?", [R+"107.51"],
  [[r"400[- ](foot|ft|feet) radius|within 400\s*(feet|ft)"], [r"400\s*(feet|ft)\s*above|above the structure"]])
q("test", "How fast am I allowed to fly my drone under Part 107?", [R+"107.51"], [[r"87\s*knots", r"100\s*(mph|miles per hour)"]])
q("dev", "What's the minimum flight visibility for a Part 107 operation?", [R+"107.51"], [[r"3\s*(statute )?miles", r"three (statute )?miles"]])
q("test", "How far do I need to stay from clouds?", [R+"107.51"], [[r"500\s*(feet|ft)"], [r"2,?000\s*(feet|ft)"]])
q("test", "What do I need to fly a drone at night under Part 107?", [R+"107.29"],
  [[r"anti-?collision"], [r"3\s*statute miles|3 miles|three"], [r"knowledge test|training"]])
q("dev", "When exactly is civil twilight for drone rules outside Alaska?", [R+"107.29"], [[r"30 minutes"]])
q("test", "Can I turn off my anti-collision light at night if it's too bright?", [R+"107.29"],
  [[r"reduce|dim"], [r"not (extinguish|turn (it )?off)|may not extinguish|can't turn|cannot turn"]])
q("test", "Do I need permission to fly near an airport in Class C airspace?", [R+"107.41"],
  [[r"authori[sz]ation"], [r"ATC|air traffic control"]])
q("dev", "Which airspace classes require ATC authorization for a Part 107 flight?", [R+"107.41"],
  [[r"\bB\b"], [r"\bC\b"], [r"\bD\b"], [r"\bE\b"]])
q("test", "Can I fly my drone from a moving car?", [R+"107.25"], [[r"sparsely populated"]])
q("test", "Can I operate a drone from a helicopter or airplane in flight?", [R+"107.25"], [[r"\bno\b|not|cannot|can't|may not"]])
q("test", "Can one pilot fly two drones at the same time under Part 107?", [R+"107.35"], [[r"\bno\b|not|cannot|can't|may not|more than one"]])
q("dev", "When do I have to report a drone accident to the FAA?", [R+"107.9"],
  [[r"10 (calendar )?days"], [r"serious injury|loss of consciousness"], [r"\$?500"]])
q("test", "My drone hit a parked car and the repair costs $300. Do I have to report it?", [R+"107.9"],
  [[r"\bno\b|not required|don't|do not|does not|doesn't"], [r"\$?500"]])
q("test", "How old do you have to be to get a remote pilot certificate?", [R+"107.61"], [[r"16"]])
q("test", "How often do I need recurrent training to keep flying under Part 107?", [R+"107.65"], [[r"24 (calendar )?months"]])
q("dev", "If I fail the Part 107 knowledge test, how long until I can retake it?", [R+"107.71"], [[r"14 (calendar )?days"]])
q("test", "How long is a temporary remote pilot certificate valid?", [R+"107.64"], [[r"120 (calendar )?days"]])
q("test", "I moved. How long do I have to update my address on my remote pilot certificate?", [R+"107.77"], [[r"30 days"]])
q("test", "Can my drone carry hazardous materials?", [R+"107.36"], [[r"\bno\b|not|may not|cannot|can't"]])
q("test", "Can I have ADS-B Out turned on in my Part 107 drone?", [R+"107.53"], [[r"\bno\b|not|unless|prohibit"]])
q("test", "Who has the right of way, my drone or a manned aircraft?", [R+"107.37"], [[r"yield|give way|right of way"]])
q("dev", "What must I check before every flight under Part 107?", [R+"107.49"],
  [[r"weather"], [r"airspace"], [r"control link|link"], [r"power|battery"]])
q("test", "What does a visual observer have to do?", [R+"107.33", R+"107.3"], [[r"communicat"], [r"see|visual|scan"]])
q("test", "Can I use binoculars to keep visual line of sight with my drone?", [R+"107.31"],
  [[r"unaided|corrective lenses|no\b|not"]])
q("test", "Can I fly a drone over people who are not part of my operation?", [R+"107.39"],
  [[r"categor"], [r"covered structure|stationary vehicle|participat"]])
q("dev", "What are the requirements for a Category 1 drone to fly over people?", [R+"107.110"],
  [[r"0\.55\s*(pounds|lb)"], [r"rotating parts|lacerate"]])
q("test", "What impact energy limit applies to Category 2 drones flying over people?", [R+"107.120"], [[r"11 foot-?pounds"]])
q("test", "What is the kinetic energy limit for Category 3 operations over people?", [R+"107.130"], [[r"25 foot-?pounds"]])
q("test", "Can a Category 3 drone fly over a crowd at an outdoor concert?", [R+"107.125"],
  [[r"\bno\b|not|must not|may not|cannot|can't"], [r"open-air assembl|assembl|crowd"]])
q("test", "Which Part 107 rules can be waived?", [R+"107.205"],
  [[r"107\.31|visual line of sight|line of sight"], [r"107\.39|over (people|human)"], [r"107\.29|night|anti-?collision"]])
q("test", "Can I get a waiver to fly beyond visual line of sight to deliver packages for money?", [R+"107.205"],
  [[r"no waiver|not|won't|will not|cannot"], [r"compensation|hire"]])
q("test", "What counts as a small unmanned aircraft?", [R+"107.3"], [[r"55\s*(pounds|lb)"]])
q("test", "Does Part 107 apply to recreational flyers who follow 49 U.S.C. 44809?", [R+"107.1"],
  [[r"\bno\b|not|does not|doesn't|exclud|except"]])
q("test", "What ID do I have to show if a police officer asks for it during a Part 107 flight?", [R+"107.7"],
  [[r"remote pilot certificate|certificate"], [r"identification|ID"]])
q("test", "Can someone without a Part 107 certificate fly my drone?", [R+"107.12"],
  [[r"direct supervision|supervis"], [r"take (direct )?control|immediately"]])
q("dev", "Am I allowed to drop things from my drone?", [R+"107.23"], [[r"undue hazard|hazard"]])
q("test", "What happens if I deviate from a Part 107 rule during an in-flight emergency?", [R+"107.21"],
  [[r"deviat"], [r"report|written"]])

# ---------- Remote ID (Part 89) ----------
q("dev", "What are the ways to comply with Remote ID?", [R+"89.105", R+"89.110", R+"89.115"],
  [[r"standard"], [r"broadcast module"], [r"FRIA|recognized identification area"]])
q("test", "What information does a standard Remote ID drone broadcast?", [R+"89.305"],
  [[r"serial number|session ID"], [r"control station"], [r"velocity"], [r"emergency"]])
q("test", "What does a Remote ID broadcast module transmit about location?", [R+"89.315"],
  [[r"take-?off location"]])
q("test", "If I use a Remote ID broadcast module, can I fly beyond visual line of sight?", [R+"89.115"],
  [[r"\bno\b|not|must (be able to )?see|see the"]])
q("test", "What should I do if my drone stops broadcasting Remote ID mid-flight?", [R+"89.110", R+"89.115"],
  [[r"land"], [r"as soon as practicable"]])
q("test", "Can I fly without Remote ID at all?", [R+"89.115"], [[r"FRIA|recognized identification area"]])
q("dev", "Who can apply for an FAA-recognized identification area?", [R+"89.205"],
  [[r"community-?based organi[sz]ation"], [r"education"]])
q("test", "How long does an FAA-recognized identification area last?", [R+"89.225"], [[r"48 (calendar )?months"]])
q("test", "How often must a Remote ID drone broadcast its message?", [R+"89.310", R+"89.320"],
  [[r"1 message per second|once (per|a) second|one message per second|at least 1"]])
q("test", "How accurate does Remote ID position reporting have to be?", [R+"89.310", R+"89.320"], [[r"100 (feet|ft)"]])
q("test", "Can ADS-B Out be used to meet Remote ID requirements?", [R+"89.125"], [[r"\bno\b|not|cannot|can't"]])
q("test", "Since when has Remote ID been required for drone operations?", [R+"89.105"], [[r"September 16, 2023"]])
q("test", "Can a Remote ID drone take off if its Remote ID isn't working?", [R+"89.310"], [[r"\bno\b|not|must not|cannot|can't"]])

# ---------- 49 USC 44809 recreational ----------
q("dev", "What test does a recreational drone flyer have to pass?", ["49 U.S.C. 44809(a)", "49 U.S.C. 44809(g)"],
  [[r"aeronautical knowledge and safety test|TRUST|safety test"]])
q("test", "How high can a recreational flyer fly in Class G airspace?", ["49 U.S.C. 44809(a)", "49 U.S.C. 44809(c)"],
  [[r"400 (feet|ft)"]])
q("test", "Does a recreational flyer need authorization to fly in Class B airspace?", ["49 U.S.C. 44809(a)"],
  [[r"authori[sz]ation|yes|must"]])
q("test", "Can a recreational flyer operate a drone of 55 pounds or more?", ["49 U.S.C. 44809(c)"],
  [[r"fixed site"], [r"community-?based organi[sz]ation"]])
q("test", "What is a community-based organization under the recreational drone law?", ["49 U.S.C. 44809(h)"],
  [[r"501\(c\)\(3\)|membership"]])

# ---------- My projects ----------
P = "project"
q("dev", "What false alarm rate does my drone-detector v3 have on drone-free photos?", ["drone-detector README"], [[r"4\.5\s*%"]], kind=P)
q("test", "How fast does the drone detector run as Core ML INT8 on the M5 Max?", ["drone-detector README"], [[r"222"]], kind=P)
q("test", "Why did drone-detector v1 have so many false alarms?", ["drone-detector README"],
  [[r"no images? (without|with no)|every image has a drone|without a drone|drone-free|no negatives"]], kind=P)
q("test", "What is the recall of drone-detector v3?", ["drone-detector README"], [[r"92\.8\s*%"]], kind=P)
q("test", "What dataset was the drone detector trained on and what is its license?", ["drone-detector README"],
  [[r"Seraphim"], [r"CC BY 4\.0"]], kind=P)
q("dev", "How much did tuning improve ID switches in the drone tracker?", ["drone-tracker README"], [[r"72"], [r"19"]], kind=P)
q("test", "What IDF1 does the shipped drone tracker get?", ["drone-tracker README"], [[r"71(\.0)?\s*%"]], kind=P)
q("test", "What are the known weaknesses of the drone tracker?", ["drone-tracker README"],
  [[r"63\s*%|recall"], [r"forest|field|terrain|above"]], kind=P)
q("test", "Did synthetic data help the drone detector?", ["drone-synth README"],
  [[r"21\.2\s*%|10\.9\s*%|false alarm"]], kind=P)
q("test", "What did the control run in drone-synth show?", ["drone-synth README"],
  [[r"stopped training too early|too early|cut short|more epochs|10 (more )?epochs"]], kind=P)
q("dev", "What drone recall does the acoustic detector v2 get on held-out data?", ["drone-audio README"], [[r"100(\.0)?\s*%"]], kind=P)
q("test", "What bug did the acoustic drone detector v1 have?", ["drone-audio README"], [[r"loud"]], kind=P)
q("test", "Which everyday sounds cause the most false alarms for the acoustic detector?", ["drone-audio README"],
  [[r"sea waves|waves"]], kind=P)
q("test", "How does the drone-audio project fuse microphone and camera detections?", ["drone-audio FUSION.md"],
  [[r"log-?odds"]], kind=P)
q("test", "What audio dataset does drone-audio use and under what license?", ["drone-audio README"],
  [[r"ARIS|ITU"], [r"CC BY 4\.0"]], kind=P)

# ---------- Not answerable from the sources (should abstain) ----------
N = []
def n(split, question):
    q(split, question, [], [], answerable=False, kind="unanswerable")
n("dev", "How much does it cost to register a drone with the FAA?")
n("test", "What is the maximum fine for flying a drone near a wildfire?")
n("test", "What are the drone rules in Canada?")
n("test", "Which DJI drones have built-in Remote ID?")
n("dev", "How much does it cost to take the Part 107 knowledge test?")
n("test", "How many drones did the FAA register in 2025?")
n("test", "What is the battery capacity of the drone used in the drone-tracker demo?")
n("test", "What accuracy does my drone-detector get on thermal infrared images?")
n("test", "Can I fly a drone in a national park?")
n("test", "What frequency does LAANC use to send authorizations?")

out = Path(__file__).with_name("questions.jsonl")
out.write_text("".join(json.dumps(x) + "\n" for x in Q))
from collections import Counter

print(len(Q), Counter(x["split"] for x in Q), Counter(x["kind"] for x in Q))
