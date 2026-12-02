"""Index the supplied VGC strategy guide by preset and composition ID."""
import csv
from pathlib import Path
import re

from examples.llm.pokemon_presets import trick_room_setters


def guide_id(name):
    return "".join(c for c in name.lower() if c.isalnum())


with Path(__file__).with_name("vgc_48_roster_battle_draft_guide-v2.csv").open(encoding="utf-8-sig", newline="") as source:
    GUIDE = {guide_id(row["Pokemon"]): row for row in csv.DictReader(source)}

COMP_IDS = {name: set(re.findall(r"COMP-\d+", row["Recommended_Comp_IDs"])) for name, row in GUIDE.items()}
FIELDS = {
    "battle": ("Archetype_Role", "Main_Job", "Best_Clicks", "Strong_Against", "Weak_Against_Forces_Out",
               "Conditional_Judgments_And_Exceptions"),
    "draft": ("Archetype_Role", "Draft_Priority_And_Synergy", "Recommended_Comp_IDs"),
    "preview": ("Archetype_Role", "Main_Job", "Ideal_Partners"),
}
DENIAL_CORES = [
    ({"pelipper", "archaludon"}, {"ironbundle", "thundurus"}),
    ({"indeedeef", "hatterene"}, {"rillaboom", "gholdengo"}),
    ({"chienpao", "dragonite"}, {"incineroar", "ironhands", "sableye"}),
    ({"kingambit", "tyranitar"}, {"urshifurapidstrike", "greattusk", "ironhands", "sneasler"}),
]


TRICK_ROOM_COMPS = {"COMP-04", "COMP-08"}


def speed_compatible_comp(comp, mode):
    return not (mode == "tailwind" and comp in TRICK_ROOM_COMPS or mode == "trickroom" and comp == "COMP-02")


def guide_context(names, phase):
    return {GUIDE[name]["Pokemon"]: {key: GUIDE[name][key][:420] for key in FIELDS[phase]}
            for name in sorted(set(names)) if name in GUIDE}



with Path(__file__).with_name("vgc_48_team_compositions_master-v3.csv").open(encoding="utf-8-sig", newline="") as source:
    COMPOSITIONS = {row["Comp_ID"]: row for row in csv.DictReader(source)}


def members(text):
    return {guide_id(name) for name in text.split(",")} & GUIDE.keys()


CORES = {key: members(row["Core_4_Must_Draft"]) for key, row in COMPOSITIONS.items()}
FLEX = {key: members(row["Flex_2_Options"]) for key, row in COMPOSITIONS.items()}


COUNTERS = {key: members(row["Top_Counter_Pokemon_Against_This"]) for key, row in COMPOSITIONS.items()}


def counter_situation(comp, pool, owned, opponent):
    """Distinguish scarce counters from counters already secured by either side."""
    counters = COUNTERS.get(comp, set())
    visible = counters & pool
    enemy = visible & opponent
    contestable = visible - owned - opponent
    if enemy:
        band = "opponent_has_counter"
    elif contestable:
        band = "contested" if len(contestable) > 1 else "one_available"
    else:
        band = "all_denied" if visible else "absent_from_pool"
    return {"band": band, "opponent": sorted(enemy), "available": sorted(contestable),
            "owned": sorted(visible & owned)}


REQUIRED_MEMBERS = {
    "COMP-02": {"tornadus"},
    "COMP-03": {"pelipper", "archaludon"},
    "COMP-04": {"indeedeef", "hatterene"},
    "COMP-06": {"torkoal"},
    "COMP-07": {"grimmsnarl"},
    "COMP-08": {"ursaluna"},
    "COMP-09": {"tinglu"},
    "COMP-10": {"wochien"},
    "COMP-12": {"tyranitar"},
}


def can_field_comp(comp, team, cards=None, *, speed_mode=None):
    return (comp in CORES and len(team & CORES[comp]) >= 2
            and REQUIRED_MEMBERS.get(comp, set()) <= team
            and (comp not in TRICK_ROOM_COMPS or bool(trick_room_setters(team, cards)))
            and speed_compatible_comp(comp, speed_mode))


def execution_comp(team, cards=None, *, speed_mode=None):
    """Prefer a core that the current roster can actually field."""
    eligible = [key for key in COMPOSITIONS if can_field_comp(key, team, cards, speed_mode=speed_mode)]
    return max(eligible, key=lambda key: (len(team & CORES[key]), len(team & FLEX[key])), default=None)


def viable_comps(owned, remaining, cards=None, *, speed_mode=None, limit=2):
    reachable = owned | remaining
    viable = []
    for comp, core in CORES.items():
        required = owned | REQUIRED_MEMBERS.get(comp, set())
        missing_core = max(0, 2 - len(core & required))
        if (core & owned and len(required) + missing_core <= 6
                and (len(core & reachable) >= 3 or can_field_comp(comp, owned, cards, speed_mode=speed_mode))
                and can_field_comp(comp, reachable, cards, speed_mode=speed_mode)):
            viable.append(comp)
    return sorted(viable, key=lambda comp: (-len(CORES[comp] & owned), -len(FLEX[comp] & owned),
                                            -len(CORES[comp] & reachable)))[:limit]


def scripted_leads(comp):
    row = COMPOSITIONS.get(comp, {})
    for script in row.get("Lead_Pair_Scripts", "").split(";"):
        match = re.match(r"Lead (.+?) \+ (.+?)(?: \(.*|$)", script.strip())
        if match:
            for first in match[1].split("/"):
                for second in match[2].split("/"):
                    yield {guide_id(first), guide_id(second)}


def composition_context(ids, names, phase="battle"):
    fields = {
        "draft": ("Core_4_Must_Draft", "Flex_2_Options", "Draft_Pivot_If_Key_Piece_Sniped", "Draft_Counter_Priority_Order"),
        "preview": ("Playstyle_Identity", "Lead_Pair_Scripts", "How_To_Play_Hard_Matchups", "Worst_Matchups_Vulnerable_To"),
        "battle": ("Playstyle_Identity", "Turn1_Execution_Protocol", "Turn2_To_Endgame_Loop",
                   "Mandatory_Move_Priorities_And_DoNotClick", "How_To_Play_Hard_Matchups"),
    }[phase]
    return [{"id": comp, "name": COMPOSITIONS[comp]["Archetype_Name"],
             "available_members": [GUIDE[name]["Pokemon"] for name in sorted(names & (CORES[comp] | FLEX[comp]))],
             **{key: COMPOSITIONS[comp][key] for key in fields}}
            for comp in ids if comp in COMPOSITIONS]
