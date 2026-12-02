"""Index the supplied VGC strategy guide by preset and composition ID."""
import csv
from pathlib import Path
import re

from examples.llm.pokemon_presets import trick_room_setters


def guide_id(name):
    return "".join(c for c in name.lower() if c.isalnum())


with Path(__file__).with_name("vgc_48_all_in_one_llm_guide.csv").open(encoding="utf-8-sig", newline="") as source:
    GUIDE = {}
    DRAFT_RULES = {}
    for row in csv.DictReader(source):
        if row["Record_Type"] == "POKEMON_PRESET_UNIFIED":
            GUIDE[guide_id(row["Pokemon"])] = row
        elif row["Record_Type"] == "DRAFT_FUNDAMENTAL_RULE":
            DRAFT_RULES[row["Pokemon"]] = row

COMP_IDS = {name: set(re.findall(r"COMP-\d+", row["Recommended_Comp_IDs"])) for name, row in GUIDE.items()}
FIELDS = {
    "battle": ("Archetype_Role", "Main_Job"),
    "draft": ("Archetype_Role", "Draft_Priority_And_Synergy", "Primary_Archetypes", "Recommended_Comp_IDs"),
    "preview": ("Archetype_Role", "Main_Job", "Ideal_Partners", "Conditional_Judgments_And_Exceptions"),
}
ACTIVE_FIELDS = ("Best_Clicks", "Strong_Against", "Weak_Against_Forces_Out",
                 "Conditional_Judgments_And_Exceptions", "Micro_Strats_And_Edge_Cases")
DENIAL_CORES = [
    ({"pelipper", "archaludon"}, {"ironbundle", "thundurus"}),
    ({"indeedeef", "hatterene"}, {"rillaboom", "gholdengo"}),
    ({"chienpao", "dragonite"}, {"incineroar", "ironhands", "sableye"}),
    ({"kingambit", "tyranitar"}, {"urshifurapidstrike", "greattusk", "ironhands", "sneasler"}),
]


TRICK_ROOM_COMPS = {"COMP-04", "COMP-08"}


def speed_compatible_comp(comp, mode):
    return not (mode == "tailwind" and comp in TRICK_ROOM_COMPS or mode == "trickroom" and comp == "COMP-02")


def guide_context(names, phase, *, active=()):
    return {GUIDE[name]["Pokemon"]: {
                key: GUIDE[name][key][:420]
                for key in FIELDS[phase] + (ACTIVE_FIELDS if phase == "battle" and name in active else ())
            }
            for name in sorted(set(names)) if name in GUIDE}


def draft_rule_context(owned, available, opponent, *, preview=False):
    if preview:
        ids = ["DRAFT-08"]
    else:
        ids = ["DRAFT-01" if len(owned) < 2 else "DRAFT-02" if len(owned) < 4 else "DRAFT-03"]
        if opponent & {"pelipper", "indeedeef", "torkoal", "chienpao", "grimmsnarl"}:
            ids.append("DRAFT-04")
        if available - GUIDE.keys():
            ids.append("DRAFT-05")
        if len(owned) >= 3:
            ids.append("DRAFT-07")
    context = [{
        "id": key, "name": row["Archetype_Role"],
        "priority": row["Draft_Priority_And_Synergy"],
        "check": row["Conditional_Judgments_And_Exceptions"],
        "avoid": row["Draft_Trap_To_Avoid"],
    } for key in ids if (row := DRAFT_RULES.get(key))]
    if "DRAFT-06" in DRAFT_RULES:
        context.append({
            "id": "DRAFT-06",
            "priority": DRAFT_RULES["DRAFT-06"]["Best_Clicks"],
        })
    return context


def _indexed_notes(column, prefix):
    # These global notes are repeated on every Pokémon row. Index them once.
    text = next(row[column] for row in GUIDE.values() if row.get(column))
    matches = re.split(rf"(?:^| \| )\[({prefix}-\d+) ([^\]]+)\]: ", text)
    return {key: (title, body) for key, title, body in zip(matches[1::3], matches[2::3], matches[3::3])}


HYBRID_NOTES = _indexed_notes("Hybrid_Combinations_Guide", "HYB")
EDGE_NOTES = _indexed_notes("Global_Edge_Cases_And_Mechanics", "EDGE")


def hybrid_draft_advice(comp, names):
    """Summarize one draft option. Team preview still selects a single verified mode."""
    candidates = [(key, title, text) for key, (title, text) in HYBRID_NOTES.items()
                  if comp and comp in title]
    if not candidates:
        return {}
    key, title, text = max(candidates, key=lambda entry: sum(
        guide_id(GUIDE[name]["Pokemon"]) in guide_id(entry[2].split(" -> ", 1)[0])
        for name in names if name in GUIDE
    ))
    return {"id": key, "name": title, "reference": text[:570]}


# Match notes to live facts. Correct or qualify examples that rely on a
# specific set, a particular speed build, or another unstated assumption.
EDGE_TRIGGERS = {
    "EDGE-01": {"kingambit", "defiant", "supremeoverlord"},
    "EDGE-02": {"facade", "guts", "eruption"},
    "EDGE-03": {"chiyu", "chienpao", "tinglu", "wochien", "beadsofruin", "swordofruin", "vesselofruin", "tabletsofruin"},
    "EDGE-04": {"psychicterrain", "armortail", "prankster", "goodasgold", "magicbounce"},
    "EDGE-05": {"surgingstrikes", "urshifurapidstrike"},
    "EDGE-06": {"drizzle", "drought", "sandstream", "snowwarning", "psychicsurge", "grassysurge", "electricsurge", "mistysurge"},
    "EDGE-07": {"glaiverush", "makeitrain", "dracometeor", "overheat", "headlongrush", "closecombat"},
    "EDGE-08": {"wideguard", "earthquake", "bulldoze", "grassyterrain", "rockslide", "heatwave"},
    "EDGE-09": {"regenerator", "partingshot", "slowpivot"},
    "EDGE-10": {"tailwind", "trickroom"},
}
EDGE_QUALIFICATIONS = {
    "EDGE-02": "If the attacker has Guts, burn enables its boost and doubles Facade power. Confirm Flame Orb and protect only when it buys a safe activation turn. Compare Eruption's current HP-scaled power with available Fire moves and their targets.",
    "EDGE-04": "Psychic Terrain blocks opposing priority aimed at grounded targets. Armor Tail protects its side against opposing priority moves that target it. Check Dark immunity to opposing Prankster status, Good as Gold against incoming status, and Magic Bounce for reflectable moves. Side effects can already be active.",
    "EDGE-05": "When Unseen Fist applies, contact can bypass Protect. Surging Strikes lands three critical hits, so check contact damage and Stamina on each hit. Compare with a listed single-hit attack or pivot if the contact cost risks a KO.",
    "EDGE-06": "Simultaneous entry effects resolve in Speed order, so the later setter can replace the first field effect. Use estimated live Speed, field state, and known items. A healthy setter in reserve may be able to restore weather or terrain.",
    "EDGE-08": "Check the number of targets for the spread modifier, Wide Guard for spread protection, and Grassy Terrain's reduction to Earthquake or Bulldoze against grounded targets. Include friendly fire before committing.",
    "EDGE-09": "A confirmed Regenerator user heals on switching out. Pivot if its reserve can enter safely. Slow Parting Shot or U-turn can bring in a frail attacker after opposing actions if the pivot survives.",
    "EDGE-10": "Use the live Speed table. Trick Room reverses Speed within a priority bracket. Weather, Tailwind, items, status, stat changes, and actual investment can change the ordering.",
}


def battle_edge_context(active, moves, field=()):
    facts = set(moves) | set(field)
    for mon in active:
        if mon:
            facts.update(guide_id(str(mon.get(key) or "")) for key in ("species", "ability"))
    return {key: {"name": title, "guidance": EDGE_QUALIFICATIONS.get(key, body)}
            for key, (title, body) in EDGE_NOTES.items() if facts & EDGE_TRIGGERS.get(key, ())}


with Path(__file__).with_name("vgc_48_team_compositions_master-v3.csv").open(encoding="utf-8-sig", newline="") as source:
    COMPOSITIONS = {row["Comp_ID"]: row for row in csv.DictReader(source)}

UNIFIED_COMPS = {row["Primary_Comp_ID"]: row for row in GUIDE.values()}
COMPOSITION_FIELDS = {
    "Archetype_Name": "Primary_Comp_Name", "Playstyle_Identity": "Comp_Playstyle_Identity",
    "Core_4_Must_Draft": "Comp_Core_4", "Flex_2_Options": "Comp_Flex_2",
    "Turn1_Execution_Protocol": "Comp_Turn1_Protocol", "Turn2_To_Endgame_Loop": "Comp_Turn2_Plus_Loop",
    "Mandatory_Move_Priorities_And_DoNotClick": "Comp_Do_And_DoNot_Click", "Lead_Pair_Scripts": "Comp_Lead_Pair_Scripts",
    "Worst_Matchups_Vulnerable_To": "Comp_Worst_Matchups", "How_To_Play_Hard_Matchups": "Comp_Hard_Matchup_Plan",
    "Draft_Pivot_If_Key_Piece_Sniped": "Comp_Draft_Pivot", "Top_Counter_Pokemon_Against_This": "Top_Counter_Pokemon",
    "Draft_Counter_Priority_Order": "Draft_Counter_Priority_Order",
}
for comp, row in UNIFIED_COMPS.items():
    COMPOSITIONS[comp].update({legacy: row[new] for legacy, new in COMPOSITION_FIELDS.items() if row.get(new)})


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


def composition_context(ids, names, phase="battle", *, turn=None):
    fields = {
        "draft": ("Core_4_Must_Draft", "Flex_2_Options", "Draft_Pivot_If_Key_Piece_Sniped", "Draft_Counter_Priority_Order"),
        "preview": ("Playstyle_Identity", "Lead_Pair_Scripts", "How_To_Play_Hard_Matchups", "Worst_Matchups_Vulnerable_To"),
        "battle": ("Playstyle_Identity", "Turn1_Execution_Protocol", "Turn2_To_Endgame_Loop",
                   "Mandatory_Move_Priorities_And_DoNotClick", "How_To_Play_Hard_Matchups"),
    }[phase]
    plans = []
    for comp in ids:
        if comp not in COMPOSITIONS:
            continue
        row = COMPOSITIONS[comp]
        guide = UNIFIED_COMPS.get(comp, {})
        plan = {"id": comp, "name": row["Archetype_Name"],
                "available_members": [GUIDE[name]["Pokemon"] for name in sorted(names & (CORES[comp] | FLEX[comp]))],
                **{key: row[key] for key in fields}}
        if phase == "draft":
            extras = ("Comp_Full_6_Blueprint", "Counter_Comps_To_Target", "Key_Counter_Mechanics", "Draft_Trap_To_Avoid")
        elif phase == "preview":
            extras = ("Comp_Best_Matchups", "Primary_Opener_Leads", "Primary_Opener_Back_2",
                      "Primary_Opener_Good_Vs", "Primary_Opener_Bad_Vs")
        else:
            extras = ()
            if turn is not None and guide:
                stage = ("Phase_Early_Turns_1_2" if turn <= 2 else
                         "Phase_Mid_Turns_3_5" if turn <= 5 else "Phase_Late_Turns_6_Plus")
                plan["phase_plan"] = {
                    "mode_lock": guide["Phase_Mode_Lock_Rule"],
                    "current_phase": stage,
                    "goal": guide[stage],
                    "when_ahead": guide["Phase_When_Ahead"],
                    "when_behind": guide["Phase_When_Behind"],
                }
        plan.update({key: guide[key][:420] for key in extras if guide.get(key)})
        plans.append(plan)
    return plans
