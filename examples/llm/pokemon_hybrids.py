"""Resolve a matchup script against the four sets the agent can actually bring."""

import csv
from itertools import product
from pathlib import Path
import re

from examples.llm.pokemon_guide import HYBRID_ROWS
from examples.llm.pokemon_lineup import card_role, card_types
from examples.llm.pokemon_presets import preset_card, preset_move_names, species_id, speed_setup


# The two entries follow the CSV's A/B columns. Signals describe the opposing
# roster; an empty signal set is the default when the alternate does not fit.
MODES = {
    "HYB-01": (("COMP-01", None, {"trick_room", "offense"}), ("COMP-02", "tailwind", set())),
    "HYB-02": (("COMP-05", None, {"tailwind", "weather"}), ("COMP-01", None, {"priority_block"})),
    "HYB-03": (("COMP-02", "tailwind", set()), ("COMP-05", None, {"tailwind", "weather"})),
    "HYB-04": (("COMP-02", "tailwind", {"rain_sand"}), ("COMP-02", "tailwind", set())),
    "HYB-05": (("COMP-07", None, {"offense"}), ("COMP-01", None, {"unseen_fist", "haze"})),
    "HYB-06": (("COMP-09", None, {"special_offense"}), ("COMP-01", None, {"drop_punisher"})),
    "HYB-07": (("COMP-04", "trickroom", set()), ("COMP-08", "trickroom", {"psyspam_resist"})),
    "HYB-08": (("COMP-08", "trickroom", {"tailwind", "offense"}), ("COMP-01", None, {"trick_room", "stall"})),
    "HYB-09": (("COMP-02", "tailwind", set()), ("COMP-08", "trickroom", {"tailwind", "offense"})),
}
ROLES = {
    "tornadus": "tailwind", "hatterene": "trickroom", "cresselia": "trickroom",
    "incineroar": "fake_out_pivot", "rillaboom": "terrain_control",
    "urshifurapidstrike": "protect_breaker", "fluttermane": "special_attacker",
    "chiyu": "ruin_breaker", "chienpao": "physical_ruin", "dragonite": "priority_attacker",
    "torkoal": "sun_setter", "greattusk": "ground_attacker", "grimmsnarl": "dual_screens",
    "archaludon": "defense_scaler", "gholdengo": "special_attacker", "tinglu": "vessel_tank",
    "gyarados": "physical_intimidate", "amoonguss": "sleep_control",
    "indeedeef": "psychic_redirector", "ursaluna": "guts_ground",
}


def load_scripts():
    with Path(__file__).with_name("vgc_48_hybrid_bring4_scripts.csv").open(
        encoding="utf-8-sig", newline=""
    ) as source:
        for row in csv.DictReader(source):
            key = row["Hybrid_ID"]
            roster = set(map(species_id, row["Full_6_Roster"].split("|")))
            for column, text in row.items():
                if not column or not column.startswith("Bring_4_Mode_") or not text:
                    continue
                matchup, opening = text.split(" -> ", 1)
                parts = re.fullmatch(r"(.+) \(Leads\) \| (.+) \(Back\)", matchup)
                leads, reserves = (group.split(" + ") for group in parts.groups())
                mode = column.removeprefix("Bring_4_Mode_")[0]
                yield {
                    "id": key, "name": row["Hybrid_Name"], "mode": mode, "roster": roster,
                    "reference": leads + reserves, "opening": opening,
                    "rule": row["Strict_Execution_Rule"],
                }


SCRIPTS = tuple(load_scripts())


def capabilities(card):
    moves = set(map(species_id, card["moves"]))
    ability = species_id(str(card.get("ability") or ""))
    attacker, _, _, investment = card_role(card)
    physical = attacker and investment == "physical"
    special = attacker and investment == "special"
    checks = {
        "tailwind": "tailwind" in moves,
        "trickroom": "trickroom" in moves,
        "fake_out_pivot": "fakeout" in moves and bool(moves & {"partingshot", "uturn", "voltswitch"}),
        "terrain_control": ability == "grassysurge",
        "protect_breaker": ability == "unseenfist",
        "special_attacker": special,
        "ruin_breaker": ability == "beadsofruin" and special,
        "physical_ruin": ability == "swordofruin",
        "priority_attacker": physical and bool(moves & {"extremespeed", "grassyglide", "aquajet", "suckerpunch"}),
        "sun_setter": ability == "drought",
        "ground_attacker": physical and bool(moves & {"earthquake", "headlongrush", "highhorsepower", "stompingtantrum"}),
        "dual_screens": {"reflect", "lightscreen"} <= moves,
        "defense_scaler": "bodypress" in moves and (ability == "stamina" or "irondefense" in moves),
        "vessel_tank": ability == "vesselofruin",
        "physical_intimidate": ability == "intimidate" and physical,
        "sleep_control": bool(moves & {"spore", "sleeppowder"}),
        "psychic_redirector": ability == "psychicsurge" and "followme" in moves,
        "guts_ground": ability == "guts" and physical and bool(moves & {"earthquake", "headlongrush", "highhorsepower"}),
    }
    return {role for role, verified in checks.items() if verified}


def opponent_signals(cards):
    moves = {species_id(move) for card in cards for move in card["moves"]}
    abilities = {species_id(str(card.get("ability") or "")) for card in cards}
    attackers = [card_role(card) for card in cards]
    types = {kind.lower() for card in cards for kind in card_types(card)}
    rain_sand = bool(abilities & {"drizzle", "sandstream"})
    checks = {
        "trick_room": "trickroom" in moves,
        "tailwind": "tailwind" in moves,
        "offense": sum(role[0] for role in attackers) >= 3,
        "weather": rain_sand or bool(abilities & {"drought", "snowwarning"}),
        "rain_sand": rain_sand,
        "priority_block": bool(abilities & {"armortail", "psychicsurge", "queenlymajesty", "dazzling"}),
        "unseen_fist": "unseenfist" in abilities,
        "haze": "haze" in moves,
        "special_offense": sum(role[0] and role[3] == "special" for role in attackers) >= 2,
        "drop_punisher": bool(abilities & {"competitive", "defiant", "guarddog", "contrary"}),
        "psyspam_resist": bool(types & {"steel", "dark"}),
        "stall": bool(moves & {"recover", "painsplit", "recycle", "leechseed", "wish", "toxic"}),
    }
    return {signal for signal, present in checks.items() if present}


def draft_role_options(composition, owned, available, live_cards):
    """Expose available sets that can cover missing roles for the draft plan."""
    eligible = [script for script in SCRIPTS if MODES[script["id"]][script["mode"] == "B"][0] == composition
                and script["roster"] & owned]
    if not eligible:
        return {}
    template = max(eligible, key=lambda row: len(row["roster"] & owned))
    needed = {ROLES[species_id(name)] for name in template["reference"]}
    remaining = needed - set().union(*(capabilities(preset_card(name, live_cards)) for name in owned))
    candidates = [(card.get("species", name), capabilities(card))
                  for name in sorted(available) if (card := preset_card(name, live_cards))]
    return {role: options[:3] for role in sorted(remaining)
            if (options := [name for name, roles in candidates if role in roles])}


def select_hybrid(roster, opponents, live_cards, committed_comp=None):
    """Return one complete, verified mode. Partial signatures permit live substitutes."""
    ours = {name: preset_card(name, live_cards) for name in roster
            if len(preset_move_names(live_cards.get(species_id(name), {}))) == 4}
    if len(ours) < 4 or not opponents:
        return None
    roles = {name: capabilities(card) for name, card in ours.items()}
    signals = opponent_signals([preset_card(name, live_cards) for name in opponents])
    best, best_score = None, None
    names = set(map(species_id, roster))
    for script in SCRIPTS:
        key, mode = script["id"], script["mode"]
        comp, speed, target = MODES[key][mode == "B"]
        overlap = len(names & script["roster"])
        if overlap < 3 or (target and not target & signals) or (overlap == 3 and not target):
            continue
        if ((key, mode) == ("HYB-02", "A") and "priority_block" in signals
                or (key, mode) == ("HYB-05", "A") and signals & {"unseen_fist", "haze"}
                or (key, mode) == ("HYB-06", "A") and "drop_punisher" in signals
                or (key, mode) == ("HYB-07", "A") and "psyspam_resist" in signals):
            continue
        reference = script["reference"]
        required = [ROLES[species_id(name)] for name in reference]
        candidates = [[name for name in ours if role in roles[name]] for role in required]
        for ordered in product(*candidates):
            if len(set(ordered)) != 4:
                continue
            setup = set().union(*(speed_setup(ours[name]["moves"]) for name in ordered))
            if (speed and setup != {speed}) or len(setup) > 1:
                continue
            if key == "HYB-06" and mode == "A" and any("special_attacker" in roles[n] for n in ordered):
                continue
            exact = sum(species_id(name) == species_id(original) for name, original in zip(ordered, reference))
            score = (overlap, int(bool(target)), exact, comp == committed_comp)
            if best_score is not None and score <= best_score:
                continue
            best_score = score
            master = HYBRID_ROWS[key]
            best = {
                "id": key, "name": script["name"], "mode": mode, "composition": comp, "speed_plan": speed,
                "leads": list(ordered[:2]), "bring": list(ordered),
                "roles": dict(zip(ordered, required)), "opponent_signals": sorted(target & signals),
                "reference_opening": script["opening"], "execution_rule": script["rule"],
                "master_strategy": {"opening": master["Comp_Turn1_Protocol"][:400],
                                    "follow_up": master["Comp_Turn2_Plus_Loop"][:400],
                                    "mode_check": master["Conditional_Judgments_And_Exceptions"][:400]},
                "substitutes": {original: name for original, name in zip(reference, ordered)
                                if species_id(name) != species_id(original)},
            }
    return best
