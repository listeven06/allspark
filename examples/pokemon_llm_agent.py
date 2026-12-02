"""Run the starter with the strategy in pokemon_strategy.md."""

from dataclasses import replace
from functools import partial
from itertools import product
import os
from pathlib import Path

from dotenv import load_dotenv

from examples.llm import pokemon
from examples.llm.pokemon_turn_outcomes import CONTROL_MOVES, PROTECT_MOVES, hp_band
from examples.llm.pokemon_projection import acts_first, combatant, prepare_projection
from examples.llm.base import InvalidChoice, object_schema
from examples.llm.pokemon_lineup import DRAFT_DATA, PracticeLineup, card_role, card_types, draft_attacks, draft_rosters, fixed_presets
from examples.llm.pokemon_guide import battle_edge_context, composition_context, execution_comp, guide_context
from examples.llm.pokemon_items import ITEM_EFFECTS
from examples.llm.pokemon_learning import BOOST_STAT, completed_records, matchup_key, train_battle_policy
from examples.llm.pokemon_presets import SPEED_SETUP, fits_speed_plan, preset_card, preset_move_names, speed_plan
from examples.llm.pokemon_replay_priors import inferred_replies, load_replay_priors, replay_context
from examples.llm.pokemon_search import CHOICE_ITEMS, REPLAY_REPLIES, battle_search, move_priority, retarget_immunity
from examples.llm.pokemon_matchups import (
    TYPE_MATCHUPS,
    TERRAINS,
    STATUS_MOVES,
    EXPOSURE_MOVES,
    ally_hit_multiplier,
    speed_estimate,
    friendly_fire_cost,
    incoming_type_pressure,
    move_facts,
    positive_priority,
    priority_blocked,
    ranked_attack_pairs,
    recent_immunities,
    risky_move_cost,
    speed_control_changes,
    stage_multiplier,
    status_blocked,
    status_target_facts,
)
from examples.llm.providers import LLMProvider, OpenAIProvider, provider_from_env
from examples.llm_agent import LLMAgent
from examples.pokemon_replay import RecordingPokemonAgent


TARGET_POSITIONS = {
    1: "Opponent A",
    2: "Opponent B",
    -1: "Your slot 0",
    -2: "Your slot 1",
    0: "No selected target",
}
ALLY_HEALING_ATTACKS = {"pollenpuff"}
DISRUPTION = {"taunt", "encore"}
FOE_STATUS_MOVES = STATUS_MOVES | DISRUPTION | {"leechseed", "partingshot"}
SETUP_CONDITIONS = {"tailwind", "reflect", "lightscreen", "auroraveil"}
PAIRED_SPECIES = ("dondozo", "tatsugiri")
PROTECTION_MOVES = {
    "protect", "detect", "endure", "banefulbunker", "burningbulwark",
    "kingsshield", "obstruct", "silktrap", "spikyshield",
}
COMBAT_STATS = {"atk", "def", "spa", "spd", "spe", "accuracy", "evasion"}
SELF_DROPS = {
    "makeitrain": {"spa": -1},
    "overheat": {"spa": -2},
    "dracometeor": {"spa": -2},
    "leafstorm": {"spa": -2},
    "psychoboost": {"spa": -2},
    "fleurcannon": {"spa": -2},
    "closecombat": {"def": -1, "spd": -1},
    "superpower": {"atk": -1, "def": -1},
    "headlongrush": {"def": -1, "spd": -1},
    "vcreate": {"def": -1, "spd": -1, "spe": -1},
    "hammerarm": {"spe": -1},
    "icehammer": {"spe": -1},
    "scaleshot": {"def": -1},
}


def _species_id(name):
    return "".join(c for c in name.lower() if c.isalnum())


def paired_draft_actions(state, agent_id=None, *, seat_position=None, live_cards=None):
    """Preserve known draft synergies when the live pool offers a choice."""
    observation = state.raw.get("observation")
    cards = observation.get("available_cards") if isinstance(observation, dict) else None
    if not isinstance(cards, list):
        return state.legal_actions
    roster, _, _ = draft_rosters(observation, seat_position, agent_id)
    if isinstance(observation.get("your_roster"), list):
        roster = observation["your_roster"]
    owned = []
    for entry in roster if isinstance(roster, list) else ():
        species = entry.get("species") if isinstance(entry, dict) else entry
        if isinstance(species, str):
            owned.append(_species_id(species))
    combo_ids = {
        f"draft_pick:{card['card_id']}"
        for card in cards
        if isinstance(card, dict) and isinstance(card.get("species"), str)
        and "card_id" in card
        and any(
            _species_id(card["species"]).startswith(species)
            and not any(owned_species.startswith(partner) for owned_species in owned)
            for species, partner in (PAIRED_SPECIES, PAIRED_SPECIES[::-1])
        )
    }
    alternatives = [action for action in state.legal_actions if action.action_id not in combo_ids] or state.legal_actions
    mode = speed_plan(owned, live_cards)
    if mode is None:
        return alternatives
    conflicting = set()
    for card in cards:
        if isinstance(card, dict) and card.get("card_id") and isinstance(card.get("species"), str):
            moves = preset_move_names(card) or preset_card(card["species"], live_cards)["moves"]
            if not fits_speed_plan(card["species"], moves, mode):
                conflicting.add(f"draft_pick:{card['card_id']}")
    return [action for action in alternatives if action.action_id not in conflicting] or alternatives


def _condition_ids(conditions):
    if not isinstance(conditions, (dict, list, tuple)):
        return set()
    return {_species_id(condition.removeprefix("move: ")) for condition in conditions if isinstance(condition, str)}


def _switch_facts(option, active, foes, *, gravity=False):
    if option.get("type") != "switch":
        return {}
    matchup = []
    for foe in foes:
        if not isinstance(foe, dict) or foe.get("fainted"):
            continue
        types = [foe.get("tera_type")] if foe.get("is_terastallized") else foe.get("types")
        if not isinstance(types, (list, tuple)):
            continue
        for attack_type in types:
            if not isinstance(attack_type, str):
                continue
            attack_type = attack_type.lower()
            incoming = ally_hit_multiplier("", attack_type, option, gravity=gravity, attacker=foe)
            current = ally_hit_multiplier("", attack_type, active or {}, gravity=gravity, attacker=foe)
            if incoming is not None:
                matchup.append({
                    "foe": foe.get("species"), "attack_type": attack_type,
                    "into_reserve": incoming, "into_active": current,
                })
    return {"incoming_foe_type_matchups": matchup} if matchup else {}


def _active_history(state):
    observation = state.raw.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("protocol_log"), list):
        return None, {}, {}, set(), {}, {}, set()
    entries = {}
    protection = {}
    fields = set()
    side_conditions = {}
    boosts = {}
    glaive_exposed = set()
    turn = None
    for line in observation["protocol_log"]:
        if not isinstance(line, str):
            continue
        event = line.split("|")
        if event[1:2] == ["start"]:
            turn = 0
        if len(event) >= 3 and event[1] == "turn" and event[2].isdigit():
            turn = int(event[2])
        if len(event) >= 4 and event[1] in {"switch", "drag"}:
            position = event[2].split(":", 1)[0]
            species = _species_id(event[3].split(",", 1)[0])
            entries[position] = (species, turn)
            protection.pop(position, None)
            boosts.pop(position, None)
            glaive_exposed.discard(position)
        if len(event) >= 3 and event[1] in {"move", "faint"}:
            glaive_exposed.discard(event[2].split(":", 1)[0])
        if len(event) >= 4 and event[1] == "-singlemove" and _species_id(event[3]) == "glaiverush":
            glaive_exposed.add(event[2].split(":", 1)[0])
        if len(event) >= 3 and event[1] == "faint":
            boosts.pop(event[2].split(":", 1)[0], None)
        if len(event) >= 3 and event[1] in {"-sidestart", "-sideend"}:
            side = event[2].split(":", 1)[0]
            effect = _species_id(event[3].removeprefix("move: ")) if len(event) >= 4 else ""
            side_conditions.setdefault(side, {})[effect] = event[1] == "-sidestart"
        if event[1:2] == ["-clearallboost"]:
            boosts.clear()
        if len(event) >= 3 and event[1] in {"-clearboost", "-clearnegativeboost", "-clearpositiveboost"}:
            position = event[2].split(":", 1)[0]
            retained = {
                stat: stage for stat, stage in boosts.get(position, {}).items()
                if (event[1] == "-clearnegativeboost" and stage > 0)
                or (event[1] == "-clearpositiveboost" and stage < 0)
            }
            boosts[position] = retained
        if len(event) >= 3 and event[1] == "-invertboost":
            position = event[2].split(":", 1)[0]
            boosts[position] = {stat: -stage for stat, stage in boosts.get(position, {}).items()}
        if len(event) >= 5 and event[1] in {"-boost", "-unboost", "-setboost"} and event[3] in COMBAT_STATS and event[4].lstrip("-").isdigit():
            position = event[2].split(":", 1)[0]
            stages = boosts.setdefault(position, {})
            stat = event[3]
            amount = int(event[4])
            previous = stages.get(stat, 0)
            stage = amount if event[1] == "-setboost" else previous + (amount if event[1] == "-boost" else -amount)
            stages[stat] = max(-6, min(6, stage))
        if len(event) >= 3 and event[1] in {"-fieldstart", "-fieldend"}:
            effect = _species_id(event[2].removeprefix("move: "))
            if event[1] == "-fieldstart":
                if effect in TERRAINS:
                    fields.difference_update(TERRAINS)
                fields.add(effect)
            else:
                fields.discard(effect)
        if len(event) >= 4 and event[1] == "-singleturn" and turn is not None:
            move = _species_id(event[3].removeprefix("move: "))
            if move in PROTECTION_MOVES - {"endure"}:
                position = event[2].split(":", 1)[0]
                previous, count = protection.get(position, (None, 0))
                protection[position] = (turn, count + 1 if previous == turn - 1 else 1)
    if turn is None or observation.get("turn") not in (None, turn):
        return None, {}, {}, set(), {}, {}, set()
    return turn, entries, protection, fields, side_conditions, boosts, glaive_exposed


def _current_stages(pokemon, logged):
    observed = pokemon.get("boosts")
    if not isinstance(observed, dict):
        observed = logged
    return {
        stat: stage for stat, stage in observed.items()
        if stat in COMBAT_STATS and type(stage) is int and -6 <= stage <= 6 and stage
    }


def _leftovers_recovery(mon, item):
    hp = mon.get("current_hp_fraction")
    if (mon.get("fainted") or not isinstance(hp, (int, float)) or not 0 < hp < 1
            or _species_id(str(item or "")) != "leftovers"
            or _species_id(str(mon.get("ability") or "")) == "klutz"):
        return 0
    max_hp = (mon.get("stats") or {}).get("hp")
    heal = max(1, max_hp // 16) / max_hp if isinstance(max_hp, int) and max_hp > 0 else 1 / 16
    return min(1 - hp, heal)


def numbered_doubles_choice(action, state, *, matchup_facts=True, seat_position=None, cards=None, battle_policy=None,
                            audit=None, project_replies=True, battle_lookahead=False, replay_priors=None,
                            team=(), opponent_roster=(), committed_speed=None, committed_composition=None,
                            hybrid_plan=None):
    choice = pokemon.doubles_choice(action, state)
    slots = []
    answers = {}
    forced_target_slots = []
    turn, entries, protection, logged_fields, logged_sides, logged_boosts, glaive_exposed = _active_history(state)
    observation = state.raw.get("observation")
    observation = observation if isinstance(observation, dict) else {}
    current_turn = observation.get("turn", turn)
    if seat_position is None:
        seat_position = state.raw.get("your_position", observation.get("your_position"))
    _, revealed_opponent, _ = draft_rosters(observation, seat_position)
    revealed_opponent_names = {_species_id(mon["species"] if isinstance(mon, dict) else mon)
                               for mon in revealed_opponent
                               if isinstance(mon, str) or isinstance(mon, dict) and isinstance(mon.get("species"), str)}
    opponent_roster = set(opponent_roster) | revealed_opponent_names
    own_side = f"p{seat_position + 1}" if seat_position in (0, 1) else None
    if own_side is None:
        matching_sides = {
            side
            for slot in choice.prompt["slots"]
            for side in ("p1", "p2")
            if (slot.get("active") or {}).get("species")
            and entries.get(side + "ab"[slot["slot"]], (None, None))[0]
            == _species_id(slot["active"]["species"])
        }
        if len(matching_sides) == 1:
            own_side = matching_sides.pop()
    foes = observation.get("opponent_active_pokemon")
    foes = foes if isinstance(foes, list) else []
    cards = cards if cards is not None else {}
    committed_speed = committed_speed or speed_plan(team, cards)
    hybrid_plan = hybrid_plan or {}
    strict_speed = hybrid_plan.get("id") == "HYB-09"
    use_team_sheet = getattr(cards, "use_team_sheet", True)
    if battle_lookahead and use_team_sheet:
        active_names = {_species_id(mon["species"]) for mon in [*foes, *(slot.get("active") for slot in choice.prompt["slots"])]
                        if mon and isinstance(mon.get("species"), str)}
        visible = active_names | opponent_roster | {_species_id(name) for name in team}
        cards = {**cards, **{name: card for name in visible if (card := preset_card(name, cards)).get("species")}}
    opponent_side = {"p1": "p2", "p2": "p1"}.get(own_side)
    shown_moves = {}
    occupants = {}
    last_moves = {}
    last_move_turns = {}
    speed_setup_started = {}
    log_turn = None
    observed_moves = []
    volatiles = {}
    item_overrides = {}
    paradox_speed = set()
    defeated_opponents = set()
    seen_opponents = set()
    for line in observation.get("protocol_log") or ():
        event = line.split("|") if isinstance(line, str) else []
        if len(event) < 3:
            continue
        if event[1] == "turn" and event[2].isdigit():
            log_turn = int(event[2])
        position = event[2].split(":", 1)[0]
        if event[1] == "faint" and position[:2] == opponent_side and position in occupants:
            defeated_opponents.add(occupants[position])
        if len(event) < 4:
            continue
        if event[1] in {"switch", "drag", "replace"}:
            occupants[position] = _species_id(event[3].split(",", 1)[0])
            if position[:2] == opponent_side:
                seen_opponents.add(occupants[position])
            last_moves.pop(position, None)
            last_move_turns.pop(position, None)
            volatiles.pop(position, None)
            paradox_speed.discard(position)
        elif event[1] in {"-item", "-enditem"} and position in occupants:
            item_overrides[(position[:2], occupants[position])] = event[3] if event[1] == "-item" else ""
        elif (event[1] == "-heal" and "[from] item: Leftovers" in event[4:] and position in occupants):
            item_overrides[(position[:2], occupants[position])] = "Leftovers"
        elif event[1] in {"-start", "-end"}:
            effect = _species_id(event[3].removeprefix("move: "))
            if effect in {"protosynthesisspe", "quarkdrivespe"}:
                (paradox_speed.add if event[1] == "-start" else paradox_speed.discard)(position)
            if effect in DISRUPTION:
                if event[1] == "-start":
                    volatiles.setdefault(position, {})[effect] = last_moves.get(position)
                else:
                    volatiles.get(position, {}).pop(effect, None)
        elif event[1] == "move":
            last_moves[position] = _species_id(event[3])
            last_move_turns[position] = log_turn
            if position[:2] == opponent_side and position in occupants:
                shown_moves.setdefault(occupants[position], set()).add(last_moves[position])
                observed_moves.append((occupants[position], last_moves[position]))
        elif event[1] == "-sidestart" and event[3] == "move: Tailwind":
            speed_setup_started[position, "tailwind"] = log_turn
        elif event[1] == "-fieldstart" and event[2] == "move: Trick Room":
            speed_setup_started["field", "trickroom"] = log_turn
    threats = []
    threat_evidence = {}
    for foe in foes:
        if not isinstance(foe, dict) or foe.get("fainted"):
            continue
        species = _species_id(foe.get("species") or "")
        card = cards.get(species, {})
        attacks = {name: attack["category"] for name, attack in draft_attacks(card)}
        for name in shown_moves.get(species, ()):
            if name in DRAFT_DATA["moves"]:
                attacks[name] = DRAFT_DATA["moves"][name]["category"]
        categories = set(attacks.values())
        investment = card_role(card)[3]
        assigned = sorted(categories) if project_replies or investment not in categories else [investment]
        source = "revealed_moves"
        if not assigned and not card.get("moves"):
            assigned = DRAFT_DATA["observed_preset_categories"].get(species, [])
            source = "historical_preset" if assigned else "unknown"
        threats.extend(assigned)
        threat_evidence[species] = {"source": source, "categories": assigned, "attacks": attacks}
    if opponent_side:
        foes = [
            {**foe, "stat_stages": _current_stages(foe, logged_boosts.get(opponent_side + letter, {}))}
            if isinstance(foe, dict) else foe
            for letter, foe in zip("ab", foes)
        ]
    if project_replies and matchup_facts:
        def revealed_combatant(mon, side, position):
            species = _species_id(mon.get("species") or "")
            if (side, species) in item_overrides:
                mon = {**mon, "item": item_overrides[side, species]}
            return combatant({**mon, "speed_boosted_by_paradox": position in paradox_speed
                              or mon.get("speed_boosted_by_paradox")}, cards)

        foes = [revealed_combatant(foe, opponent_side, (opponent_side or "") + "ab"[i]) if foe else foe
                for i, foe in enumerate(foes)]
        for letter, foe in zip("ab", foes):
            if foe:
                entered = entries.get((opponent_side or "") + letter, (None, None))[1]
                foe["fresh_entry"] = current_turn == 1 or (
                    turn is not None and entered is not None and 0 <= turn - entered <= 1
                )
        for slot in choice.prompt["slots"]:
            if slot.get("active"):
                slot["active"] = revealed_combatant(slot["active"], own_side, (own_side or "") + "ab"[slot["slot"]])
    wide_guard = "wideguard" in _condition_ids(observation.get("opponent_side_conditions"))
    active_setup = SETUP_CONDITIONS & _condition_ids(observation.get("side_conditions"))
    active_setup |= SETUP_CONDITIONS & _condition_ids(observation.get("your_side_conditions"))
    if own_side:
        active_setup |= {effect for effect, active in logged_sides.get(own_side, {}).items() if active}
    field = observation.get("field_conditions")
    field_conditions = _condition_ids(field) if isinstance(field, (dict, list, tuple)) else logged_fields
    terrain_name = observation.get("terrain")
    terrain_id = _species_id(terrain_name) if isinstance(terrain_name, str) else None
    terrain = terrain_id if terrain_id in TERRAINS else None
    if terrain_name is None:
        terrain = next(iter(sorted((field_conditions & TERRAINS) or (logged_fields & TERRAINS))), None)
    trick_room = "trickroom" in field_conditions
    recovery = {}
    if matchup_facts and "magicroom" not in (field_conditions | logged_fields):
        for side, mons in (("ally", [slot.get("active") for slot in choice.prompt["slots"]]), ("opponent", foes)):
            seat = own_side if side == "ally" else opponent_side
            recovery[side] = []
            for mon in mons:
                if not mon or not mon.get("species"):
                    continue
                species = _species_id(mon["species"])
                item = item_overrides.get((seat, species), mon.get("item") or cards.get(species, {}).get("item"))
                if heal := _leftovers_recovery(mon, item):
                    recovery[side].append({"species": mon["species"], "hp_fraction": heal})
    recovery_gap = sum(mon["hp_fraction"] for mon in recovery.get("opponent", ())) - sum(
        mon["hp_fraction"] for mon in recovery.get("ally", ()))
    weather_id = _species_id(str(observation.get("weather") or ""))
    weather = {"raindance": "rain", "sunnyday": "sun", "snowscape": "snow"}.get(weather_id, weather_id)

    def speed_details(active, stages, tailwind):
        species = _species_id((active or {}).get("species") or "")
        return speed_estimate(active, cards.get(species, {}), DRAFT_DATA["base_speed"].get(species),
                              stages, tailwind, weather)

    def speed_for(active, stages, tailwind):
        return speed_details(active, stages, tailwind).get("speed")

    own_speed_details = []
    for slot in choice.prompt["slots"]:
        active = slot.get("active") or {}
        position = "ab"[slot["slot"]]
        stages = _current_stages(active, logged_boosts.get((own_side or "") + position, {}))
        own_speed_details.append(speed_details(active, stages, "tailwind" in active_setup))
    own_speeds = [detail.get("speed") for detail in own_speed_details]
    foe_wind = ("tailwind" in _condition_ids(observation.get("opponent_side_conditions"))
                or logged_sides.get(opponent_side, {}).get("tailwind"))
    foes = [
        {**foe, "stat_stages": foe.get("stat_stages") or _current_stages(
            foe, logged_boosts.get((opponent_side or "") + position, {}),
        )} if isinstance(foe, dict) and foe else None
        for position, foe in zip("ab", foes)
    ]
    foe_speed_details = [speed_details(foe, foe.get("stat_stages", {}), foe_wind) if foe else {} for foe in foes]
    foe_speeds = [detail.get("speed") for detail in foe_speed_details]
    wait_payoffs = []
    passive_hp_edge = -recovery_gap
    if matchup_facts:
        for sign, mons in ((1, foes), (-1, [slot.get("active") for slot in choice.prompt["slots"]])):
            for mon in mons:
                hp = (mon or {}).get("current_hp_fraction")
                if not isinstance(hp, (int, float)) or hp <= 0 or mon.get("fainted"):
                    continue
                ability = _species_id(str(mon.get("ability") or ""))
                status = _species_id(str(mon.get("status") or mon.get("status_condition") or ""))
                chip = {"brn": 1 / 16, "burn": 1 / 16, "psn": 1 / 8, "poison": 1 / 8,
                        "tox": 1 / 16, "toxic": 1 / 16}.get(status, 0)
                if ability == "poisonheal" and status in {"psn", "poison", "tox", "toxic"}:
                    passive_hp_edge -= sign * min(1 - hp, 1 / 8)
                elif ability != "magicguard":
                    passive_hp_edge += sign * min(hp, chip)
        if passive_hp_edge > .001:
            wait_payoffs.append("Passive HP changes favor our side.")
        if type(turn) is int:
            tailwind_start = speed_setup_started.get((opponent_side, "tailwind"))
            room_start = speed_setup_started.get(("field", "trickroom"))
            if trick_room and room_start == turn - 4:
                change = speed_control_changes(own_speed_details, foe_speed_details, True, "trickroom")
                if change["gains"] > change["losses"]:
                    wait_payoffs.append("Trick Room expires this turn and normal speed order improves our matchup.")
            if foe_wind and tailwind_start == turn - 3:
                unboosted = [speed_for(foe, foe.get("stat_stages", {}), False) if foe else None for foe in foes]
                gain = sum(acts_first(ally, 0, after, 0, trick_room) and not acts_first(ally, 0, before, 0, trick_room)
                           for ally in own_speeds for before, after in zip(foe_speeds, unboosted))
                if gain:
                    wait_payoffs.append("Opposing Tailwind expires this turn and we gain speed order.")
    previously_protected = {i for i, letter in enumerate("ab") if type(turn) is int
                            and (protection.get((own_side or "") + letter, (None, 0))[0] == turn - 1
                                 or (last_move_turns.get((own_side or "") + letter) == turn - 1
                                     and last_moves.get((own_side or "") + letter) in PROTECTION_MOVES))}
    gravity = "gravity" in field_conditions
    immunities = recent_immunities(observation.get("protocol_log"), observation.get("turn")) if matchup_facts else ()
    known_types = {
        _species_id(active["species"]): active["types"]
        for slot in choice.prompt["slots"] if isinstance((active := slot.get("active")), dict)
        and isinstance(active.get("species"), str) and active.get("types") and not active.get("is_terastallized")
    }
    visible_foe_names = {_species_id(foe.get("species") or "") for foe in foes if foe}
    seen_opponents.update(visible_foe_names)
    plausible_roster = seen_opponents if len(seen_opponents) >= 4 else opponent_roster | seen_opponents
    reserve_names = plausible_roster - visible_foe_names - defeated_opponents
    reserve_cards = [cards[name] for name in sorted(reserve_names) if cards.get(name, {}).get("species")]
    team_names = {_species_id(name) for name in team}
    comp = committed_composition or execution_comp(team_names, cards, speed_mode=committed_speed)
    own_wind = "tailwind" in active_setup
    switch_speeds = {
        option["species"]: speed_details(option, {}, own_wind)
        for slot in choice.prompt["slots"] for option in slot["options"]
        if option["type"] == "switch" and option.get("species") and not option.get("fainted")
    }
    opponent_can_tailwind = not foe_wind and any(
        "tailwind" in set(map(_species_id, preset_card(foe["species"], cards)["moves"] + preset_move_names(foe)))
        | shown_moves.get(_species_id(foe["species"]), set())
        for foe in foes if foe and not foe.get("fainted") and foe.get("species")
    )
    anticipated_foes = [
        {**detail, "speed": 2 * detail["speed"],
         **({"range_with_known_modifiers": [2 * bound for bound in detail["range_with_known_modifiers"]]}
            if "range_with_known_modifiers" in detail else {})}
        if detail else {} for detail in foe_speed_details
    ] if opponent_can_tailwind else []

    def setup_evidence(move):
        changes = speed_control_changes(own_speed_details, foe_speed_details, trick_room, move)
        swing = changes["gains"] - changes["losses"]
        beneficiaries = []
        for name, detail in switch_speeds.items():
            reserve = speed_control_changes([detail], foe_speed_details, trick_room, move)
            if reserve["gains"] > reserve["losses"]:
                beneficiaries.append({"species": name, **reserve})
        contingency = speed_control_changes(own_speed_details, anticipated_foes, trick_room, move)
        hedge = contingency["gains"] > contingency["losses"]
        useful_later = bool(beneficiaries or hedge)
        complete = changes["compared_pairs"] == (
            sum(bool(slot.get("active") and not slot["active"].get("fainted")) for slot in choice.prompt["slots"])
            * sum(bool(foe and not foe.get("fainted")) for foe in foes)
        )
        harmful = swing < 0 and complete and not changes["uncertain_pairs"] and not useful_later
        value = min(135, 65 * swing) if swing > 0 else (24 if useful_later else -42 if changes["compared_pairs"] else 0)
        if swing < 0:
            value -= 25 * abs(swing)
        return {**changes, "reserve_beneficiaries": beneficiaries[:3], "hedges_foe_tailwind": hedge,
                "harmful_without_followup": harmful, "value": value}

    speed_setups = {move: setup_evidence(move) for move in SPEED_SETUP
                    if any(option.get("move_id") == move
                           for slot in choice.prompt["slots"] for option in slot["options"])}
    intimidate_targets = []
    intimidate_risks = []
    if matchup_facts:
        for foe in foes:
            if not foe or foe.get("fainted") or not foe.get("species"):
                continue
            ability = _species_id(str(foe.get("ability") or ""))
            if ability in {"defiant", "competitive", "contrary", "mirrorarmor", "guarddog"}:
                intimidate_risks.append(foe["species"])
                continue
            if (not ability or ability in {"clearbody", "whitesmoke", "fullmetalbody", "innerfocus",
                                          "scrappy", "oblivious", "owntempo", "hypercutter"}
                    or _species_id(str(foe.get("item") or "")) == "clearamulet"
                    or foe.get("stat_stages", {}).get("atk", 0) <= -6):
                continue
            attacks = threat_evidence.get(_species_id(foe["species"]), {}).get("attacks", {})
            if any(category == "physical" and _species_id(name) not in {"bodypress", "foulplay", "seismictoss"}
                   for name, category in attacks.items()):
                intimidate_targets.append(foe["species"])
    for slot in choice.prompt["slots"]:
        key = f"slot_{slot['slot']}"
        candidates = []
        unproductive_targets = set()
        partner_target = -2 if slot["slot"] == 0 else -1
        species = _species_id((slot.get("active") or {}).get("species") or "")
        position = "ab"[slot["slot"]]
        partner = choice.prompt["slots"][1 - slot["slot"]].get("active")
        matching_positions = [own_side + position] if own_side else [
            side + position for side in ("p1", "p2")
            if entries.get(side + position, (None, None))[0] == species
        ] if species else []
        matching_entries = [entries[pos] for pos in matching_positions if pos in entries]
        fresh_entry = current_turn == 1 or (
            type(turn) is int and bool(matching_entries)
            and all(entered is not None and 0 <= turn - entered <= 1 for _, entered in matching_entries)
        )
        active = slot.get("active") or {}
        logged = logged_boosts.get(matching_positions[0], {}) if len(matching_positions) == 1 else {}
        stages = _current_stages(active, logged)
        role_card = cards.get(species, {})
        attacker, _, utility, investment = card_role(role_card)
        categories = {item.get("category", "").lower() for item in slot["options"]}
        if investment is None:
            investment = "special" if "special" in categories and "physical" not in categories else "physical"
        main_stat = "spa" if investment == "special" else "atk"
        if role_card.get("moves") and any(_species_id(move) == "bodypress" for move in role_card["moves"] if isinstance(move, str)):
            main_stat = "def"
        protect_turn, protect_count = protection.get(matching_positions[0], (None, 0)) if len(matching_positions) == 1 else (None, 0)
        effects = volatiles.get((own_side or "") + position, {})
        lock = effects.get("encore")
        unproductive_encore = "encore" in effects and (
            lock in active_setup or lock == "trickroom" and trick_room or lock == "fakeout" and not fresh_entry
        )
        protection_repeat = turn is not None and protect_turn == turn - 1
        for option in slot["options"]:
            if option.get("type") == "switch" and isinstance(option.get("species"), str):
                reserve_id = _species_id(option["species"])
                reserve = cards.get(reserve_id, {})
                option = {
                    "types": reserve.get("types") or known_types.get(reserve_id),
                    "ability": reserve.get("ability"), "item": reserve.get("item"), **option,
                    "speed_on_entry": switch_speeds.get(option["species"], {}).get("speed"),
                }
            move = option.get("move_id")
            attack_stat = {"physical": "atk", "special": "spa"}.get(option.get("category", "").lower())
            if move == "bodypress":
                attack_stat = "def"
            elif move == "foulplay":
                attack_stat = None
            attack_stage = stages.get(attack_stat, 0)
            attack_mod = stage_multiplier(attack_stage)
            option = {**option, "attack_stage_multiplier": attack_mod, "damage_stat": attack_stat}
            speed_setup = speed_setups.get(move, {})
            if speed_setup:
                option["speed_control_value"] = speed_setup["value"]
                option["speed_reserve_targets"] = [entry["species"] for entry in speed_setup["reserve_beneficiaries"]]
            details = {k: v for k, v in option.items() if k not in ("option", "targets")}
            hp = active.get("current_hp_fraction")
            if (matchup_facts and option["type"] == "switch" and not active.get("fainted")
                    and _species_id(str(active.get("ability") or role_card.get("ability") or "")) == "regenerator"
                    and isinstance(hp, (float, int)) and 0 < hp < 1):
                details["regenerator_on_switch"] = round(min(1 / 3, 1 - hp), 4)
                if _species_id(str(option.get("ability") or "")) == "intimidate":
                    details["intimidate_entry"] = {"physical_targets": intimidate_targets, "drop_punishers": intimidate_risks}
            for target in option.get("targets") or [None]:
                target_id = target["target"] if isinstance(target, dict) else target
                label = target["is"] if isinstance(target, dict) else TARGET_POSITIONS.get(target, target)
                foe = foes[target_id - 1] if target_id in (1, 2) and len(foes) >= target_id else None
                spread_threat = None
                if move == "fakeout" and fresh_entry and isinstance(foe, dict):
                    foe_card = cards.get(_species_id(foe.get("species") or ""), {})
                    for name, attack in draft_attacks(foe_card):
                        if attack["spread"] and any(
                            (ally_hit_multiplier(name, attack["type"],
                                                 {**ally, "types": card_types(ally)}, gravity=gravity,
                                                 attacker=foe) or 0) > 1
                            for ally in (active, partner) if isinstance(ally, dict)
                        ):
                            spread_threat = name
                            break
                disruption = 0
                if move in DISRUPTION and isinstance(foe, dict):
                    foe_pos = (opponent_side or "") + "ab"[target_id - 1]
                    foe_card = cards.get(_species_id(foe.get("species") or ""), {})
                    foe_moves = {_species_id(m) for m in foe_card.get("moves", ()) if isinstance(m, str)}
                    setup = SETUP_CONDITIONS | BOOST_STAT.keys() | {"trickroom", "spore", "followme", "ragepowder"}
                    prankster = _species_id(str(active.get("ability") or "")) == "prankster"
                    foe_prankster = _species_id(str(foe.get("ability") or "")) == "prankster"
                    last = last_moves.get(foe_pos)
                    threats_to_stop = foe_moves & setup if move == "taunt" else {last}
                    if move == "encore" and last not in active_setup | {"fakeout", "protect", "detect", "reflect", "lightscreen", "tailwind", "trickroom"}:
                        threats_to_stop = set()
                    if move not in volatiles.get(foe_pos, {}) and not status_blocked(move, foe, foes, terrain, gravity, active):
                        enemy_speed = speed_for(foe, foe.get("stat_stages", {}), foe_wind)
                        before = any(acts_first(own_speeds[slot["slot"]], int(prankster), enemy_speed,
                                                -7 if m == "trickroom" else int(foe_prankster), trick_room)
                                     for m in threats_to_stop)
                        if before:
                            disruption = 115 if move == "encore" else 95
                status_move = move in STATUS_MOVES and isinstance(foe, dict)
                status_fails = status_move and status_blocked(move, foe, foes, terrain, gravity, active)
                blocked = isinstance(foe, dict) and (
                    priority_blocked(option, foe, foes, terrain, gravity, active) or status_fails
                )
                hits_partner = (
                    target_id == partner_target
                    and option.get("category", "").lower() in {"physical", "special"}
                    and move not in ALLY_HEALING_ATTACKS
                )
                empty_foe = target_id in (1, 2) and (
                    isinstance(label, str) and "(empty position)" in label
                    or target_id <= len(foes) and (foe is None or isinstance(foe, dict) and foe.get("fainted"))
                )
                ally_debuff = move in FOE_STATUS_MOVES and target_id in (-1, -2)
                if empty_foe or ally_debuff or hits_partner:
                    unproductive_targets.add((option["option"], target_id))
                composition_positioning = 0
                if option.get("type") == "switch":
                    weather_setter = {"COMP-03": ("drizzle", "rain"), "COMP-06": ("drought", "sun"),
                                      "COMP-12": ("sandstream", "sandstorm")}.get(comp)
                    if hybrid_plan.get("id") == "HYB-04" and hybrid_plan.get("mode") == "A" and weather in {"rain", "sandstorm"}:
                        weather_setter = ("drought", "sun")
                    if weather_setter and weather != weather_setter[1] and (
                            _species_id(str(option.get("ability") or "")) == weather_setter[0]):
                        composition_positioning = 30
                if comp == "COMP-01" and move in {"partingshot", "uturn"} and any(
                    o.get("type") == "switch" for o in slot["options"]
                ):
                    composition_positioning = 18
                contact_risk = 0
                if move in DRAFT_DATA["contact_moves"] and isinstance(foe, dict):
                    contact_risk = (1 / 6 if _species_id(str(foe.get("item") or "")) == "rockyhelmet" else 0)
                    contact_risk += (1 / 8 if _species_id(str(foe.get("ability") or "")) in {"roughskin", "ironbarbs"} else 0)
                    contact_risk *= 3 if move == "surgingstrikes" else 1
                candidates.append((
                    hits_partner or blocked or (move in DISRUPTION and not disruption)
                    or (move and "taunt" in effects and option.get("category", "").lower() == "status")
                    or (move and "encore" in effects and (unproductive_encore or lock and move != lock))
                    or (move == "fakeout" and not fresh_entry) or move in active_setup
                    or (move == "tailwind" and (trick_room or committed_speed == "trickroom"))
                    or (move == "trickroom" and (
                        strict_speed and committed_speed == "tailwind"
                        or not trick_room and (committed_speed == "tailwind" or "tailwind" in active_setup)))
                    or speed_setup.get("harmful_without_followup"),
                    {
                        **details,
                        "target": label,
                        **({"composition_positioning": composition_positioning} if composition_positioning else {}),
                        **({"composition_setup": 35} if comp in {"COMP-04", "COMP-08"} and not trick_room
                           and move == "trickroom" and speed_setup["gains"] > speed_setup["losses"] else {}),
                        **({"composition_setup": 28} if comp == "COMP-02" and move == "tailwind"
                           and speed_setup["gains"] > speed_setup["losses"] else {}),
                        **({"composition_setup": 30} if comp == "COMP-07" and move in {"reflect", "lightscreen"}
                           and ({"reflect": "physical", "lightscreen": "special"}[move] in threats) else {}),
                        **({"contact_risk": 130 * contact_risk, "contact_hp_cost_fraction": round(contact_risk, 3)}
                           if contact_risk else {}),
                        **({"bypasses_protect": True} if move in DRAFT_DATA["contact_moves"]
                           and _species_id(str(active.get("ability") or "")) == "unseenfist" else {}),
                        **({"disruption_value": disruption} if disruption else {}),
                        "target_position": target_id,
                        **({"fresh_entry": fresh_entry} if move == "fakeout" else {}),
                        **({"fake_out_spread_threat": spread_threat} if spread_threat else {}),
                        **({"status_target": status_target_facts(
                            foe, active, card_role(cards.get(_species_id(foe.get("species") or ""), {}))[3],
                        )} if status_move and not blocked else {}),
                        **({"has_priority": True} if positive_priority(option, active, terrain, gravity) else {}),
                        **({"attack_stat_stage": attack_stage} if attack_stage else {}),
                        **({"attack_uses": "user Defense"} if move == "bodypress" else
                           {"attack_uses": "target Attack"} if move == "foulplay" else {}),
                        **({"usual_self_drops": SELF_DROPS[move]} if move in SELF_DROPS else {}),
                        **({"risk_after_move": EXPOSURE_MOVES[move]} if move in EXPOSURE_MOVES else
                           {"risk_after_move": "Drops one or both defenses after the attack."}
                           if {"def", "spd"} & SELF_DROPS.get(move, {}).keys() else {}),
                        **({"effect": "Ends active Trick Room. Use only if reversing Speed order helps."}
                           if move == "trickroom" and trick_room else {}),
                        **({"consecutive_protection_success_at_most": round(1 / 3 ** min(protect_count, 6), 4)}
                           if protection_repeat and move in PROTECTION_MOVES else {}),
                        **(move_facts(option, target_id, partner, foes, wide_guard, immunities,
                                      gravity=gravity, attacker=active, terrain=terrain)
                           if matchup_facts else {}),
                        **(_switch_facts(option, slot.get("active"), foes, gravity=gravity) if matchup_facts else {}),
                    },
                    {"option": option["option"], "target": target_id},
                ))
        for i, (blocked, details, answer) in enumerate(candidates):
            matchups = details.get("foe_matchups") or ()
            no_hit = (details.get("category", "").lower() in {"physical", "special"}
                      and details.get("move_id") not in ALLY_HEALING_ATTACKS and matchups
                      and all(hit.get("type_multiplier") == 0 or "last_turn" in hit for hit in matchups))
            if no_hit:
                details["no_damage_to_visible_foes"] = True
                candidates[i] = (True, details, answer)
            if (matchups and _species_id(str(active.get("item") or "")) in {"choicescarf", "choicespecs", "choiceband"}
                    and details.get("move_type") and details.get("category", "").lower() in {"physical", "special"}):
                element = details["move_type"].lower()
                immune_reserves = [mon["species"] for mon in reserve_cards
                                   if ally_hit_multiplier(details["move_id"], element,
                                                          {**mon, "types": card_types(mon)}, gravity=gravity,
                                                          attacker=active) == 0]
                if immune_reserves:
                    details["choice_lock_risk"] = 22
                    details["immune_opponent_reserves"] = immune_reserves
        # Preserve a server-legal choice if every offered target is unproductive.
        allowed = [item for item in candidates
                   if (item[2]["option"], item[2]["target"]) not in unproductive_targets]
        if not allowed:
            forced_target_slots.append(slot["slot"])
            allowed = candidates
        retained = [item for item in allowed if not item[0]] or allowed
        available = [{"id": index, **details} for index, (_, details, _) in enumerate(retained)]
        answers[key] = [answer for _, _, answer in retained]
        slots.append({
            **slot, "stat_stages": stages, "options": available,
            "primary_attacker": attacker, "unproductive_encore": unproductive_encore, "support_tools": utility,
            "incoming_type_pressure": incoming_type_pressure(active, foes, gravity),
            "main_attack_stat": main_stat,
            "visible_foes": sum(isinstance(foe, dict) and not foe.get("fainted") for foe in foes),
            "glaive_rush_exposed": len(matching_positions) == 1 and matching_positions[0] in glaive_exposed,
            "drop_costs_ko": any(foe.get("drop_costs_ko") for option in available
                                 for foe in option.get("foe_matchups", ())),
        })

    def conflicting_speed(first, second):
        return {first.get("move_id"), second.get("move_id")} == SPEED_SETUP

    speed_alternative = any(not conflicting_speed(first, second)
                            for first, second in product(*(slot["options"] for slot in slots)))

    def build_legal_pair(answer):
        selected = {}
        setup_moves = []
        moves = []
        for key, options in answers.items():
            index = answer.get(key)
            if type(index) is not int or not 0 <= index < len(options):
                raise InvalidChoice(f"{key} must be a listed id from 0 to {len(options) - 1}")
            selected[key] = options[index]
            move = slots[int(key[-1])]["options"][index].get("move_id")
            moves.append(move)
            if move in SETUP_CONDITIONS | SPEED_SETUP:
                setup_moves.append(move)
        if speed_alternative and set(moves) == SPEED_SETUP:
            raise InvalidChoice("Tailwind and Trick Room cannot be selected together. Choose one speed plan and use the other slot to attack, protect, or support it.")
        if len(setup_moves) == 2 and setup_moves[0] == setup_moves[1]:
            raise InvalidChoice("Both slots selected the same side-wide setup move.")
        return choice.build(selected)

    def spread_damage_to_partner(option, attacker, ally):
        hp = ally.get("current_hp_fraction")
        if not ally.get("species") or ally.get("fainted") or not isinstance(hp, (int, float)) or hp <= 0:
            return None
        # Keep the foes in the estimate so the spread damage modifier matches this board.
        facts = move_facts(option, 1, None, [ally, *foes], False, gravity=gravity, attacker=attacker, terrain=terrain)
        if (hits := facts.get("foe_matchups")) and hits[0]["position"] == 1:
            damage = hits[0].get("rough_damage_hp_fraction")
            if damage and damage[1] > 0:
                return {"species": ally["species"], "hp_fraction": hp, "estimated_damage_hp_fraction": damage}
        return None

    for i, slot in enumerate(slots):
        spread_moves = [option for option in slot["options"] if option.get("hits_partner")]
        if not spread_moves:
            continue
        other = slots[1 - i]
        attacker = combatant(slot.get("active"), cards)
        ally = combatant(other.get("active"), cards)
        reserves = [combatant(pick, cards) for pick in other["options"] if pick["type"] == "switch"]
        for option in spread_moves:
            if risk := spread_damage_to_partner(option, attacker, ally):
                option["ally_spread_risk"] = risk
            reserve_risks = {reserve["species"]: risk for reserve in reserves
                             if (risk := spread_damage_to_partner(option, attacker, reserve))}
            if reserve_risks:
                option["ally_switch_spread_risk"] = reserve_risks

    projected_speeds = foe_speeds
    projection = (prepare_projection(slots, foes, threat_evidence, cards, own_speeds, projected_speeds,
                                     active_setup, trick_room, gravity, terrain)
                  if project_replies and matchup_facts else None)

    def endangered_partner(ids):
        options = [slot["options"][ids[f"slot_{i}"]] for i, slot in enumerate(slots)]
        for i, option in enumerate(options):
            partner = options[1 - i]
            risk = (option.get("ally_switch_spread_risk", {}).get(partner["species"])
                    if partner["type"] == "switch" else option.get("ally_spread_risk"))
            if not risk:
                continue
            actor = slots[i].get("active") or {}
            ally = slots[1 - i].get("active") or {}
            spread_priority = move_priority(option, actor, terrain, gravity)
            partner_priority = move_priority(partner, ally, terrain, gravity)
            reliable_protection = (
                partner.get("move_id") in PROTECTION_MOVES
                and "consecutive_protection_success_at_most" not in partner
                and _species_id(str(ally.get("status") or "")) not in {"par", "frz", "slp", "paralysis", "freeze", "sleep"}
                and acts_first(own_speeds[1 - i], max(4, partner_priority), own_speeds[i], spread_priority, trick_room)
            )
            if reliable_protection:
                continue
            upper_damage = risk["estimated_damage_hp_fraction"][1]
            if partner["type"] != "switch":
                spread_first = acts_first(own_speeds[i], spread_priority, own_speeds[1 - i], partner_priority, trick_room)
                partner_first = partner["type"] == "move" and acts_first(
                    own_speeds[1 - i], partner_priority, own_speeds[i], spread_priority, trick_room,
                )
                if ((slots[1 - i]["glaive_rush_exposed"] and not partner_first)
                        or (partner.get("move_id") == "glaiverush" and not spread_first)):
                    upper_damage *= 2
            hp = risk["hp_fraction"]
            if upper_damage >= hp:
                return risk["species"]
            if projection:
                incoming = projection(options).get("damage_before_friendly_spread", (0, 0))[1 - i]
                if 0 < incoming < hp <= incoming + upper_damage:
                    return risk["species"]
        return None

    safe_spread_alternative = False
    if any(option.get("ally_spread_risk") or option.get("ally_switch_spread_risk")
           for slot in slots for option in slot["options"]):
        for first, second in product(range(len(answers["slot_0"])), range(len(answers["slot_1"]))):
            ids = {"slot_0": first, "slot_1": second}
            if endangered_partner(ids):
                continue
            try:
                build_legal_pair(ids)
            except InvalidChoice:
                continue
            safe_spread_alternative = True
            break

    def unproductive_wait(ids):
        if not matchup_facts or wait_payoffs:
            return False
        picks = [slot["options"][ids[f"slot_{i}"]] for i, slot in enumerate(slots)]
        protecting = {i for i, pick in enumerate(picks) if pick.get("move_id") in PROTECTION_MOVES}
        return bool(protecting and all(i in protecting or pick["type"] == "pass" for i, pick in enumerate(picks))
                    and (passive_hp_edge < -.001 or protecting & previously_protected
                         or any("consecutive_protection_success_at_most" in picks[i] for i in protecting)))

    def makes_progress(picks, i, *, attacks_or_switches_only=False):
        pick = picks[i]
        if pick["type"] == "switch":
            return not pick.get("fainted") and (not projection or projection(picks)["estimated_remaining_hp"][i] > 0)
        if (not pick.get("opponent_wide_guard") and not pick.get("no_damage_to_visible_foes")
                and any(hit.get("type_multiplier", 1) > 0 and "last_turn" not in hit
                        for hit in pick.get("foe_matchups", ()))):
            return True
        return not attacks_or_switches_only and bool(
            pick.get("status_target") or pick.get("disruption_value") or pick.get("speed_control_value", 0) > 0
            or pick.get("composition_setup")
        )

    choice_protect_slots = {}
    if matchup_facts:
        for i, slot in enumerate(slots):
            mon = slot.get("active") or {}
            species = _species_id(str(mon.get("species") or ""))
            held = item_overrides.get((own_side, species), mon.get("item"))
            if held is None:
                held = preset_card(species, cards).get("item")
            if _species_id(str(held or "")) in CHOICE_ITEMS and any(
                pick.get("move_id") in PROTECTION_MOVES for pick in slot["options"]
            ):
                choice_protect_slots[i] = mon["species"]

    def avoid_choice_protect(ids):
        for i, name in choice_protect_slots.items():
            key = f"slot_{i}"
            if slots[i]["options"][ids[key]].get("move_id") not in PROTECTION_MOVES:
                continue
            for pick in slots[i]["options"]:
                alternate = {**ids, key: pick["id"]}
                picks = [slot["options"][alternate[f"slot_{j}"]] for j, slot in enumerate(slots)]
                if not makes_progress(picks, i, attacks_or_switches_only=True) or endangered_partner(alternate):
                    continue
                try:
                    build_legal_pair(alternate)
                except InvalidChoice:
                    continue
                return name
        return None

    progress_alternative = False
    if matchup_facts and not wait_payoffs and (passive_hp_edge < -.001 or previously_protected):
        for first, second in product(range(len(answers["slot_0"])), range(len(answers["slot_1"]))):
            ids = {"slot_0": first, "slot_1": second}
            picks = [slots[0]["options"][first], slots[1]["options"][second]]
            if not any(makes_progress(picks, i) for i in range(2)) or (safe_spread_alternative and endangered_partner(ids)):
                continue
            try:
                build_legal_pair(ids)
            except InvalidChoice:
                continue
            progress_alternative = True
            break
    waiting_evidence = {"passive_hp_edge": round(passive_hp_edge, 4), "payoffs": wait_payoffs,
                        "can_make_progress": progress_alternative} if wait_payoffs or progress_alternative else {}

    blocked_retargets = {}

    def build(answer):
        action = build_legal_pair(answer)
        if safe_spread_alternative and (ally := endangered_partner(answer)):
            raise InvalidChoice(
                f"The spread move can knock out {ally} this turn. "
                "Choose a safer pair, such as a different attack, reliable partner protection, or an immune switch-in."
            )
        if progress_alternative and unproductive_wait(answer):
            raise InvalidChoice("Waiting gives up pressure this turn. Protect only the threatened slot and attack, disrupt, or pivot with the other slot if possible.")
        if choice_protect_slots and (actor := avoid_choice_protect(answer)):
            raise InvalidChoice(f"Protect can lock {actor} into a defensive move. Use a productive attack or a safe switch in that slot.")
        if risk := blocked_retargets.get((answer["slot_0"], answer["slot_1"])):
            other = f"slot_{risk['retargeted_slot']}"
            raise InvalidChoice(
                f"An earlier KO can send {other}'s attack into immune {risk['immune_foe']}. "
                f"Keep the first attack and use coverage option {risk['coverage_id']} for {other}."
            )
        return action

    def fallback_pair():
        for pair in (*search_results, *ranked_pairs):
            ids = {key: pair[key] for key in answers}
            try:
                build(ids)
            except InvalidChoice:
                continue
            return ids
        ordered_ids = [
            sorted(range(len(slot["options"])), key=lambda index: (
                slot["options"][index].get("move_id") in SETUP_CONDITIONS,
                bool(slot["options"][index].get("usual_self_drops"))
                and slot["options"][index].get("attack_stage_multiplier", 1) < 1,
                slot["options"][index]["type"] not in {"move", "switch"},
            ))
            for slot in slots
        ]
        def pair_risk(pair):
            first, second = (slot["options"][index] for slot, index in zip(slots, pair))
            return (
                friendly_fire_cost(first, second, slots[1].get("active"), slots[0].get("active"), gravity, terrain)
                + friendly_fire_cost(second, first, slots[0].get("active"), slots[1].get("active"), gravity, terrain)
                + risky_move_cost(first, second, slots[0]) + risky_move_cost(second, first, slots[1])
            )

        for first, second in sorted(product(*ordered_ids), key=pair_risk):
            ids = {"slot_0": first, "slot_1": second}
            try:
                build(ids)
            except InvalidChoice:
                continue
            return ids
        return None

    def fallback():
        ids = recommendation if matchup_facts else fallback_pair()
        return build(ids) if ids is not None else choice.fallback()

    learned = battle_policy.adjustments if matchup_facts and battle_policy else {}
    if matchup_facts and battle_policy and (battle_policy.matchup_adjustments or battle_policy.turn_adjustments or battle_policy.support_adjustments):
        for slot in slots:
            user = (slot.get("active") or {}).get("species")
            for option in slot["options"]:
                move = option.get("move_id")
                if move in PROTECT_MOVES and "consecutive_protection_success_at_most" not in option:
                    support = battle_policy.support_adjustments.get((move, None))
                    if support:
                        option["support_adjustment"], option["support_samples"] = support
                pos = option.get("target_position")
                if pos not in (1, 2) or pos > len(foes) or not foes[pos - 1]:
                    continue
                key = matchup_key(user, option.get("move_id"), foes[pos - 1].get("species"))
                hp = foes[pos - 1].get("current_hp_fraction")
                immediate = battle_policy.turn_adjustments.get((*key, hp_band(hp))) if key and isinstance(hp, (float, int)) else None
                if immediate:
                    option["turn_adjustment"], option["turn_samples"] = immediate
                if move in CONTROL_MOVES and key and (
                        option.get("status_target") or any(hit.get("can_flinch") for hit in option.get("foe_matchups", ()))):
                    support = battle_policy.support_adjustments.get((move, key[2]),
                                                                     battle_policy.support_adjustments.get((move, None)))
                    if support:
                        option["support_adjustment"], option["support_samples"] = support
                if key in battle_policy.matchup_adjustments:
                    points, samples = battle_policy.matchup_adjustments[key]
                    option["matchup_adjustment"] = points
                    option["matchup_samples"] = samples
    scored_pairs = ranked_attack_pairs(slots, gravity=gravity, terrain=terrain, threats=threats,
                                       learned=learned, all_pairs=True, projection=projection,
                                       recovery_gap=0 if wait_payoffs else recovery_gap) if matchup_facts else []
    allies = [slot.get("active") or {} for slot in slots]
    for row in scored_pairs:
        pair = [slots[i]["options"][row[f"slot_{i}"]] for i in range(2)]
        if risk := retarget_immunity(pair, allies, foes, own_speeds, trick_room, terrain, gravity):
            row["retarget_immunity"] = risk
            could_protect = any(hit.get("has_protect") for hit in pair[risk["first_slot"]].get("foe_matchups", ()))
            row["pressure"] -= 38 if could_protect else 68
    scored_pairs.sort(key=lambda row: row["pressure"], reverse=True)
    if speed_alternative:
        scored_pairs = [pair for pair in scored_pairs if not conflicting_speed(
            slots[0]["options"][pair["slot_0"]], slots[1]["options"][pair["slot_1"]],
        )]
    if safe_spread_alternative:
        scored_pairs = [pair for pair in scored_pairs if not endangered_partner(pair)]
    if progress_alternative:
        scored_pairs = [pair for pair in scored_pairs if not unproductive_wait(pair)]
    if choice_protect_slots:
        scored_pairs = [pair for pair in scored_pairs if not avoid_choice_protect(pair)]

    for row in scored_pairs:
        risk = row.get("retarget_immunity")
        if not risk:
            continue
        first, later = risk["first_slot"], risk["retargeted_slot"]
        first_key, later_key = f"slot_{first}", f"slot_{later}"
        original = slots[later]["options"][row[later_key]]
        other = 3 - original["target_position"]
        survivor = foes[other - 1]
        for alternate in scored_pairs:
            if (alternate[first_key] != row[first_key] or alternate[later_key] == row[later_key]
                    or alternate.get("retarget_immunity")):
                continue
            pick = slots[later]["options"][alternate[later_key]]
            if (pick.get("opponent_wide_guard") or pick.get("no_damage_to_visible_foes")
                    or pick.get("move_id") == "suckerpunch"
                    or (original.get("bypasses_protect") and not pick.get("bypasses_protect"))
                    or priority_blocked(pick, survivor, foes, terrain, gravity, allies[later])):
                continue
            if not any(hit["position"] == other and (hit.get("type_multiplier") or 0) > 0 and "last_turn" not in hit
                       for hit in pick.get("foe_matchups", ())):
                continue
            ids = {key: alternate[key] for key in answers}
            try:
                build_legal_pair(ids)
            except InvalidChoice:
                continue
            blocked_retargets[row["slot_0"], row["slot_1"]] = {**risk, "coverage_id": pick["id"]}
            break
    scored_pairs = [row for row in scored_pairs if (row["slot_0"], row["slot_1"]) not in blocked_retargets]

    ranked_pairs = [pair for pair in scored_pairs if projection or pair["pressure"] > 0][:4]
    search_results = []
    replay_phase = "opening" if current_turn == 1 else "later"
    replay_evidence = {}
    hypothetical_moves = {}
    if replay_priors:
        verified = {}
        for foe in foes:
            if foe and foe.get("species"):
                name = _species_id(foe["species"])
                verified[name] = {_species_id(move) for move in preset_card(name, cards)["moves"] + preset_move_names(foe)}
                verified[name].update(shown_moves.get(name, ()))
        if not use_team_sheet:
            hypothetical_moves = {name: inferred_replies(replay_priors, replay_phase, name, moves, REPLAY_REPLIES)
                                  for name, moves in verified.items()}
        replay_evidence = replay_context(replay_priors, replay_phase, foes, verified, hypothetical_moves)
    if matchup_facts and project_replies and battle_lookahead:
        foe_positions = [(opponent_side or "") + letter for letter in "ab"]
        protect_chance = {i: 1 / 3 ** min(count, 6) for i, position in enumerate(foe_positions)
                          if (protect_turn := protection.get(position)) and turn is not None and protect_turn[0] == turn - 1
                          for count in (protect_turn[1],)}
        hypothetical_reserves = [{**combatant(card, cards), "speed_on_entry": speed_for(card, {}, foe_wind),
                                  "confirmed_brought": name in seen_opponents}
                                 for name in sorted(reserve_names) if (card := preset_card(name, cards)).get("species")]
        search_results = battle_search(
            slots, foes, scored_pairs, cards, [*own_speeds, *projected_speeds, None, None][:4],
            terrain=terrain, gravity=gravity, room=trick_room, screens=active_setup, wide_guard=wide_guard,
            foe_moves=shown_moves, foe_last={i: last_moves.get(p) for i, p in enumerate(foe_positions)},
            foe_protection=protect_chance, reserves=hypothetical_reserves,
            replay_priors=replay_priors, phase=replay_phase,
            hypothetical_moves=hypothetical_moves,
        )

    recommendation = fallback_pair() if matchup_facts else None
    comparison = {}
    if recommendation is not None and not forced_target_slots:
        forecasts = {(row["slot_0"], row["slot_1"]): row for row in search_results}
        scores = {(row["slot_0"], row["slot_1"]): row["pressure"] for row in scored_pairs}

        def protection_for(key):
            return [
                {"slot": i, "move": option["move_id"],
                 **({"repeat_success_at_most": option["consecutive_protection_success_at_most"]}
                    if "consecutive_protection_success_at_most" in option else {})}
                for i, (slot, index) in enumerate(zip(slots, key))
                if (option := slot["options"][index]).get("move_id") in PROTECTION_MOVES
            ]

        def describe_play(ids, protection):
            key = (ids["slot_0"], ids["slot_1"])
            forecast = forecasts.get(key)
            return {
                "ids": ids, "action": build(ids), "protection": protection,
                **({"policy_score": scores[key]} if key in scores else {}),
                **({"lookahead": {field: forecast[field] for field in
                                  ("worst", "worst_reply", "hp_after_worst_reply")}}
                   if forecast else {}),
            }

        recommended_key = (recommendation["slot_0"], recommendation["slot_1"])
        recommended = describe_play(recommendation, protection_for(recommended_key))
        alternatives = []
        contrast = None
        seen = {recommended_key}
        for pair in (*search_results, *scored_pairs):
            key = (pair["slot_0"], pair["slot_1"])
            if key in seen:
                continue
            seen.add(key)
            protection = protection_for(key)
            contrasts = contrast is None and bool(protection) != bool(recommended["protection"])
            if len(alternatives) >= 2 and not contrasts:
                continue
            try:
                alternative = describe_play({"slot_0": key[0], "slot_1": key[1]}, protection)
            except InvalidChoice:
                continue
            if contrasts:
                contrast = alternative
            else:
                alternatives.append(alternative)
            if contrast is not None and len(alternatives) >= 2:
                break
        comparison = {
            "recommended_play": recommended,
            "alternatives": ([contrast] if contrast is not None else []) + alternatives,
            "instructions": (
                "Start with the recommended play and compare the tradeoffs. You choose the final legal pair. "
                "If you override it, identify the board fact and specific tactical payoff that makes your play better "
                "in reasoning_summary. Policy scores are heuristics. Lookahead HP is ordered as allies, then foes. "
                "For repeated protection, use the listed success bound. If Protect is paired with Pass, explain what "
                "improves by waiting, such as a field effect expiring. Surviving for one turn alone is insufficient. "
                "Protect can be valuable when it gives your partner time to act."
            ),
        }

    if audit is not None:
        if replay_evidence:
            audit["replay_opponent_tendencies"] = replay_evidence
        if search_results:
            audit["battle_lookahead"] = search_results[:6]
        if any(recovery.values()):
            audit["end_of_turn_leftovers"] = recovery
        if waiting_evidence:
            audit["waiting_evidence"] = waiting_evidence
        chosen = fallback()
        alternatives = {}
        selected_score = None
        selected_projection = None
        for pair in scored_pairs:
            try:
                action_pair = build(pair)
            except InvalidChoice:
                continue
            score = pair["pressure"]
            if action_pair == chosen:
                selected_score = score
                selected_projection = pair.get("projection")
            elif "runner_up" not in alternatives:
                alternatives["runner_up"] = {"action": action_pair, "score": score, "setup_points": pair["setup_points"],
                                                "projection": pair.get("projection")}
            forecast = pair.get("projection") or {}
            if forecast.get("early_ko_targets") and "early_ko" not in alternatives:
                alternatives["early_ko"] = {"action": action_pair, "score": score, "projection": forecast}
            for slot in slots:
                action = action_pair[f"slot_{slot['slot']}"]
                move = action.get("move_id")
                if move in SETUP_CONDITIONS | BOOST_STAT.keys() | {"protect", "detect", "trickroom", "woodhammer", "grassyglide", "suckerpunch"}:
                    category = move
                elif action["type"] == "switch":
                    category = "switch"
                else:
                    continue
                if category not in alternatives:
                    alternatives[category] = {"action": action_pair, "score": score, "setup_points": pair["setup_points"],
                                                "projection": pair.get("projection")}
        for entry in alternatives.values():
            if selected_score is not None:
                entry["score_gap"] = round(selected_score - entry["score"], 1)
        if project_replies:
            audit["observed_board"] = [
                [{"species": mon.get("species"), "hp": mon.get("current_hp_fraction")} if mon else None
                 for mon in side] for side in ([slot.get("active") for slot in slots], foes)
            ]
            events = observation.get("protocol_log") or []
            starts = [i for i, line in enumerate(events) if isinstance(line, str) and line.startswith("|turn|")]
            start = starts[-2] if len(starts) >= 2 else 0
            audit["recent_events"] = [line for line in events[start:] if isinstance(line, str)
                                      and line.startswith(("|turn|", "|move|", "|faint|", "|-activate|", "|-block|", "|switch|", "|drag|", "|replace|", "|-sidestart|",
                                                           "|-damage|", "|-heal|", "|-sethp|", "|-immune|", "|-miss|",
                                                           "|-fail|", "|cant|", "|-curestatus|", "|-cureteam|", "|upkeep|", "|-weather|", "|-status|"))]
        audit["forced_ineffective_slots"] = [slot["slot"] for slot in slots if slot["options"] and
                                              all(o.get("no_damage_to_visible_foes") for o in slot["options"])]
        audit.update(composition=comp, composition_phase="opening" if current_turn == 1 else "midgame_or_endgame",
                     projection=selected_projection, chosen_score=selected_score, alternatives=alternatives,
                     active_side_setup=sorted(active_setup), opposing_attack_categories=threats,
                     opposing_attack_evidence=threat_evidence,
                     estimated_ally_speeds=own_speeds, estimated_opponent_speeds=foe_speeds)
        if speed_setups:
            audit["speed_control_comparison"] = speed_setups

    own_names = {_species_id((slot.get("active") or {}).get("species") or "") for slot in slots}
    bench = {o["species"]: o for slot in slots for o in slot["options"] if o["type"] == "switch"}
    foe_names = {_species_id(foe.get("species") or "") for foe in foes if foe}
    own_bench_names = {_species_id(name) for name in bench}
    opponent_reserves = revealed_opponent_names - foe_names
    visible_names = own_names | foe_names | own_bench_names | opponent_reserves
    active_mons = [*(slot.get("active") for slot in slots), *foes]
    board_moves = {option["move_id"] for slot in slots for option in slot["options"] if option.get("move_id")}
    board_moves.update(_species_id(move) for foe in foes if foe for move in preset_move_names(foe))
    edges = battle_edge_context(active_mons, board_moves, field_conditions | active_setup | {terrain}) if matchup_facts else {}
    speed_rows = [{"species": (slot.get("active") or {}).get("species"), "side": "ally", **detail}
                  for slot, detail in zip(slots, own_speed_details) if detail]
    speed_rows += [{"species": foe.get("species"), "side": "foe", **detail}
                   for foe, detail in zip(foes, foe_speed_details) if detail]
    speed_rows.sort(key=lambda row: row["speed"], reverse=not trick_room)
    bench_speeds = {name: speed_for(option, {}, "tailwind" in active_setup) for name, option in bench.items()}

    return replace(
        choice,
        prompt={
            "slots": slots,
            "opponent_active": foes,
            **({"forced_unproductive_target_slots": forced_target_slots} if forced_target_slots else {}),
            "terrain": terrain,
            "weather": observation.get("weather"),
            "active_side_setup": sorted(active_setup),
            "opponent_wide_guard": wide_guard,
            **({"end_of_turn_leftovers": recovery} if any(recovery.values()) else {}),
            **({"waiting_evidence": waiting_evidence} if waiting_evidence else {}),
            **({"choice_protect_risk": choice_protect_slots} if choice_protect_slots else {}),
            **({"blocked_retarget_pairs": [
                {"slot_0": first, "slot_1": second, **risk}
                for (first, second), risk in list(blocked_retargets.items())[:4]
            ]} if blocked_retargets else {}),
            "guardrails": ["Check priority immunity and redirection before committing.",
                           "Check post-switch ally damage, contact chip and Glaive Rush exposure."] if matchup_facts else [],
            "speed_order": {"plan": committed_speed, "trick_room": trick_room,
                            "normal_priority": speed_rows, "reserve_on_entry": bench_speeds},
            **({"speed_control_comparison": speed_setups} if speed_setups else {}),
            "strategy_guide": guide_context(visible_names, "battle", active=own_names | foe_names) if matchup_facts else {},
            **({"relevant_edge_cases": edges} if edges else {}),
            "fixed_presets": fixed_presets(cards, visible_names),
            "composition_phase": "opening" if current_turn == 1 else "midgame_or_endgame",
            "relevant_compositions": composition_context([comp], visible_names, turn=current_turn)
            if matchup_facts and not hybrid_plan else [],
            "revealed_opponent_roster_candidates": sorted(opponent_reserves),

            "threat_categories": threats,
            "held_item_effects": {item: ITEM_EFFECTS[item] for mon in [*foes, *(s.get("active") for s in slots)]
                                  if mon and (item := _species_id(str(mon.get("item") or ""))) in ITEM_EFFECTS},
            **({"historical_policy_adjustments": learned} if learned else {}),
            **({"type_chart": {
                attack: {"2x": strong.split(), "0.5x": weak.split(), "0x": immune.split()}
                for attack, (strong, weak, immune) in TYPE_MATCHUPS.items()
            }} if matchup_facts else {}),
            **({"ranked_attack_pairs": ranked_pairs} if ranked_pairs else {}),
            **({"battle_choice_comparison": comparison} if comparison else {}),
            **({"battle_lookahead": search_results[:6], "recent_opponent_moves": observed_moves[-8:]}
               if search_results else {}),
            **({"immune_switch_alternatives": switch_coverage} if (switch_coverage := [
                {key: row[key] for key in ("slot_0", "slot_1", "immune_switch_coverage", "worst", "average")}
                for row in search_results if "immune_switch_coverage" in row
            ]) else {}),
            **({"replay_opponent_tendencies": replay_evidence} if replay_evidence else {}),
            "instructions": (
                "Return one id from each slot's list. Each id already includes its target. "
                "Start from team_plan and its one playbook. Commit to its speed plan. Never pair Tailwind and Trick Room. "
                "When using a hybrid mode, follow its execution rule. Verify every reference tactic against the live set and legal options. "
                "If the core cannot execute on this board, preserve its healthy members or take the best available endgame line. " + (
                    "Use speed_order for same-priority actions. Equal known speeds are ties. "
                    "A range_with_known_modifiers covers possible EV, IV, and nature builds under shown effects. "
                    "Treat overlapping ranges and unrevealed Speed boosts as uncertain. "
                    "Compare a speed setup with attacking, protecting, or pivoting. Pass on redundant setup if we already "
                    "move first unless the foe can flip the order or a healthy reserve gains a clear next-turn benefit. "
                    "For Trick Room, check which foes gain priority-bracket order too. If the payoff is in back, identify "
                    "how the reserve enters safely and compare next_turn_speed_setup_delta when lookahead has it. "
                    "When battle_lookahead is available, compare the worst replies and the resulting ally/foe HP. "
                    "Check target_immunity_risks for a likely immune switch-in or a wasted attack after an earlier KO. "
                    "Compare immune_switch_alternatives with the direct KO line. Weigh the visible board more heavily "
                    "when the possible reserve has not been seen in battle. "
                    "Compare stay and switch projections separately. A preferred_stay_in_ko marks a line that can "
                    "remove a foe before it acts on low modeled damage rolls if the attacks hit. "
                    "Use coverage, split targets, or pivot when that improves the pair. Double up if both hits are needed. "
                    "Opponent replies and switches are hypotheses. Pick the legal pair that best advances your plan. "
                    "Replay tendencies and unconfirmed replies estimate opponent behavior. Use live cards and options for legal moves, items, and stats. "
                    "Check KO and survival estimates, priority blockers, and the strongest opposing reply. "
                    "A support_adjustment comes from confirmed flinches, sleep turns, or blocked attacks. "
                    "Use it when denying that action advances this board. "
                    "Set slot_0 and slot_1 first. In reasoning_summary explain those exact options and targets in two short sentences. "
                    "Use the applicable composition phase plan when its required Pokemon and moves are present. "
                    "Choose the pair that best advances the next turn. Treat unrevealed targets, moves and reserve selections as uncertain. "
                    "Use waiting_evidence to check whether a full turn of Protect has a concrete payoff. "
                    "Check choice_protect_risk before selecting Protect. A Choice item can leave that slot locked into protection. "
                    "Keep pressure on the recovering target or let one partner attack while the threatened partner protects. "
                    "Check ally_spread_risk for the current ally and ally_switch_spread_risk for the incoming ally. "
                    "Preserve your partner after it acts. When a spread move can knock it out, choose a safer pair if one is available. "
                    "For regenerator_on_switch, compare healing the outgoing Pokémon and the incoming reserve's survival with the best stay-in line. "
                    "Use an Intimidate entry against useful physical targets when it is safe and no drop punisher benefits. "
                    "Plan the return switch or slow pivot only if the healed reserve can safely re-enter and create pressure or support. "
                    "Target only opponents with Parting Shot. Switch directly if no opponent is a good target. "
                    "Guide notes describe typical play. The live fields and listed legal moves decide this turn. "
                    if matchup_facts else "Use the active Pokémon, HP and field effects shown in the state. "
                ) + "Choose different reserves if both slots switch."
            ),
        },
        schema=object_schema({
            key: {"type": "integer", "enum": list(range(len(options)))}
            for key, options in answers.items()
        }),
        build=build,
        fallback=fallback,
    )


def create_agent(
    *, strategy_path: Path | None = None, record: bool = True, matchup_facts: bool = True,
    battle_lookahead: bool = True, use_replay_priors: bool = True,
    memory_directory: Path | None = None, evaluation_label: str | None = None,
    provider: LLMProvider | None = None, log_directory: Path | None = None, tournament_timing: bool = False,
) -> LLMAgent:
    load_dotenv()
    strategy_path = strategy_path or Path(__file__).with_name("pokemon_strategy.md")
    strategy = strategy_path.read_text(encoding="utf-8")
    directory = log_directory or Path(os.environ.get("ALLSPARK_DECISION_LOG_DIR") or "pokemon-traces")
    memory = memory_directory if memory_directory is not None else directory
    records = list(completed_records(memory, include_experiments=memory_directory is None)) if matchup_facts else []
    battle_policy = train_battle_policy(None, records=records) if matchup_facts else None
    replay_priors = load_replay_priors() if matchup_facts and use_replay_priors else {}
    lineup = PracticeLineup(None, memory_directory=memory, records=records, learn_opening_pick=True,
                            replay_priors=replay_priors) if matchup_facts else None
    history = {
        "completed_matches": len({row["match"] for row in records}),
        "completed_seat_records": len(records),
        "battle_training_seats": battle_policy.sample_count,
        "targeted_matchup_adjustments": len(battle_policy.matchup_adjustments),
        "observed_turn_adjustments": len(battle_policy.turn_adjustments),
        "support_adjustments": len(battle_policy.support_adjustments),
    } if battle_policy else {}
    adapters = {**pokemon.ADAPTERS, "doubles_turn": partial(
        numbered_doubles_choice, matchup_facts=matchup_facts, battle_policy=battle_policy, battle_lookahead=battle_lookahead,
        replay_priors=replay_priors,
    )}
    if matchup_facts:
        adapters["draft_pick"] = paired_draft_actions
    options = {"adapters": adapters, "pokemon_strategy": strategy,
               "pokemon_lineup": lineup, "pokemon_history": history, "tournament_timing": tournament_timing}
    provider = provider if provider is not None else provider_from_env()
    if record:
        return RecordingPokemonAgent(
            provider, directory, matchup_facts=matchup_facts, evaluation_label=evaluation_label, **options
        )
    return LLMAgent(provider, **options)


def create_tournament_agent() -> LLMAgent:
    """Run the evaluated Gemini configuration with a separate local trace directory."""
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY to the Gemini API key in .env.")
    traces = root / "pokemon-traces"
    checkpoint = traces / "checkpoints" / "pre-gemini-pokechamp-20261201"
    configured_memory = os.environ.get("ALLSPARK_TOURNAMENT_MEMORY")
    memory = Path(configured_memory).resolve() if configured_memory else (
        checkpoint if checkpoint.is_dir() else traces
    )
    if not memory.is_dir():
        raise RuntimeError(f"Tournament memory directory does not exist: {memory}")
    directory = Path(os.environ.get("ALLSPARK_DECISION_LOG_DIR") or traces / "tournament").resolve()
    if directory == memory:
        raise RuntimeError("Set the tournament trace directory to a different folder from tournament memory.")
    provider = OpenAIProvider(
        api_key,
        os.environ.get("OPENAI_MODEL") or "gemini-3.1-flash-lite",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        reasoning_effort=os.environ.get("OPENAI_REASONING_EFFORT") or None,
    )
    agent = create_agent(
        memory_directory=memory, log_directory=directory, provider=provider,
        evaluation_label="tournament-gemini-pokechamp",
        tournament_timing=True,
    )
    print(f"[pokemon tournament] {provider.model} with {agent._pokemon_history['completed_seat_records']} "
          f"completed seat records from {memory}")
    return agent
