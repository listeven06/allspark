"""Run the starter with the strategy in pokemon_strategy.md."""

from dataclasses import replace
from functools import partial
from itertools import product
import os
from pathlib import Path

from dotenv import load_dotenv

from examples.llm import pokemon
from examples.llm.base import InvalidChoice, object_schema
from examples.llm.pokemon_matchups import move_facts, ranked_attack_pairs, recent_immunities
from examples.llm.providers import provider_from_env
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
FOE_STATUS_MOVES = {"leechseed"}


def _species_id(name):
    return "".join(c for c in name.lower() if c.isalnum())


def _active_entry_turns(state):
    observation = state.raw.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("protocol_log"), list):
        return None, {}
    entries = {}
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
    return (turn, entries) if turn == observation.get("turn") else (None, {})


def numbered_doubles_choice(action, state, *, matchup_facts=True):
    choice = pokemon.doubles_choice(action, state)
    slots = []
    answers = {}
    filtered = False
    turn, entries = _active_entry_turns(state)
    observation = state.raw.get("observation")
    observation = observation if isinstance(observation, dict) else {}
    foes = observation.get("opponent_active_pokemon")
    foes = foes if isinstance(foes, list) else []
    conditions = observation.get("opponent_side_conditions") or ()
    wide_guard = isinstance(conditions, (dict, list, tuple)) and any(
        _species_id(condition) == "wideguard" for condition in conditions if isinstance(condition, str)
    )
    immunities = recent_immunities(observation.get("protocol_log"), observation.get("turn")) if matchup_facts else ()
    for slot in choice.prompt["slots"]:
        key = f"slot_{slot['slot']}"
        candidates = []
        partner_target = -2 if slot["slot"] == 0 else -1
        species = _species_id((slot.get("active") or {}).get("species") or "")
        position = "ab"[slot["slot"]]
        partner = choice.prompt["slots"][1 - slot["slot"]].get("active")
        matching_entries = [
            entries.get(side + position) for side in ("p1", "p2")
            if entries.get(side + position, (None, None))[0] == species
        ] if species else []
        fake_out_expired = turn is not None and bool(matching_entries) and all(
            entered is not None and turn > entered + 1 for _, entered in matching_entries
        )
        for option in slot["options"]:
            details = {k: v for k, v in option.items() if k not in ("option", "targets")}
            for target in option.get("targets") or [None]:
                target_id = target["target"] if isinstance(target, dict) else target
                label = target["is"] if isinstance(target, dict) else TARGET_POSITIONS.get(target, target)
                hits_partner = (
                    target_id == partner_target
                    and (
                        option.get("move_id") in FOE_STATUS_MOVES
                        or (
                            option.get("category", "").lower() in {"physical", "special"}
                            and option.get("move_id") not in ALLY_HEALING_ATTACKS
                        )
                    )
                )
                candidates.append((
                    hits_partner or (option.get("move_id") == "fakeout" and fake_out_expired),
                    {
                        **details,
                        "target": label,
                        **(move_facts(option, target_id, partner, foes, wide_guard, immunities) if matchup_facts else {}),
                    },
                    {"option": option["option"], "target": target_id},
                ))
        retained = [item for item in candidates if not item[0]] or candidates
        filtered |= len(retained) < len(candidates)
        available = [{"id": index, **details} for index, (_, details, _) in enumerate(retained)]
        answers[key] = [answer for _, _, answer in retained]
        slots.append({**slot, "options": available})

    def build(answer):
        selected = {}
        for key, options in answers.items():
            index = answer.get(key)
            if type(index) is not int or not 0 <= index < len(options):
                raise InvalidChoice(f"{key} must be a listed id from 0 to {len(options) - 1}")
            selected[key] = options[index]
        return choice.build(selected)

    def fallback():
        if not filtered:
            return choice.fallback()
        for first, second in product(answers["slot_0"], answers["slot_1"]):
            try:
                return choice.build({"slot_0": first, "slot_1": second})
            except InvalidChoice:
                continue
        return choice.fallback()

    ranked_pairs = ranked_attack_pairs(slots) if matchup_facts else []
    return replace(
        choice,
        prompt={
            "slots": slots,
            **({"ranked_attack_pairs": ranked_pairs} if ranked_pairs else {}),
            "instructions": (
                "Return one id from each slot's list. Each id already includes its target. " + (
                    "Compare the two choices as a turn. Use target HP, move power and type matchup "
                    "to judge likely knockouts. Type multipliers exclude abilities and are not damage estimates. "
                    "Check friendly fire and Wide Guard before choosing spread moves. "
                    "Start with ranked_attack_pairs when shown. Immune targets add zero pressure. "
                    "The score measures likely offensive pressure, not damage or knockout odds. "
                    "Choose unlisted pairs when a switch, support move, or knockout plan is better. "
                    if matchup_facts else "Use the active Pokémon, HP and field effects shown in the state. "
                ) + "Choose different reserves if both slots switch."
            ),
        },
        schema=object_schema({
            key: {"type": "integer", "enum": list(range(len(options)))}
            for key, options in answers.items()
        }, reasoning=False),
        build=build,
        fallback=fallback,
    )


def create_agent(
    *, strategy_path: Path | None = None, record: bool = True, matchup_facts: bool = True
) -> LLMAgent:
    load_dotenv()
    strategy_path = strategy_path or Path(__file__).with_name("pokemon_strategy.md")
    strategy = strategy_path.read_text(encoding="utf-8")
    adapters = {**pokemon.ADAPTERS, "doubles_turn": partial(numbered_doubles_choice, matchup_facts=matchup_facts)}
    options = {"adapters": adapters, "pokemon_strategy": strategy}
    directory = os.environ.get("ALLSPARK_DECISION_LOG_DIR")
    if record and directory:
        return RecordingPokemonAgent(
            provider_from_env(), Path(directory), matchup_facts=matchup_facts, **options
        )
    return LLMAgent(provider_from_env(), **options)
