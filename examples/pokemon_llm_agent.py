"""Run the starter with the strategy in pokemon_strategy.md."""

from dataclasses import replace
import os
from pathlib import Path

from dotenv import load_dotenv

from examples.llm import pokemon
from examples.llm.base import InvalidChoice, object_schema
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


def numbered_doubles_choice(action, state):
    choice = pokemon.doubles_choice(action, state)
    slots = []
    answers = {}
    for slot in choice.prompt["slots"]:
        key = f"slot_{slot['slot']}"
        available = []
        answers[key] = []
        for option in slot["options"]:
            details = {k: v for k, v in option.items() if k not in ("option", "targets")}
            for target in option.get("targets") or [None]:
                target_id = target["target"] if isinstance(target, dict) else target
                label = target["is"] if isinstance(target, dict) else TARGET_POSITIONS.get(target, target)
                available.append({"id": len(available), **details, "target": label})
                answers[key].append({"option": option["option"], "target": target_id})
        slots.append({**slot, "options": available})

    def build(answer):
        selected = {}
        for key, options in answers.items():
            index = answer.get(key)
            if type(index) is not int or not 0 <= index < len(options):
                raise InvalidChoice(f"{key} must be a listed id from 0 to {len(options) - 1}")
            selected[key] = options[index]
        return choice.build(selected)

    return replace(
        choice,
        prompt={
            "slots": slots,
            "instructions": (
                "Return one id from each slot's list. Each id already includes its target. "
                "Use the active Pokémon, HP and field effects shown in the state. "
                "Choose different reserves if both slots switch."
            ),
        },
        schema=object_schema({
            key: {"type": "integer", "enum": list(range(len(options)))}
            for key, options in answers.items()
        }, reasoning=False),
        build=build,
    )


def create_agent(*, strategy_path: Path | None = None, record: bool = True) -> LLMAgent:
    load_dotenv()
    strategy_path = strategy_path or Path(__file__).with_name("pokemon_strategy.md")
    strategy = strategy_path.read_text(encoding="utf-8")
    adapters = {**pokemon.ADAPTERS, "doubles_turn": numbered_doubles_choice}
    options = {"adapters": adapters, "pokemon_strategy": strategy}
    directory = os.environ.get("ALLSPARK_DECISION_LOG_DIR")
    if record and directory:
        return RecordingPokemonAgent(provider_from_env(), Path(directory), **options)
    return LLMAgent(provider_from_env(), **options)
