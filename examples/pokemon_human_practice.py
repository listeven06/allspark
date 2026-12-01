"""Play one Pokémon Testing seat through a local terminal and log the game for learning."""

import json
import os
from pathlib import Path
from time import monotonic, sleep, time
from uuid import uuid4

from examples.llm.base import InvalidChoice
from examples.llm.pokemon import lineup_choice
from examples.smoke_agent import create_practice_agent


PRACTICE_SECONDS = {"draft": 12, "team_preview": 65, "moving": 35}


def _directory():
    return Path(os.getenv("ALLSPARK_DECISION_LOG_DIR") or "pokemon-traces") / "human-practice"


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _index(text, count):
    index = int(text) - 1
    if not 0 <= index < count:
        raise ValueError(f"Choose a number from 1 to {count}.")
    return index


def _manual_request(state, choice):
    if state.phase == "draft":
        legal = state.legal_actions

        def build(selection):
            if len(selection) != 1:
                raise ValueError("Enter one draft number.")
            return legal[_index(selection[0], len(legal))]

        return {"options": [action.label or action.action_id for action in legal]}, build
    if state.phase == "team_preview":
        template = lineup_choice(state.legal_actions[0], state)
        roster = template.prompt["roster"]

        def build(selection):
            selected = [roster[_index(item, len(roster))] for item in selection]
            return template.build({"bring": selected, "leads": selected[:2]})

        return {"options": roster}, build
    if choice is None:
        raise ValueError("This decision does not have a numbered doubles action.")

    def build(selection):
        if len(selection) != 2:
            raise ValueError("Enter one option number per slot.")
        return choice.build({f"slot_{i}": _index(item, len(choice.prompt["slots"][i]["options"]))
                             for i, item in enumerate(selection)})

    def show(option):
        if option["type"] == "move":
            return (option["move_id"] + (f" → {option['target']}" if option.get("target_position") not in (None, 0) else ""))
        return f"Switch to {option['species']}" if option["type"] == "switch" else "Pass"

    return {"slots": [{"active": {field: (slot.get("active") or {}).get(field)
                                 for field in ("species", "current_hp_fraction", "status")},
                      "options": [show(option) for option in slot["options"]]} for slot in choice.prompt["slots"]],
            "opponents": [{"species": mon.get("species"), "hp": mon.get("current_hp_fraction")}
                          for mon in choice.prompt.get("opponent_active", ()) if mon],
            "field": [effect for effect in (choice.prompt.get("weather"), choice.prompt.get("terrain"),
                       "Trick Room" if choice.prompt.get("speed_order", {}).get("trick_room") else None) if effect]}, build


def _choose(state, context, fallback, choice):
    display, build = _manual_request(state, choice)
    directory = _directory()
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    request = directory / f"request-{identifier}.json"
    response = directory / f"answer-{identifier}.json"
    seconds = PRACTICE_SECONDS.get(state.phase, 35)
    deadline = monotonic() + seconds
    display.update(phase=state.phase, turn=(state.raw.get("observation") or {}).get("turn"), expires=time() + seconds)
    _write(request, display)
    try:
        while monotonic() < deadline:
            try:
                selection = json.loads(response.read_text(encoding="utf-8"))
            except FileNotFoundError:
                sleep(.12)
                continue
            response.unlink(missing_ok=True)
            if monotonic() >= deadline:
                break
            try:
                return build(selection.split()), "human"
            except (InvalidChoice, ValueError, AttributeError) as error:
                _write(request, {**display, "error": str(error)})
        return fallback, "human_timeout"
    finally:
        request.unlink(missing_ok=True)
        response.unlink(missing_ok=True)


def create_agent():
    seat = os.getenv("ALLSPARK_HUMAN_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_HUMAN_SEAT must be 1 or 2.")
    selected = None

    def play(state, context):
        nonlocal selected
        if context.tournament_id is not None or context.game_type != "pokemon_vgc_doubles_draft" or context.seat_position not in (0, 1):
            raise ValueError("Human practice supports only Pokémon VGC Testing matches with a known seat.")
        if selected is None:
            human = context.seat_position == int(seat) - 1
            selected = create_practice_agent(battle_lookahead=not human, choose_override=_choose if human else None)
        return selected(state, context)

    def observe_final_state(state):
        if selected is not None:
            selected.observe_final_state(state)

    def on_match_end(outcome, context, reason):
        if selected is not None:
            selected.on_match_end(outcome, context, reason)

    play.observe_final_state = observe_final_state
    play.on_match_end = on_match_end
    return play


def main():
    directory = _directory()
    seen = {}
    print("Waiting for your Pokémon practice seat. Press Ctrl+C to exit.", flush=True)
    try:
        while True:
            for request in sorted(directory.glob("request-*.json")):
                try:
                    modified = request.stat().st_mtime_ns
                    if seen.get(request) == modified:
                        continue
                    display = json.loads(request.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    continue
                seen[request] = modified
                if time() >= display["expires"]:
                    continue
                if display.get("error"):
                    print(display["error"])
                print(f"\n{display['phase']} · about {max(0, int(display['expires'] - time()))} seconds left")
                if "options" in display:
                    for i, option in enumerate(display["options"], 1):
                        print(f"{i}. {option}")
                    prompt = "Pick one number: " if display["phase"] == "draft" else "Enter four numbers, leads first: "
                else:
                    print("Opponents", ", ".join(f"{mon['species']} ({mon['hp']:.0%})" if isinstance(mon['hp'], (int, float))
                                                else mon['species'] for mon in display["opponents"]))
                    if display["field"]:
                        print("Field", ", ".join(display["field"]))
                    for i, slot in enumerate(display["slots"], 1):
                        active = slot["active"]
                        hp = active["current_hp_fraction"]
                        health = f" · {hp:.0%}" if isinstance(hp, (int, float)) else ""
                        status = f" · {active['status']}" if active["status"] else ""
                        print(f"Slot {i} · {active['species'] or 'empty'}{health}{status}")
                        for j, option in enumerate(slot["options"], 1):
                            print(f"  {j}. {option}")
                    prompt = "Enter two option numbers, slot 1 first: "
                selection = input(prompt).strip()
                if time() >= display["expires"] or not request.is_file():
                    print("The decision expired. The agent used the practice fallback.")
                    continue
                _write(request.with_name(request.name.replace("request-", "answer-", 1)), selection)
            sleep(.15)
    except (KeyboardInterrupt, EOFError):
        return


if __name__ == "__main__":
    main()
