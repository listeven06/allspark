"""Fixed draft cards captured from the server's 48-card roster."""

import json
from pathlib import Path


def species_id(value):
    return "".join(char for char in value.lower() if char.isalnum())


def preset_move_names(card):
    moves = []
    for move in card.get("moves") or ():
        if isinstance(move, dict):
            move = move.get("name") or move.get("move_id") or move.get("id")
        if isinstance(move, str) and move:
            moves.append(move)
    return moves


TEAM_SHEET = {
    species_id(card["species"]): card
    for card in json.loads(Path(__file__).with_name("pokemon_team_sheet.json").read_text(encoding="utf-8"))
}


class LivePresetCards(dict):
    """Remember whether the live server contradicts the reference roster."""

    use_team_sheet = True

    def check(self, card):
        stored = TEAM_SHEET.get(species_id(card["species"]), {})
        if card.get("card_id") and card["card_id"] != stored.get("card_id"):
            self.use_team_sheet = False
            return
        if len(preset_move_names(card)) != 4:
            return
        if not stored or any(card.get(key) is not None and card[key] != stored.get(key)
                             for key in ("nature", "ability", "item", "level", "evs", "ivs")):
            self.use_team_sheet = False
        elif set(map(species_id, preset_move_names(card))) != set(map(species_id, stored["moves"])):
            self.use_team_sheet = False


def preset_card(name, live_cards=None):
    key = species_id(name)
    stored = TEAM_SHEET.get(key, {}) if getattr(live_cards, "use_team_sheet", True) else {}
    live = (live_cards or {}).get(key, {})
    if live.get("card_id") and live["card_id"] != stored.get("card_id"):
        stored = {}
    moves = preset_move_names(live)
    stored_moves = preset_move_names(stored)
    known = {species_id(move) for move in stored_moves}
    if len(moves) == 4 or any(species_id(move) not in known for move in moves):
        stored_moves = moves
    return {**stored, **{key: value for key, value in live.items() if value is not None}, "moves": stored_moves}


SPEED_SETUP = {"trickroom", "tailwind"}
TRICK_ROOM_ATTACKERS = {"torkoal", "ursaluna"}


def speed_setup(moves):
    return SPEED_SETUP.intersection(map(species_id, moves))


def fits_speed_plan(name, moves, mode):
    modes = speed_setup(moves)
    return (not modes or mode in modes) and not (mode == "tailwind" and species_id(name) in TRICK_ROOM_ATTACKERS)


def speed_plan(team, cards=None):
    """Preserve the first verified single-mode setter in the roster order."""
    for name in team:
        modes = speed_setup(preset_card(name, cards)["moves"])
        if len(modes) == 1:
            return next(iter(modes))
    return None


def trick_room_setters(team, live_cards=None):
    return [name for name in team if "trickroom" in speed_setup(preset_card(name, live_cards)["moves"])]
