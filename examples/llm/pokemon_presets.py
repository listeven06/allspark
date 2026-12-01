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


def preset_card(name, live_cards=None):
    key = species_id(name)
    stored = TEAM_SHEET.get(key, {})
    live = (live_cards or {}).get(key, {})
    if live.get("card_id") and live["card_id"] != stored.get("card_id"):
        stored = {}
    moves = preset_move_names(live)
    stored_moves = preset_move_names(stored)
    known = {species_id(move) for move in stored_moves}
    if len(moves) == 4 or any(species_id(move) not in known for move in moves):
        stored_moves = moves
    return {**stored, **{key: value for key, value in live.items() if value is not None}, "moves": stored_moves}


def trick_room_setters(team, live_cards=None):
    return [name for name in team if any(species_id(move) == "trickroom"
                                         for move in preset_card(name, live_cards)["moves"])]
