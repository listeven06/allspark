"""Select practice leads from revealed sets and previous opponent openings."""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path


SUPPORT_MOVES = {
    "fakeout", "followme", "ragepowder", "helpinghand", "tailwind", "trickroom",
    "spore", "thunderwave", "willowisp", "reflect", "lightscreen", "auroraveil",
    "taunt", "encore", "quash", "wideguard", "quickguard", "coaching",
    "snarl", "icywind", "electroweb", "strugglebug",
}
DEFENSIVE_MOVES = {"protect", "detect", "recover", "rest", "substitute"}
SUPPORT_ABILITIES = {"prankster", "intimidate", "psychicsurge", "friendguard", "telepathy"}


def species_id(value):
    return "".join(char for char in value.lower() if char.isalnum())


def card_role(card):
    """Classify the revealed set from its moves and offensive investment."""
    moves = {species_id(move) for move in card.get("moves", ()) if isinstance(move, str)}
    ability = species_id(str(card.get("ability", "")))
    utility = len(moves & SUPPORT_MOVES) + int(ability in SUPPORT_ABILITIES)
    attacks = len(moves - SUPPORT_MOVES - DEFENSIVE_MOVES)
    evs = card.get("evs") or {}
    atk = evs.get("atk", 0) if isinstance(evs, dict) else 0
    spa = evs.get("spa", 0) if isinstance(evs, dict) else 0
    attacker = attacks >= 2 or bool(attacks and max(atk, spa) >= 100)
    investment = "physical" if atk > spa else "special" if spa > atk else None
    return attacker, attacks, utility, investment


def _load_openings(directory):
    openings = Counter()
    if directory is None:
        return openings
    paths = sorted(directory.glob("openings-*.json"), key=lambda path: path.name, reverse=True)[:200]
    for path in paths:
        try:
            leads = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(leads, list) and len(leads) == 2 and all(isinstance(item, str) for item in leads):
            openings[tuple(sorted(map(species_id, leads)))] += 1
    return openings


class PracticeLineup:
    def __init__(self, directory):
        self.cards = {}
        self.directory = Path(directory) if directory else None
        self.openings = _load_openings(self.directory)
        self.recorded = False

    def observe(self, observation):
        if not isinstance(observation, dict):
            return
        rosters = observation.get("rosters")
        groups = [observation.get(key) for key in ("available_cards", "your_roster", "opponent_roster")]
        if isinstance(rosters, dict):
            groups.extend(rosters.values())
        for cards in groups:
            for card in cards if isinstance(cards, list) else ():
                if isinstance(card, dict) and isinstance(card.get("species"), str):
                    card_id = species_id(card["species"])
                    self.cards[card_id] = {**self.cards.get(card_id, {}), **card}

    def choose(self, roster, observation, seat=None):
        observation = observation if isinstance(observation, dict) else {}
        opponent = observation.get("opponent_roster")
        if not isinstance(opponent, list) and seat in (0, 1):
            rosters = observation.get("rosters")
            if isinstance(rosters, dict):
                opponent = rosters.get(f"p{2 - seat}", rosters.get(str(1 - seat)))
        opponent_ids = {
            species_id(name)
            for entry in opponent if isinstance((name := entry.get("species") if isinstance(entry, dict) else entry), str)
        } if isinstance(opponent, list) else set()
        predicted = max(
            (pair for pair in self.openings if set(pair) <= opponent_ids),
            key=self.openings.get, default=None,
        )
        threats = predicted or opponent_ids
        expected_intimidate = any(
            species_id(str(self.cards.get(name, {}).get("ability", ""))) == "intimidate" for name in threats
        )

        def roles(name):
            card = self.cards.get(species_id(name), {})
            attacker, attacks, utility, investment = card_role(card)
            preference = (investment == "special") - (investment == "physical") if expected_intimidate and attacker else 0
            return attacker, attacks, utility, preference

        def score(pair):
            first, second = map(roles, pair)
            return max(
                (main[0], bool(support[2]), main[3], main[1] + support[2], main[1])
                for main, support in ((first, second), (second, first))
            )

        leads = list(max(combinations(roster, 2), key=score))
        return {"type": "select_lineup", "bring": leads + [name for name in roster if name not in leads][:2], "leads": leads}

    def record_opening(self, observation, match_name):
        if self.directory is None or self.recorded or not isinstance(observation, dict) or observation.get("turn") != 1:
            return
        foes = observation.get("opponent_active_pokemon")
        if not isinstance(foes, list) or len(foes) != 2:
            return
        leads = [foe.get("species") for foe in foes if isinstance(foe, dict)]
        if len(leads) != 2 or not all(isinstance(lead, str) and lead for lead in leads):
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / f"openings-{match_name}.json").write_text(json.dumps(leads), encoding="utf-8")
        except OSError:
            return
        self.recorded = True
