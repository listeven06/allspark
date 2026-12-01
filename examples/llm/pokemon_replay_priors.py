"""Opponent tendencies from rated VGC replays. Live presets define legality."""

from functools import lru_cache
import json
from pathlib import Path

from examples.llm.pokemon_presets import species_id


ACTION_KINDS = {
    "protect": {"protect", "detect", "spikyshield", "burningbulwark", "wideguard", "quickguard"},
    "speed_control": {"tailwind", "trickroom", "icywind", "electroweb", "thunderwave"},
    "redirection": {"followme", "ragepowder"},
    "disruption": {"fakeout", "spore", "sleeppowder", "taunt", "encore", "willowisp", "yawn", "partingshot"},
    "setup": {"swordsdance", "dragondance", "calmmind", "nastyplot", "bulkup", "irondefense", "reflect", "lightscreen"},
    "switch": {"switch"},
}
KINDS_BY_MOVE = {move: kind for kind, moves in ACTION_KINDS.items() for move in moves}


def action_kind(move):
    return KINDS_BY_MOVE.get(move, "other_move")


@lru_cache(maxsize=1)
def load_replay_priors():
    path = Path(__file__).with_name("pokemon_vgc_replay_priors.json")
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def replay_leads(priors, roster, limit=3):
    matches = [(count, tuple(key.split("/"))) for key, count in priors.get("leads", {}).items()
               if set(key.split("/")) <= roster]
    return [pair for _, pair in sorted(matches, key=lambda row: (-row[0], row[1]))[:limit]]


def replay_weight(priors, phase, species, move, target=""):
    """Smoothed tendencies for hypothetical actions already allowed by the current set."""
    actions = priors.get("action_kinds", {}).get(phase, {})
    generic = (actions.get(action_kind(move), 0) + 1) / (sum(actions.values()) + len(ACTION_KINDS) + 1)
    observed = priors.get("moves", {}).get(f"{phase}/{species}", {})
    samples = sum(observed.values())
    move_rate = (observed.get(move, 0) + 8 * generic) / (samples + 8)
    context = priors.get("targets", {}).get(f"{phase}/{species}/{move}", {})
    target_adjustment = (context.get(target, 0) + 4) / (sum(context.values()) + 8) if target and context else .5
    return .20 + .80 * move_rate * (target_adjustment + .5)


def inferred_replies(priors, phase, species, confirmed, supported):
    if len(confirmed) >= 4:
        return []
    observed = priors.get("moves", {}).get(f"{phase}/{species}", {})
    candidates = [(count, move) for move, count in observed.items() if count >= 3 and move in supported and move not in confirmed]
    return [move for _, move in sorted(candidates, key=lambda row: (-row[0], row[1]))[:2]]


def replay_context(priors, phase, foes, known_moves, inferred=None):
    if not priors:
        return {}
    context = {"source": priors["source"], "training_matches": sum(priors["matches_by_format"].values()), "opponent_moves": {}}
    for foe in foes:
        if not foe or not foe.get("species") or foe.get("fainted"):
            continue
        species = species_id(foe["species"])
        observed = priors["moves"].get(f"{phase}/{species}", {})
        compatible = {move: count for move, count in observed.items() if move in known_moves.get(species, ())}
        if compatible:
            context["opponent_moves"][foe["species"]] = dict(sorted(compatible.items(), key=lambda row: -row[1])[:3])
        else:
            context["opponent_moves"][foe["species"]] = {"use_general_doubles_tendencies": True}
        if guesses := (inferred or {}).get(species):
            context["opponent_moves"][foe["species"]]["unconfirmed_reply_moves"] = guesses
    if any(entry.get("use_general_doubles_tendencies") for entry in context["opponent_moves"].values()):
        context["general_action_counts"] = priors.get("action_kinds", {}).get(phase, {})
    return context
