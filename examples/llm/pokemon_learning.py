"""Train small, bounded battle-policy adjustments from completed matches."""

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path


BOOST_STAT = {"calmmind": "spa", "nastyplot": "spa", "swordsdance": "atk", "dragondance": "atk",
              "quiverdance": "spa", "bulkup": "atk", "irondefense": "def"}


TRAINING_OUTCOMES = {"won": 1, "lost": 0, "drew": 0.5}


@dataclass(frozen=True)
class BattlePolicy:
    adjustments: dict[str, float]
    sample_count: int


def train_battle_policy(directory):
    if directory is None:
        return BattlePolicy({}, 0)
    observations = defaultdict(list)
    outcomes = []
    directory = Path(directory)
    paths = sorted(directory.glob("practice-result-*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in paths[:200]:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("termination_reason") != "completed":
                continue
            outcome = TRAINING_OUTCOMES[row["outcome"]]
            features = {
                feature for decision in row["decisions"] for feature in decision.get("features", ())
                if isinstance(feature, str)
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if not features:
            continue
        outcomes.append(outcome)
        # One vote per feature per seat, even when that seat repeats a move.
        for feature in features:
            observations[feature].append(outcome)
    if not outcomes or min(outcomes) == max(outcomes):
        return BattlePolicy({}, len(outcomes))
    baseline = sum(outcomes) / len(outcomes)
    adjustments = {
        feature: round(max(-25, min(25, 60 * (sum(results) - baseline * len(results)) / (len(results) + 6))), 2)
        for feature, results in observations.items() if len(results) >= 4
    }
    return BattlePolicy(adjustments, len(outcomes))


def battle_feature(option, slot):
    """Describe an action in the context where the score can reuse it."""
    stages = slot.get("stat_stages", {})
    if option["type"] == "switch":
        attack_stat = slot.get("main_attack_stat")
        if stages.get(attack_stat, 0) < 0:
            return "switch_to_reset_offense"
        return "ordinary_switch"
    if option["type"] != "move":
        return None
    if option.get("status_target") is not None:
        return "status_control"
    move = option.get("move_id")
    if move in BOOST_STAT:
        return "stat_setup"
    if move in {"reflect", "lightscreen", "auroraveil", "tailwind", "trickroom"}:
        return "field_setup"
    if move in {"protect", "detect", "followme", "ragepowder"}:
        return "defensive_support"
    if option.get("has_priority"):
        return "priority_attack"
    if option.get("attack_stage_multiplier", 1) < 1:
        return "attack_through_drop"
    if option.get("foe_matchups"):
        return "direct_attack"
    return None


def risky_move_plan(option, partner):
    """Describe whether the partner can cover one immediate counterattack."""
    if not option.get("risk_after_move"):
        return None
    move = partner.get("move_id")
    if move == "fakeout" and partner.get("fresh_entry") and any(
        target.get("can_flinch") and target.get("type_multiplier")
        and target.get("position") != option.get("target_position")
        for target in partner.get("foe_matchups", ())
    ):
        return "risky_attack_with_cover"
    if move == "followme":
        return "risky_attack_with_cover"
    if move in {"spore", "sleeppowder", "hypnosis"} and partner.get("status_target") and (
        partner.get("target_position") != option.get("target_position")
        and not partner["status_target"].get("shown_faster")
    ):
        return "risky_attack_with_cover"
    return "risky_attack_without_cover"


def chosen_features(slots, decision):
    if not isinstance(decision, dict) or decision.get("type") != "doubles_turn":
        return []
    features = set()
    selected = []
    for slot in slots:
        action = decision[f"slot_{slot['slot']}"]
        for option in slot["options"]:
            if action["type"] != option["type"]:
                continue
            if action["type"] == "move" and (
                option.get("move_id") != action.get("move_id")
                or (option.get("target_position") or 0) != action.get("target", 0)
            ):
                continue
            if action["type"] == "switch" and option.get("species") != action.get("species"):
                continue
            feature = battle_feature(option, slot)
            if feature:
                features.add(feature)
            selected.append(option)
            break
    if len(selected) == 2:
        features.update(plan for main, partner in (selected, selected[::-1])
                        if (plan := risky_move_plan(main, partner)))
    return sorted(features)
