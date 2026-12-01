"""Train small, bounded battle-policy adjustments from completed matches."""

from collections import defaultdict
from dataclasses import dataclass, field
import json
from pathlib import Path

from examples.llm.pokemon_turn_outcomes import CONTROL_MOVES, hp_band, support_outcomes


BOOST_STAT = {"calmmind": "spa", "nastyplot": "spa", "swordsdance": "atk", "dragondance": "atk",
              "quiverdance": "spa", "bulkup": "atk", "irondefense": "def"}


TRAINING_OUTCOMES = {"won": 1, "lost": 0, "drew": 0.5}


@dataclass(frozen=True)
class BattlePolicy:
    adjustments: dict[str, float]
    sample_count: int
    matchup_adjustments: dict[tuple[str, str, str], tuple[float, int]] = field(default_factory=dict)
    turn_adjustments: dict = field(default_factory=dict)
    support_adjustments: dict[tuple[str, str | None], tuple[float, int]] = field(default_factory=dict)


def completed_records(directory, *, include_experiments=False):
    """Read each finished seat once. Frozen checkpoints are always read directly."""
    if directory is None:
        return
    root = Path(directory)
    folders = [root]
    if include_experiments and root.is_dir():
        folders.extend(sorted(d for d in root.iterdir() if d.is_dir() and
                              (d.name.startswith("evaluation-") or "-diagnostic-" in d.name)))
    seen = set()
    for folder in folders:
        for path in sorted(folder.glob("practice-result-*.json")):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                identity = (row["match"], row["seat"])
                if (identity in seen or row.get("termination_reason") != "completed"
                        or row["outcome"] not in TRAINING_OUTCOMES or not isinstance(row["decisions"], list)):
                    continue
                seen.add(identity)
                yield row
            except (KeyError, OSError, ValueError, TypeError):
                continue


def matchup_key(user, move, target):
    if not all(isinstance(x, str) and x for x in (user, move, target)):
        return None
    return tuple("".join(c for c in x.lower() if c.isalnum()) for x in (user, move, target))


def observed_matchups(decision):
    board = (decision.get("comparison") or {}).get("observed_board")
    if not board or len(board) != 2:
        return
    allies, foes = board
    for i, ally in enumerate(allies):
        action = decision.get("action", {}).get(f"slot_{i}", {})
        target = action.get("target")
        if not ally or target not in (1, 2) or target > len(foes) or not foes[target - 1]:
            continue
        key = matchup_key(ally.get("species"), action.get("move_id"), foes[target - 1].get("species"))
        if key:
            yield key


def train_battle_policy(directory, *, records=None, include_experiments=False):
    observations = defaultdict(list)
    matchups = defaultdict(list)
    outcomes = []
    turn_samples = defaultdict(list)
    support_samples = defaultdict(list)
    for row in completed_records(directory, include_experiments=include_experiments) if records is None else records:
        outcome = TRAINING_OUTCOMES[row["outcome"]]
        features = {feature for decision in row["decisions"] for feature in decision.get("features", ())
                    if isinstance(feature, str)}
        for key in {key for d in row["decisions"] if d.get("phase") == "moving" for key in observed_matchups(d)}:
            matchups[key].append(outcome)
        per_seat_support = defaultdict(list)
        samples = row.get("support_outcomes")
        if samples is None:
            samples = support_outcomes(row["decisions"], row.get("seat"))
        for sample in samples:
            value = min(2, sample.get("actions_denied", sample.get("attacks_blocked", 0)))
            move, species = sample["move"], sample["target"]
            per_seat_support[move, None].append(value)
            if species:
                per_seat_support[move, species.lower().replace("-", "").replace(" ", "")].append(value)
        for key, values in per_seat_support.items():
            support_samples[key].append(sum(values) / len(values))
        per_seat = defaultdict(list)
        for decision in row["decisions"]:
            for slot, observed in decision.get("turn_outcomes", {}).items():
                pick = decision["move_predictions"][slot]
                if pick["move"] in CONTROL_MOVES:
                    continue
                key = (*matchup_key(pick["user"], pick["move"], pick["foe"]), hp_band(pick["target_hp"]))
                utility = observed["damage"] + 0.35 * observed["ko"] - observed["recoil"]
                if pick["safer_ko_moves"] and observed["recoil"] > 0:
                    # The alternative is a forecast, so give it no positive outcome label.
                    utility = min(utility, .35 - observed["recoil"])
                per_seat[key].append(utility)
        for key, values in per_seat.items():
            turn_samples[key].append(sum(values) / len(values))
        if not features:
            continue
        outcomes.append(outcome)
        # One vote per feature per seat, even when that seat repeats a move.
        for feature in features:
            observations[feature].append(outcome)
    # Shrink toward zero until evidence repeats in independent seat records.
    turn_adjustments = {
        key: (round(max(-10, min(10, 32 * (sum(v) - .35 * len(v)) / (len(v) + 6))), 2), len(v))
        for key, v in turn_samples.items() if len(v) >= 2
    }
    support_adjustments = {
        key: (round(max(-8, min(14, 40 * (sum(v) - .35 * len(v)) / (len(v) + 8))), 2), len(v))
        for key, v in support_samples.items() if len(v) >= 2
    }
    if not outcomes or min(outcomes) == max(outcomes):
        return BattlePolicy({}, len(outcomes), turn_adjustments=turn_adjustments, support_adjustments=support_adjustments)
    baseline = sum(outcomes) / len(outcomes)
    adjustments = {
        feature: round(max(-25, min(25, 60 * (sum(results) - baseline * len(results)) / (len(results) + 6))), 2)
        for feature, results in observations.items() if len(results) >= 4
    }
    matchup_adjustments = {
        key: (round(30 * (sum(results) - baseline * len(results)) / (len(results) + 10), 2), len(results))
        for key, results in matchups.items() if len(results) >= 4
    }
    return BattlePolicy(adjustments, len(outcomes), matchup_adjustments, turn_adjustments, support_adjustments)



def match_learning_report(record, previous_records, *, frozen=False):
    """Explain this seat's evidence and isolate its impact on the next fit."""
    decisions = record["decisions"]
    attacks = [effect for decision in decisions for effect in decision.get("turn_outcomes", {}).values()]
    support = record.get("support_outcomes", ())
    evidence = {
        "attacks_with_outcomes": len(attacks),
        "knockouts": sum(effect["ko"] for effect in attacks),
        "recoil_events": sum(effect["recoil"] > 0 for effect in attacks),
        "opposing_actions_denied": sum(effect.get("actions_denied", 0) or 0 for effect in support),
        "attacks_blocked": sum(effect.get("attacks_blocked", 0) for effect in support),
        "review_flags": sorted({tag for decision in decisions for tag in decision.get("error_tags", ())}),
    }
    support_highlights = [
        {"turn": item.get("turn"), "move": item["move"], "target": item.get("target"),
         "actions_denied": item.get("actions_denied", 0), "attacks_blocked": item.get("attacks_blocked", 0)}
        for item in support if item.get("actions_denied") or item.get("attacks_blocked")
    ]
    report = {"evidence": evidence, "score_changes": [], "support_highlights": support_highlights}
    status = "frozen" if frozen else "eligible" if record["termination_reason"] == "completed" else "incomplete"
    report["training_status"] = status
    if status == "eligible":
        # Exclude this seat before fitting so retries and the other worker do not get credit here.
        identity = record["match"], record["seat"]
        previous = [row for row in previous_records if (row["match"], row["seat"]) != identity]
        before = train_battle_policy(None, records=previous)
        after = train_battle_policy(None, records=[*previous, record])
        report["training_seats_before"] = before.sample_count
        report["training_seats_after"] = after.sample_count
        changes = []
        for field in ("adjustments", "matchup_adjustments", "turn_adjustments", "support_adjustments"):
            old, new = getattr(before, field), getattr(after, field)
            for key in sorted(old.keys() | new.keys(), key=str):
                old_value, new_value = old.get(key, 0), new.get(key, 0)
                old_score = old_value[0] if isinstance(old_value, tuple) else old_value
                new_score = new_value[0] if isinstance(new_value, tuple) else new_value
                if old_score != new_score:
                    label = list(key) if isinstance(key, tuple) else [key]
                    changes.append({"type": field, "decision": label, "before": old_score, "after": new_score})
        report["score_changes"] = sorted(changes, key=lambda row: -abs(row["after"] - row["before"]))
        comp = record.get("composition_pool") or {}
        if comp.get("composition") and comp.get("band"):
            samples = sum((row.get("composition_pool") or {}).get("composition") == comp["composition"]
                          and (row.get("composition_pool") or {}).get("band") == comp["band"] for row in previous)
            report["composition_evidence"] = {"composition": comp["composition"], "counter_situation": comp["band"],
                                              "previous_seats": samples, "seats_after": samples + 1}

    counters = (
        ("attacks_with_outcomes", "attack outcome", "attack outcomes"),
        ("knockouts", "KO", "KOs"),
        ("recoil_events", "recoil event", "recoil events"),
        ("opposing_actions_denied", "opposing action denied", "opposing actions denied"),
        ("attacks_blocked", "attack blocked", "attacks blocked"),
    )
    counts = [f"{evidence[key]} {singular if evidence[key] == 1 else plural}" for key, singular, plural in counters]
    text = "Observed " + ", ".join(counts[:-1]) + ", and " + counts[-1] + "."
    if support_highlights:
        item = support_highlights[0]
        move = {"fakeout": "Fake Out", "spore": "Spore", "sleeppowder": "Sleep Powder"}.get(item["move"], item["move"].capitalize())
        if item["actions_denied"]:
            target = (item["target"] or "the target").capitalize()
            if item["move"] == "fakeout":
                text += f" {move} denied {target} an action on turn {item['turn']}."
            else:
                text += f" {move} on turn {item['turn']} caused {target} to miss {item['actions_denied']} action(s)."
        else:
            text += f" {move} blocked {item['attacks_blocked']} attack(s) on turn {item['turn']}."
    if status == "frozen":
        text += " This evaluation used frozen training data."
    elif status == "incomplete":
        text += " The match ended early, so this seat is excluded from learning."
    elif report["score_changes"]:
        top = report["score_changes"][0]
        label = " / ".join(part.replace("_", " ") for part in top["decision"] if part)
        text += (f" Updated {len(report['score_changes'])} battle scores. Biggest change: "
                 f"{label} from {top['before']:+.2f} to {top['after']:+.2f}.")
    else:
        text += " Battle scores stayed the same after refitting with this seat."
    if "composition_evidence" in report:
        comp = report["composition_evidence"]
        text += (f" {comp['composition']} now has {comp['seats_after']} seat records for "
                 f"{comp['counter_situation'].replace('_', ' ')}.")
    if evidence["review_flags"]:
        text += " Review " + ", ".join(tag.replace("_", " ") for tag in evidence["review_flags"]) + "."
    report["summary"] = text
    return report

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
