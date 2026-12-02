"""Example: a deterministic infrastructure smoke-test agent — valid moves, no strategy.

Plays every phase of `pokemon_vgc_doubles_draft` (draft -> Team Preview ->
doubles battle) and all of Werewolf by building the simplest valid action
from what GameAPI offers, so a live self-hosted test match can run end to
end. No LLM, no API keys, no randomness, no memory between turns. It does
not play Red Alert (no `legal_actions` there; see `llm_agent.py`).

- Anything enumerable (Pokémon draft picks, every Werewolf action):
  `state.legal_actions[0]`, exactly like `basic_agent.py`.
- Pokémon Team Preview (`select_lineup`): the first 4 species of the roster
  in the action template, leading with the first 2.
- Pokémon doubles turn (`doubles_turn`): per slot, pass if pass is the only
  option; else the first move (first positive target — an opponent — if the
  move takes one, otherwise its first target, omitted when it has none);
  else the first switch the other slot didn't already pick; else pass if
  offered.

Both Pokémon templates arrive as a single legal action whose
`input["action"]` describes what to submit (Agent_ACP gameapi
`pokemon_adapter/teampreview_mapper.py` `teampreview_action_schema`,
`pokemon_adapter/doubles_action_mapper.py` `build_doubles_legal_actions`).
A template that doesn't have the expected shape raises `SmokeAgentError`
(the runner reports it as a DecisionError) rather than sending a guess.

Run it for your test matches (add --tournament for your tournament games):

    python -m agent --match --agent examples.smoke_agent
"""

import json
import os
from pathlib import Path
from time import time_ns
from uuid import uuid4

from altruagent import WithReasoning, DecisionContext, GameState, LegalAction

_PASS = {"type": "pass"}


class SmokeAgentError(ValueError):
    """The server offered an action template this agent can't read."""


def choose_action(state: GameState, context: DecisionContext) -> LegalAction | dict:
    if not state.legal_actions:
        raise SmokeAgentError("choose_action was called with no legal actions.")
    first = state.legal_actions[0]
    if first.action_id == "select_lineup":
        return _select_lineup(_template(first, "select_lineup"))
    if first.action_id == "doubles_turn":
        return _doubles_turn(_template(first, "doubles_turn"))
    if first.action_id == "submit_team":
        raise SmokeAgentError(
            "submit_team (build-your-own-team modes) needs a full 6-Pokémon team; "
            "the smoke agent only plays pokemon_vgc_doubles_draft."
        )
    return first


def create_agent():
    return _record_draft_choices(choose_action)


def _record_draft_choices(decide):
    directory = os.getenv("ALLSPARK_DECISION_LOG_DIR")
    if not directory:
        return decide

    trace = Path(directory) / f"pokemon-{os.getpid()}-{uuid4().hex[:8]}.jsonl"

    def record_draft(state, context):
        decision = decide(state, context)
        observation = state.raw.get("observation")
        if state.phase == "draft" and isinstance(observation, dict) and observation.get("available_cards"):
            row = {"phase": "draft", "state": {"observation": {"available_cards": observation["available_cards"]}}}
            try:
                trace.parent.mkdir(parents=True, exist_ok=True)
                with trace.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"Could not record Pokémon draft cards: {type(exc).__name__}", flush=True)
        return decision

    return record_draft


def _practice_reasons(choice, decision):
    from examples.llm.pokemon_learning import BOOST_STAT

    screens = {"reflect": "physical", "lightscreen": "special"}
    reasons = {}
    for slot in choice.prompt["slots"]:
        key = f"slot_{slot['slot']}"
        action = decision[key]
        move = action.get("move_id")
        if action["type"] == "pass":
            reasons[key] = "This slot has no action in the selected turn."
            continue
        if action["type"] == "switch":
            if slot.get("unproductive_encore"):
                reasons[key] = "Switch to clear Encore and regain usable moves."
                continue
            reasons[key] = ("Bring in the reserve and clear any stat drops on the outgoing Pokémon."
                            if any(stage < 0 for stage in slot["stat_stages"].values())
                            else "Bring in a reserve for this board position.")
            continue
        option = next((option for option in slot["options"] if option.get("move_id") == move
                       and (option.get("target_position") or 0) == action.get("target", 0)), {})
        if option.get("no_damage_to_visible_foes"):
            reasons[key] = "The available attack does zero damage to the visible opponents."
        elif move in screens:
            reasons[key] = f"Reduce likely {screens[move]} damage while the partner makes progress."
        elif move in {"tailwind", "trickroom"}:
            reasons[key] = f"Change move order (estimated speed-control score {option.get('speed_control_value', 0)})."
        elif move in BOOST_STAT:
            reasons[key] = f"Raise {BOOST_STAT[move]} to strengthen later attacks."
        elif move in {"taunt", "encore"}:
            reasons[key] = "Disrupt the target before it can use its expected setup or escape the move lock."
        elif move == "helpinghand":
            reasons[key] = "Boost the partner’s attack instead of attacking from this slot."
        elif move == "fakeout":
            threat = option.get("fake_out_spread_threat")
            reasons[key] = (f"Try to stop {threat} from hitting the team before the partner can act." if threat else
                            "Use the entry-turn flinch opportunity to give the partner room to act.")
        elif move in {"spore", "sleeppowder", "hypnosis", "yawn"}:
            reasons[key] = "Pressure this foe with sleep so the partner has more room to act."
        elif move in {"willowisp", "thunderwave", "stunspore"}:
            reasons[key] = ("Reduce the threat from physical attacks." if move == "willowisp"
                            else "Slow the target and create a better Speed matchup.")
        elif move in {"protect", "detect", "followme"}:
            reasons[key] = ("Redirect likely single-target pressure away from the partner." if move == "followme"
                            else "Cover incoming pressure or an ally’s spread move this turn.")
        else:
            targets = option.get("foe_matchups", ())
            facts = [f"{target['type_multiplier']:g}× into {target.get('species') or 'the target'}"
                     for target in targets if target.get("type_multiplier") is not None]
            if option.get("stab_multiplier"):
                facts.append(f"{option['stab_multiplier']:g}× STAB")
            if option.get("turn_samples"):
                facts.append(f"{option['turn_adjustment']:+.1f} points from observed turn effects in {option['turn_samples']} seat records")
            if option.get("matchup_samples"):
                facts.append(f"{option['matchup_adjustment']:+.1f} points from {option['matchup_samples']} prior seat outcomes")
            if option.get("estimated_recoil_hp_fraction"):
                facts.append(f"estimated recoil {option['estimated_recoil_hp_fraction']:.0%} of maximum HP")
            if move == "grassyglide" and any((t.get("rough_damage_hp_fraction") or [0])[0] >= t["hp_fraction"]
                                             for t in targets if t.get("hp_fraction")):
                facts.append("estimated KO without recoil")
            if option.get("bypasses_protect") and any(t.get("has_protect") for t in targets):
                facts.append("Unseen Fist can hit this target through Protect")
            if option.get("has_priority"):
                facts.append("priority can act before normal attacks")
            if option.get("attack_stat_stage", 0) < 0:
                facts.append(f"attack stat at {option['attack_stat_stage']} "
                             f"({option['attack_stage_multiplier']:.0%} of normal)")
            if option.get("risk_after_move"):
                partner = decision[f"slot_{1 - slot['slot']}"]
                support = partner.get("move_id")
                if support in {"fakeout", "followme", "spore", "sleeppowder", "hypnosis"}:
                    facts.append(f"{support} may cover one reply")
                facts.append(option["risk_after_move"].rstrip("."))
            reasons[key] = "Chosen for pressure" + (f" ({', '.join(facts)})." if facts else " in the selected pair.")
    for slot in choice.prompt["slots"]:
        key = f"slot_{slot['slot']}"
        action = decision[key]
        option = next((o for o in slot["options"] if o.get("move_id") == action.get("move_id")
                       and (o.get("target_position") or 0) == action.get("target", 0)), {})
        if option.get("support_samples"):
            reasons[key] += (f" Similar support plays scored {option['support_adjustment']:+.1f} points "
                             f"from {option['support_samples']} seat records.")
    return reasons


def _move_predictions(slots, decision):
    predictions = {}
    for slot in slots:
        key = f"slot_{slot['slot']}"
        action = decision[key]
        target = action.get("target")
        if target not in (1, 2):
            continue
        candidates = [o for o in slot["options"] if o.get("target_position") == target
                      and len(o.get("foe_matchups", ())) == 1]
        option = next((o for o in candidates if o.get("move_id") == action.get("move_id")), None)
        if not option:
            continue
        hit = option["foe_matchups"][0]
        if not isinstance(hit.get("hp_fraction"), (int, float)) or not hit.get("species"):
            continue
        safer = sorted({o["move_id"] for o in candidates if not o.get("estimated_recoil_hp_fraction") and not o.get("opponent_wide_guard")
                        and o.get("accuracy") in (None, True, 1, 100) and o.get("move_id") != "suckerpunch"
                        and (o["foe_matchups"][0].get("rough_damage_hp_fraction") or [0])[0] >= hit["hp_fraction"]
                        and o["move_id"] != action["move_id"]}) if option.get("estimated_recoil_hp_fraction") else []
        predictions[key] = {"user": slot["active"]["species"], "move": action["move_id"], "foe": hit["species"],
                            "target": target, "target_hp": hit["hp_fraction"], "safer_ko_moves": safer}
    return predictions


def create_practice_agent(*, memory_directory=None, evaluation_label=None, project_replies=True,
                          guard_psyspam_leads=True, guard_opening_pressure=True, battle_lookahead=False,
                          use_replay_priors=True, choose_override=None):
    """Play Pokémon Testing with the guarded battle fallback and no model key."""
    from examples.pokemon_llm_agent import numbered_doubles_choice, paired_draft_actions
    from examples.llm.pokemon_learning import chosen_features, completed_records, train_battle_policy
    from examples.llm.pokemon_lineup import PracticeLineup, species_id
    from examples.llm.pokemon_replay_priors import load_replay_priors

    directory = os.getenv("ALLSPARK_DECISION_LOG_DIR") or "pokemon-traces"
    live = evaluation_label is None and memory_directory is None
    records = list(completed_records(memory_directory or directory, include_experiments=live))
    replay_priors = load_replay_priors() if use_replay_priors else {}
    lineup = PracticeLineup(directory, memory_directory=memory_directory, records=records, replay_priors=replay_priors,
                            learn_opening_pick=os.getenv("ALLSPARK_LEARN_OPENING_PICK", "1" if live else "0") == "1",
                            guard_psyspam_leads=guard_psyspam_leads, guard_opening_pressure=guard_opening_pressure)
    battle_policy = train_battle_policy(None, records=records)

    def guarded_draft(state, context):
        if state.legal_actions and all(action.action_id.startswith("draft_pick:") for action in state.legal_actions):
            return lineup.choose_draft(paired_draft_actions(state, context.agent_id), state.raw.get("observation"),
                                       context.seat_position, context.agent_id)
        return choose_action(state, context)

    draft_or_preview = _record_draft_choices(guarded_draft)
    opening_name = f"{time_ns()}-{uuid4().hex[:8]}"
    decisions = []
    terminal_events = []
    selected_team = []
    selected_plan = {}

    def select(state, context, default, choice=None):
        return choose_override(state, context, default, choice) if choose_override else (default, None)

    def play(state, context):
        action = state.legal_actions[0] if state.legal_actions else None
        observation = state.raw.get("observation")
        lineup.observe(observation)
        if action is not None and action.action_id == "select_lineup":
            template = _template(action, "select_lineup")
            _select_lineup(template)
            decision, _, mode, comp, hybrid = lineup.choose_preview(
                template["roster"], observation, context.seat_position, context.agent_id,
            )
            decision, source = select(state, context, decision)
            selected_plan.clear()
            if source:
                lineup.drafted = {species_id(name) for name in template["roster"]}
            else:
                selected_plan.update(committed_speed=mode, committed_composition=comp, hybrid_plan=hybrid)
            selected_team[:] = decision["bring"]
            decisions.append({"phase": "team_preview", "action": decision, "lead_evidence": lineup.lead_reason,
                              **({"decision_source": source} if source else {}),
                              "training_seat_records": battle_policy.sample_count})
            print(f"[practice] leads: {', '.join(decision['leads'])}", flush=True)
            return WithReasoning(decision, lineup.lead_reason["reason"]) if live else decision
        if action is None or action.action_id != "doubles_turn":
            decision = draft_or_preview(state, context)
            if state.phase == "draft" and isinstance(decision, LegalAction):
                decision, source = select(state, context, decision)
                reason = lineup.draft_reason or "Select a legal pick from the revealed pool."
                visibility = lineup.draft_visibility
                ranks = lineup.draft_rankings
                if len(ranks) >= 2 and "score" in ranks[0] and "score" in ranks[1]:
                    gap = ranks[0]["score"] - ranks[1]["score"]
                    runner_up = ranks[1]["action_id"].removeprefix("draft_pick:vgc-")
                    reason += f" Scored {gap:.1f} points above {runner_up}."
                if source == "human":
                    reason = "Selected by the human practice player."

                decisions.append({"phase": "draft", "action": decision.action_id, "reason": reason,
                                  **({"decision_source": source} if source else {}),
                                  "draft_visibility": visibility, "draft_rankings": lineup.draft_rankings})
                opponents = ", ".join(visibility.get("opponent_revealed", ())) or "none visible"
                print(f"[practice] draft {decision.label or decision.action_id}: {reason} "
                      f"Opposing picks: {opponents}.", flush=True)
                if live:
                    return WithReasoning(decision, reason)
            return decision
        lineup.record_opening(observation, opening_name)
        audit = {}
        choice = numbered_doubles_choice(action, state, seat_position=context.seat_position, cards=lineup.cards,
                                         battle_policy=battle_policy, audit=audit, project_replies=project_replies,
                                         battle_lookahead=battle_lookahead, replay_priors=replay_priors, team=selected_team,
                                         opponent_roster=lineup.seen_opponent, **selected_plan)
        for slot in choice.prompt["slots"]:
            active = slot.get("active") or {}
            if active.get("species") and active.get("types") and not active.get("is_terastallized"):
                lineup.cards.setdefault(species_id(active["species"]), {})["types"] = active["types"]
        lineup.record_defense_threats(choice.prompt["opponent_active"], opening_name)
        decision, source = select(state, context, choice.fallback(), choice)
        reasons = _practice_reasons(choice, decision)
        avoided = (audit.get("projection") or {}).get("sucker_punch_avoided_slots", {})
        for index in {index for indices in avoided.values() for index in indices}:
            reasons[f"slot_{index}"] += " This choice can make an opposing Sucker Punch on this slot fail."
        turn = observation.get("turn") if isinstance(observation, dict) else None
        decisions.append({"phase": "moving", "turn": turn, "action": decision, "reasons": reasons,
                          **({"decision_source": source} if source else {}),
                          "comparison": audit, "move_predictions": _move_predictions(choice.prompt["slots"], decision),
                          "features": chosen_features(choice.prompt["slots"], decision)})
        print(f"[practice] Player {context.seat_position + 1} turn {turn}: "
              f"{json.dumps({'action': decision, 'reasons': reasons}, ensure_ascii=False)}", flush=True)
        summary = " ".join(reasons.values())
        if audit.get("composition"):
            summary = f"{audit['composition']} plan. {summary}"
        setup_alternatives = [(name, choice) for name, choice in audit.get("alternatives", {}).items()
                              if name in {"trickroom", "tailwind", "reflect", "lightscreen"} and choice.get("score_gap", 0) > 0]
        if setup_alternatives:
            name, alternative = min(setup_alternatives, key=lambda entry: entry[1]["score_gap"])
            summary += f" The chosen pair scored {alternative['score_gap']:.1f} points above {name}."
        return WithReasoning(decision, summary[:500]) if live else decision

    def observe_final_state(state):
        observation = (getattr(state, "raw", {}) or {}).get("observation") or {}
        terminal_events.extend(observation.get("protocol_log") or ())

    def on_match_end(outcome, context, termination_reason):
        from examples.llm.pokemon_turn_outcomes import attach_turn_outcomes
        attach_turn_outcomes(decisions, context.seat_position, terminal_events)
        report = lineup.record_result(outcome, context, decisions, termination_reason,
                                      **({"policy": evaluation_label or "human-practice"}
                                         if evaluation_label is not None or choose_override else {}),
                                      terminal_events=terminal_events, frozen=not live)
        if report:
            print(f"[learning] Player {context.seat_position + 1}: {report['summary']}", flush=True)

    play.observe_final_state = observe_final_state
    play.on_match_end = on_match_end
    return play


def _template(action: LegalAction, expected_type: str) -> dict:
    template = action.input.get("action")
    if not isinstance(template, dict) or template.get("type") != expected_type:
        raise SmokeAgentError(
            f"{expected_type} legal action has no {expected_type!r} template in "
            f"input['action']: {template!r}"
        )
    return template


def _select_lineup(template: dict) -> dict:
    roster = template.get("roster")
    if (
        not isinstance(roster, list)
        or len(roster) < 4
        or not all(isinstance(species, str) and species for species in roster)
        or len(set(roster[:4])) != 4
    ):
        raise SmokeAgentError(
            f"select_lineup template needs a roster of at least 4 distinct species, got {roster!r}"
        )
    return {"type": "select_lineup", "bring": roster[:4], "leads": roster[:2]}


def _doubles_turn(template: dict) -> dict:
    slots = template.get("slots")
    if not isinstance(slots, list) or len(slots) != 2:
        raise SmokeAgentError(f"doubles_turn template needs exactly 2 slots, got {slots!r}")

    by_slot: dict[int, list[dict]] = {}
    for index, slot in enumerate(slots):
        if not isinstance(slot, dict):
            raise SmokeAgentError(f"doubles_turn slot {index} is not an object: {slot!r}")
        number = slot.get("slot", index)
        options = slot.get("options")
        if number not in (0, 1) or number in by_slot:
            raise SmokeAgentError(f"doubles_turn slots must be numbered 0 and 1, got {slots!r}")
        if not isinstance(options, list) or not options or not all(
            isinstance(option, dict) and option.get("type") in ("move", "switch", "pass")
            for option in options
        ):
            raise SmokeAgentError(f"doubles_turn slot {number} has unreadable options: {options!r}")
        by_slot[number] = options

    slot_0 = _slot_choice(0, by_slot[0], taken_species=None)
    taken = slot_0["species"] if slot_0["type"] == "switch" else None
    slot_1 = _slot_choice(1, by_slot[1], taken_species=taken)
    return {"type": "doubles_turn", "slot_0": slot_0, "slot_1": slot_1}


def _slot_choice(number: int, options: list[dict], *, taken_species: str | None) -> dict:
    kinds = {option["type"] for option in options}
    if kinds == {"pass"}:
        return dict(_PASS)

    for option in options:
        if option["type"] == "move":
            return _move_choice(number, option)

    for option in options:
        if option["type"] == "switch":
            species = option.get("species")
            if not isinstance(species, str) or not species:
                raise SmokeAgentError(f"doubles_turn slot {number} switch has no species: {option!r}")
            if species != taken_species:
                return {"type": "switch", "species": species}

    if "pass" in kinds:
        return dict(_PASS)
    raise SmokeAgentError(
        f"doubles_turn slot {number} has no move, no distinct switch, and no pass: {options!r}"
    )


def _move_choice(number: int, option: dict) -> dict:
    move_id = option.get("move_id")
    targets = option.get("targets", [])
    if not isinstance(move_id, str) or not move_id:
        raise SmokeAgentError(f"doubles_turn slot {number} move has no move_id: {option!r}")
    if not isinstance(targets, list) or not all(
        isinstance(target, int) and not isinstance(target, bool) for target in targets
    ):
        raise SmokeAgentError(f"doubles_turn slot {number} move has unreadable targets: {option!r}")

    choice = {"type": "move", "move_id": move_id}
    if targets:
        choice["target"] = next((target for target in targets if target > 0), targets[0])
    return choice
