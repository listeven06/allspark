"""Capture Pokémon decisions and replay one against the configured model."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from altruagent import DecisionContext, GameState, LegalAction
from examples.llm.pokemon_learning import chosen_features
from examples.llm.pokemon_lineup import PracticeLineup
from examples.llm_agent import LLMAgent
from examples.smoke_agent import _move_predictions
from examples.llm.pokemon_turn_outcomes import attach_turn_outcomes


def _result(decision, elapsed, calls):
    action = decision.action
    summary = decision.reasoning_summary or ""
    return {
        "action": action.action_id if isinstance(action, LegalAction) else action,
        "summary": summary,
        "fallback": summary.startswith("Fallback:"),
        "seconds": round(elapsed, 3),
        "model_calls": calls,
    }


class RecordingPokemonAgent(LLMAgent):
    def __init__(self, provider, directory: Path, *, matchup_facts=True, evaluation_label=None, **options):
        super().__init__(provider, **options)
        self._trace_path = directory / f"pokemon-{os.getpid()}-{uuid4().hex[:8]}.jsonl"
        self._trace_model = getattr(provider, "model", None)
        self._matchup_facts = matchup_facts
        self._evaluation_label = evaluation_label
        self._trace_enabled = True
        self._learning = self._pokemon_lineup or PracticeLineup(directory)
        self._learning.directory = directory
        self._decisions = []
        self._battle_slots = []
        self._terminal_events = []
        self._turn_audit = {}
        self._decision_evidence = {}

    def _action_choice(self, state, context=None):
        self._turn_audit = {}
        choice = super()._action_choice(state, context)
        self._battle_slots = choice.prompt.get("slots", []) if choice.kind == "doubles_turn" else []
        self._decision_evidence = {
            field: choice.prompt[field] for field in
            ("draft_evidence", "draft_scoring", "lead_evidence", "recommended_lineup", "ranked_attack_pairs",
             "battle_lookahead", "battle_choice_comparison", "replay_opponent_tendencies",
             "relevant_compositions", "relevant_edge_cases")
            if field in choice.prompt
        }
        return choice

    def choose_action(self, state, context):
        start = monotonic()
        calls = self.decision_calls
        decision = super().choose_action(state, context)
        override = None
        if (context.game_type or "").startswith("pokemon"):
            observation = state.raw.get("observation")
            self._learning.record_opening(observation, self._trace_path.stem)
            recorded = _result(decision, monotonic() - start, self.decision_calls - calls)
            action = recorded["action"]
            recommended = self._decision_evidence.get("battle_choice_comparison", {}).get("recommended_play")
            if recommended and not recorded["fallback"] and action != recommended["action"]:
                override = {
                    "recommended_action": recommended["action"],
                    "chosen_action": action,
                    "model_reason": self._pokemon_model_explanation,
                }
            self._decisions.append({
                "phase": state.phase, "action": recorded["action"], "reasons": recorded["summary"],
                "features": chosen_features(self._battle_slots, action),
                "decision_source": "fallback" if recorded["fallback"] else "model",
                **({"recommendation_override": override} if override is not None else {}),
                **({"original_model_explanation": self._pokemon_model_explanation}
                   if self._pokemon_model_explanation else {}),
                "shared_training_history": self._pokemon_history,
                "team_plan": self._pokemon_team_plan,
                **self._decision_evidence,
                **({"draft_visibility": self._decision_evidence["draft_evidence"]}
                   if "draft_evidence" in self._decision_evidence else {}),
                **({"turn": (observation or {}).get("turn"), "comparison": self._turn_audit,
                    "move_predictions": _move_predictions(self._battle_slots, action)}
                   if self._battle_slots and isinstance(action, dict) and action.get("type") == "doubles_turn" else {}),
            })
        if self._trace_enabled and (context.game_type or "").startswith("pokemon"):
            row = {
                "phase": state.phase,
                "game_type": context.game_type,
                "seat": context.seat_position,
                "model": self._trace_model,
                "matchup_facts": self._matchup_facts,
                "team_plan": self._pokemon_team_plan,
                **({"evaluation_policy": self._evaluation_label} if self._evaluation_label else {}),
                "state": {key: value for key, value in state.raw.items() if key != "session_id"},
                "legal_actions": [
                    action.raw or {"action_id": action.action_id, "label": action.label, "input": action.input}
                    for action in state.legal_actions
                ],
                "result": {**recorded, **({"recommendation_override": override} if override is not None else {})},
            }
            try:
                self._trace_path.parent.mkdir(parents=True, exist_ok=True)
                with self._trace_path.open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(row, ensure_ascii=False) + "\n")
            except (OSError, TypeError, ValueError) as error:
                self._trace_enabled = False
                self._log(f"[trace] Recording stopped: {type(error).__name__}")
        return decision

    def observe_final_state(self, state):
        observation = (getattr(state, "raw", {}) or {}).get("observation") or {}
        self._terminal_events = observation.get("protocol_log") or []

    def on_match_end(self, outcome, context, termination_reason):
        attach_turn_outcomes(self._decisions, context.seat_position, self._terminal_events)
        policy = self._evaluation_label or ("llm-matchup" if self._matchup_facts else "llm-baseline")
        report = self._learning.record_result(outcome, context, self._decisions, termination_reason,
                                             policy=policy, terminal_events=self._terminal_events,
                                             frozen=bool(self._evaluation_label) or not self._matchup_facts,
                                             composition=self._pokemon_team_plan.get("composition"))
        if report:
            self._log(f"[learning] Player {context.seat_position + 1}: {report['summary']}")


def replay_decision(path: Path, number: int, *, strategy_path: Path | None = None) -> dict:
    from examples.pokemon_llm_agent import create_agent

    if number < 1:
        raise ValueError("Decision number must be at least 1.")
    with path.open(encoding="utf-8") as source:
        for index, line in enumerate(source, 1):
            if index == number:
                row = json.loads(line)
                break
        else:
            raise ValueError(f"No decision {number} in {path}.")
    state = GameState.from_mcp_state(row["state"], legal_actions={"actions": row["legal_actions"]})
    context = DecisionContext("replay", None, row["game_type"], "replay", row["seat"])
    agent = create_agent(
        strategy_path=strategy_path, record=False, matchup_facts=row.get("matchup_facts", True)
    )
    start = monotonic()
    decision = agent.choose_action(state, context)
    return {
        "phase": row["phase"],
        "recorded_model": row["model"],
        "recorded": row["result"],
        "replayed": _result(decision, monotonic() - start, agent.decision_calls),
    }


def replay_lookahead(path: Path, number: int) -> dict:
    """Compare deterministic action rankings on a saved turn without calling Gemini."""
    from examples.pokemon_llm_agent import numbered_doubles_choice

    if number < 1:
        raise ValueError("Decision number must be at least 1.")
    lineup = PracticeLineup(None)
    team = []
    with path.open(encoding="utf-8") as source:
        rows = list(islice(source, number))
    if len(rows) < number:
        raise ValueError(f"No decision {number} in {path}.")
    for raw in rows:
        row = json.loads(raw)
        observation = row["state"].get("observation")
        lineup.observe(observation)
        lineup.seen_opponent.update(lineup._opponent_ids(observation, row.get("seat")))
        if row["phase"] == "team_preview":
            team = row["result"]["action"]["bring"]
    if row["phase"] != "moving" or not row.get("legal_actions"):
        raise ValueError("Choose a battle decision from a full Pokémon trace.")
    state = GameState.from_mcp_state(row["state"], legal_actions={"actions": row["legal_actions"]})
    action = state.legal_actions[0]
    options = {"seat_position": row.get("seat"), "cards": lineup.cards, "team": team,
               "opponent_roster": lineup.seen_opponent}
    baseline = numbered_doubles_choice(action, state, **options)
    start = monotonic()
    candidate = numbered_doubles_choice(action, state, battle_lookahead=True, **options)
    return {"recorded": row["result"]["action"], "baseline": baseline.fallback(),
            "lookahead": candidate.fallback(), "seconds": round(monotonic() - start, 4),
            "forecasts": candidate.prompt.get("battle_lookahead", [])}


def observed_draft_cards(directory: Path) -> list[dict]:
    """Collect distinct card records from saved draft observations."""
    cards = {}
    for path in sorted(directory.glob("pokemon-*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row.get("phase") != "draft":
                    continue
                observation = row.get("state", {}).get("observation")
                if not isinstance(observation, dict):
                    continue
                for card in observation.get("available_cards") or []:
                    if isinstance(card, dict):
                        cards[json.dumps(card, sort_keys=True)] = card
    return sorted(cards.values(), key=lambda card: str(card.get("species", "")).casefold())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("decision", type=int, nargs="?", help="1-based line number in the trace")
    parser.add_argument("--strategy", type=Path, help="Markdown to use for this replay")
    parser.add_argument("--lookahead", action="store_true", help="Compare deterministic forecasts without a model key")
    parser.add_argument("--catalog", type=Path, metavar="TRACE_DIR", help="List observed draft cards as JSON")
    args = parser.parse_args()
    try:
        if args.catalog is not None:
            if args.trace is not None or args.decision is not None or args.strategy is not None or args.lookahead:
                parser.error("--catalog is separate from decision replay")
            if not args.catalog.is_dir():
                parser.error(f"Trace directory does not exist: {args.catalog}")
            print(json.dumps(observed_draft_cards(args.catalog), ensure_ascii=True, indent=2))
            return
        if args.trace is None or args.decision is None:
            parser.error("supply TRACE DECISION or --catalog TRACE_DIR")
        if args.lookahead:
            if args.strategy is not None:
                parser.error("--lookahead uses deterministic scoring and does not read --strategy")
            result = replay_lookahead(args.trace, args.decision)
        else:
            result = replay_decision(args.trace, args.decision, strategy_path=args.strategy)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
