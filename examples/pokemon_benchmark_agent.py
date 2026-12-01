"""A/B self-play: play the matchup prompt in one seat and the baseline in the other."""

import os
import json
from pathlib import Path
import sqlite3
from contextlib import closing

from examples.pokemon_llm_agent import create_agent as create_pokemon_agent
from examples import smoke_agent


def _candidate_seat(results_dir, first_seat, session_id):
    results_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(results_dir / "seat-order.sqlite3", timeout=10)) as database, database:
        database.execute("CREATE TABLE IF NOT EXISTS matches (position INTEGER PRIMARY KEY, session_id TEXT UNIQUE)")
        database.execute("INSERT OR IGNORE INTO matches (session_id) VALUES (?)", (session_id,))
        position = database.execute("SELECT position FROM matches WHERE session_id = ?", (session_id,)).fetchone()[0]
    return (first_seat + position - 1) % 2


class SeatBenchmarkAgent:
    def __init__(self, matchup_seat: int):
        self._matchup_seat = matchup_seat
        self._agent = None

    def choose_action(self, state, context):
        if context.tournament_id is not None or context.game_type != "pokemon_vgc_doubles_draft":
            raise ValueError("The A/B agent is for Pokémon Testing self-play.")
        if context.seat_position not in (0, 1):
            raise ValueError("The A/B agent needs a known Pokémon seat.")
        if self._agent is None:
            matchup_facts = context.seat_position == self._matchup_seat
            self._agent = create_pokemon_agent(matchup_facts=matchup_facts)
            version = "matchup" if matchup_facts else "baseline"
            print(f"[benchmark] Player {context.seat_position + 1}: {version}", flush=True)
        return self._agent.choose_action(state, context)

    def on_match_end(self, outcome, context, termination_reason):
        if self._agent is not None:
            self._agent.on_match_end(outcome, context, termination_reason)


def create_agent() -> SeatBenchmarkAgent:
    seat = os.environ.get("ALLSPARK_MATCHUP_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_MATCHUP_SEAT must be 1 or 2.")
    return SeatBenchmarkAgent(int(seat) - 1)


def create_practice_benchmark():
    """Compare the guarded no-key policy with the original first-legal policy."""
    seat = os.environ.get("ALLSPARK_MATCHUP_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_MATCHUP_SEAT must be 1 or 2.")
    guarded_seat = int(seat) - 1
    guarded = smoke_agent.create_practice_agent()
    baseline = smoke_agent.create_agent()
    announced = False

    def play(state, context):
        nonlocal announced
        if context.tournament_id is not None or context.game_type != "pokemon_vgc_doubles_draft":
            raise ValueError("The practice benchmark is for Pokémon Testing self-play.")
        if context.seat_position not in (0, 1):
            raise ValueError("The practice benchmark needs a known Pokémon seat.")
        use_guarded = context.seat_position == guarded_seat
        policy = "guarded" if use_guarded else "baseline"
        if not announced:
            print(f"[benchmark] Player {context.seat_position + 1}: {policy}", flush=True)
            announced = True
        decision = (guarded if use_guarded else baseline)(state, context)
        if isinstance(decision, dict) and decision.get("type") == "doubles_turn":
            observation = state.raw.get("observation")
            turn = observation.get("turn", "?") if isinstance(observation, dict) else "?"
            print(f"[benchmark] Player {context.seat_position + 1} ({policy}) turn {turn}: "
                  f"{json.dumps(decision)}", flush=True)
        return decision

    def on_match_end(outcome, context, termination_reason):
        if context.seat_position == guarded_seat:
            guarded.on_match_end(outcome, context, termination_reason)

    play.on_match_end = on_match_end
    return play


def create_learning_benchmark():
    """Compare frozen practice policies with alternating seats."""
    baseline_dir = Path(os.environ["ALLSPARK_BASELINE_MEMORY"]).resolve()
    trained_dir = Path(os.environ["ALLSPARK_TRAINED_MEMORY"]).resolve()
    results_dir = Path(os.environ["ALLSPARK_DECISION_LOG_DIR"]).resolve()
    if not baseline_dir.is_dir() or not trained_dir.is_dir():
        raise ValueError("Both evaluation memory snapshots must exist.")
    compare_tactics = os.getenv("ALLSPARK_COMPARE_REPLY_POLICY") == "1"
    compare_opening = os.getenv("ALLSPARK_COMPARE_OPENING_PRESSURE") == "1"
    compare_psyspam = os.getenv("ALLSPARK_COMPARE_PSYSPAM_LEADS") == "1"
    compare_search = os.getenv("ALLSPARK_COMPARE_BATTLE_SEARCH") == "1"
    compare_replays = os.getenv("ALLSPARK_COMPARE_REPLAY_PRIORS") == "1"
    if sum((compare_tactics, compare_psyspam, compare_opening, compare_search, compare_replays)) > 1:
        raise ValueError("Choose one policy change to evaluate at a time.")
    compare_policy = compare_tactics or compare_psyspam or compare_opening or compare_search or compare_replays
    if compare_policy and baseline_dir != trained_dir:
        raise ValueError("Use the same frozen memory for both tactical policies.")
    if results_dir in {baseline_dir, trained_dir} or (baseline_dir == trained_dir and not compare_policy):
        raise ValueError("Use separate directories for both snapshots and evaluation results.")
    seat = os.getenv("ALLSPARK_MATCHUP_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_MATCHUP_SEAT must be 1 or 2.")
    trained_seat = int(seat) - 1
    selected = {}

    def play(state, context):
        if context.tournament_id is not None or context.game_type != "pokemon_vgc_doubles_draft":
            raise ValueError("The learning benchmark is for Pokémon Testing self-play.")
        if context.seat_position not in (0, 1):
            raise ValueError("The learning benchmark needs a known Pokémon seat.")
        if not selected:
            use_trained = context.seat_position == _candidate_seat(results_dir, trained_seat, context.session_id)
            label = "evaluation-trained" if use_trained else "evaluation-baseline"
            if compare_psyspam:
                label = "psyspam-lead-guard" if use_trained else "psyspam-lead-baseline"
            elif compare_opening:
                label = "opening-pressure-guard" if use_trained else "opening-pressure-baseline"
            elif compare_search:
                label = "battle-search-candidate" if use_trained else "battle-search-baseline"
            elif compare_replays:
                label = "replay-priors-candidate" if use_trained else "replay-priors-baseline"
            selected["agent"] = smoke_agent.create_practice_agent(
                memory_directory=trained_dir if use_trained else baseline_dir, evaluation_label=label,
                project_replies=compare_psyspam or compare_opening or compare_search or compare_replays or (compare_tactics and use_trained),
                guard_psyspam_leads=use_trained if compare_psyspam else True,
                guard_opening_pressure=use_trained if compare_opening else not compare_psyspam,
                battle_lookahead=compare_replays or (compare_search and use_trained),
                use_replay_priors=compare_replays and use_trained,
            )
            print(f"[learning benchmark] Player {context.seat_position + 1}: {label}", flush=True)
        return selected["agent"](state, context)

    def on_match_end(outcome, context, termination_reason):
        if "agent" in selected:
            selected["agent"].on_match_end(outcome, context, termination_reason)

    def observe_final_state(state):
        if "agent" in selected:
            selected["agent"].observe_final_state(state)

    play.on_match_end = on_match_end
    play.observe_final_state = observe_final_state
    return play


class GeminiPokeChampBenchmark:
    def __init__(self, memory, results_dir, first_seat):
        self._memory = memory
        self._results_dir = results_dir
        self._first_seat = first_seat
        self._agent = None

    def choose_action(self, state, context):
        if (context.tournament_id is not None or context.game_type != "pokemon_vgc_doubles_draft"
                or context.seat_position not in (0, 1)):
            raise ValueError("The Gemini benchmark is for Pokémon Testing self-play.")
        if self._agent is None:
            enabled = context.seat_position == _candidate_seat(self._results_dir, self._first_seat, context.session_id)
            label = "gemini-pokechamp" if enabled else "gemini-pre-pokechamp"
            self._agent = create_pokemon_agent(memory_directory=self._memory, evaluation_label=label,
                                               battle_lookahead=enabled, use_replay_priors=enabled)
            print(f"[gemini benchmark] Player {context.seat_position + 1}: {label}", flush=True)
        return self._agent.choose_action(state, context)

    def observe_final_state(self, state):
        if self._agent is not None:
            self._agent.observe_final_state(state)

    def on_match_end(self, outcome, context, reason):
        if self._agent is not None:
            self._agent.on_match_end(outcome, context, reason)


def create_gemini_pokechamp_benchmark():
    """Compare the same Gemini model with and without PokéChamp on frozen memory."""
    memory = Path(os.environ["ALLSPARK_BASELINE_MEMORY"]).resolve()
    results = Path(os.environ["ALLSPARK_DECISION_LOG_DIR"]).resolve()
    if not memory.is_dir() or memory == results:
        raise ValueError("Use a frozen memory directory separate from the Gemini benchmark results directory.")
    seat = os.getenv("ALLSPARK_MATCHUP_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_MATCHUP_SEAT must be 1 or 2.")
    return GeminiPokeChampBenchmark(memory, results, int(seat) - 1)


def create_projection_diagnostic():
    """Exercise the candidate in both Testing seats using frozen training data."""
    return smoke_agent.create_practice_agent(
        memory_directory=os.environ["ALLSPARK_TRAINED_MEMORY"], evaluation_label="projection-diagnostic",
    )
