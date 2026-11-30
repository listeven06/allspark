"""A/B self-play: play the matchup prompt in one seat and the baseline in the other."""

import os
import json

from examples.pokemon_llm_agent import create_agent as create_pokemon_agent
from examples import smoke_agent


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
