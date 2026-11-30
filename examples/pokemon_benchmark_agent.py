"""A/B self-play: play the matchup prompt in one seat and the baseline in the other."""

import os

from examples.pokemon_llm_agent import create_agent as create_pokemon_agent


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


def create_agent() -> SeatBenchmarkAgent:
    seat = os.environ.get("ALLSPARK_MATCHUP_SEAT", "1")
    if seat not in {"1", "2"}:
        raise ValueError("ALLSPARK_MATCHUP_SEAT must be 1 or 2.")
    return SeatBenchmarkAgent(int(seat) - 1)
