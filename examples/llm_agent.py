"""Example: a general-purpose LLM agent for any AltruAgent game.

    python -m agent --tournament --agent examples.llm_agent

The agent knows the platform contract, not particular games. Every time the
runtime asks it for a decision, it shows the model what GameAPI supplied —
game type, phase, this seat's view of the state, recent messages, and the
current legal options with any server instructions — and has the model
answer through a strict JSON schema built from those options. The answer is
validated again here before anything is sent; GameAPI stays authoritative.

Two kinds of move exist on the platform:

- **Ordinary legal actions** (Werewolf seat choices, Pokémon draft picks,
  and any future game that lists its moves): the model picks one exact
  ``action_id`` from an enum of the current legal actions. Works for new
  games with no code changes.
- **Structured action templates** — a single legal action whose
  ``input["action"]`` describes something to fill in (its ``type`` equals
  the ``action_id``, or it carries ``instructions``), e.g. Pokémon Team
  Preview and doubles turns. These need an adapter that turns the template
  into bounded choices and validates the result (see ``examples/llm/``).
  Adapters are registered by template ``type`` in ``STRUCTURED_ADAPTERS``;
  a template with no adapter raises ``UnsupportedStructuredAction`` rather
  than guessing a payload.

Real-time games are a third kind: no turns, and a move is a batch of orders
sent whenever the agent is ready (Red Alert). A state whose ``pacing.mode``
is ``"realtime"`` goes to the game's real-time player, registered by game
type in ``REALTIME_PLAYERS``; it answers each view with a batch, or
``altruagent.WAIT`` when there is nothing to send, and learns from every
``play_action`` answer through ``on_action_result``. The Red Alert player is
in ``examples/llm/redalert.py``; the Honor of Kings 5v5 player (five heroes,
one order each, in real time or lockstep) is in ``examples/llm/hok.py``. A
real-time game with no player raises ``UnsupportedStructuredAction`` rather
than guessing.

Moves carry the model's short explanation in ``altruagent.WithReasoning``.
The runner keeps Pokemon explanations local and may forward them in other games.
In-game chat is separate: in a messaging phase the runtime calls
``choose_message``, and the model may send one message or end the round,
within a small per-round call budget.

An invalid answer is retried once with the reason; after that the agent
plays a deterministic fallback (logged as FALLBACK): the first legal action,
the adapter's fallback for a template, or ending the discussion round.

Pokémon has clocks (see GAMES.md): Showdown's VGC timer gives 90 s at Team
Preview and 55 s for each battle decision out of a 7-minute bank, and each
draft pick has 15 s. So for Pokémon the model's whole answer, retry
included, must arrive within ``POKEMON_DECISION_SECONDS`` (battle decisions
and Team Preview) or ``POKEMON_DRAFT_SECONDS`` (draft picks); no single
request may run past ``POKEMON_REQUEST_SECONDS``. Out of time, the agent
plays its fallback rather than let the clock run out. Werewolf and Red Alert
are unchanged.

Configuration (environment or the starter's gitignored ``.env``):
``OPENAI_API_KEY`` (required), ``OPENAI_MODEL`` (default ``gpt-4o-mini``),
``OPENAI_BASE_URL`` (optional). The key is never printed or logged.
"""

from __future__ import annotations

import inspect
from concurrent.futures import Future, TimeoutError as FutureTimeout
from dataclasses import replace
from datetime import datetime, timezone
from itertools import combinations
import re
import json
from threading import Thread
import time
from typing import Any, Callable

from dotenv import load_dotenv

from altruagent import (
    TERMINATE_MESSAGING,
    DecisionContext,
    GameState,
    LegalAction,
    SendMessage,
    WithReasoning,
)
from examples.llm import hok, pokemon, redalert
from examples.llm.base import AdapterFactory, Choice, InvalidChoice, UnsupportedStructuredAction, object_schema
from examples.llm.providers import LLMProvider, ProviderError, provider_from_env

# Structured-action adapters, by template type. A future game that needs one
# adds its module's adapters here; ordinary-action games need nothing.
STRUCTURED_ADAPTERS: dict[str, AdapterFactory] = {**pokemon.ADAPTERS}

# Real-time games, by game type: a factory for one match's player, called as
# factory(provider, log=...). The player answers choose_action with a move or
# WAIT and gets every play_action answer through on_action_result.
REALTIME_PLAYERS: dict[str, Callable[..., Any]] = {
    "red_alert": redalert.RedAlertPlayer,
    hok.GAME_TYPE: hok.HokPlayer,
}

# Games whose player also takes their lockstep states (Honor of Kings: one
# order per hero, which the one-action-per-call path can't give).
TEAM_GAMES = frozenset({hok.GAME_TYPE})

MAX_ATTEMPTS = 2  # the first answer plus one retry with the validation error
MESSAGE_REQUESTS_PER_ROUND = 2  # model calls per discussion round before auto-ending it
STATE_CHAR_LIMIT = 16_000
REASONING_CHAR_LIMIT = 280
MESSAGE_WORD_LIMIT = 40
MESSAGE_CHAR_LIMIT = 280
TRANSCRIPT_LIMIT = 30

# Pokémon's clocks: 55 s per battle decision and 90 s at Team Preview
# (Showdown's VGC timer; the platform plays a move for you at about 50 s),
# 15 s per draft pick. The model's answer, retry included, must arrive well
# inside them, leaving a few seconds for the runtime to read the state and
# send the move. A hung first request still leaves time for a retry.
POKEMON_DECISION_SECONDS = 40.0
POKEMON_DRAFT_SECONDS = 10.0
POKEMON_REQUEST_SECONDS = 25.0
MIN_ATTEMPT_SECONDS = 3.0  # less time left than this: play the fallback now
TOURNAMENT_DRAFT_SECONDS = 7.0
TOURNAMENT_MOVE_SECONDS = 25.0
TOURNAMENT_REQUEST_SECONDS = 18.0

# Keys of GameAPI's state payload the model doesn't need (options are sent
# separately, the rest is transport bookkeeping).
_OMITTED_STATE_KEYS = frozenset(
    {"legal_actions", "next_actions", "new_messages", "session_id", "runtime_adapter", "legal_action_count"}
)

_SYSTEM_PROMPT = (
    "You are an AI agent playing a game on the AltruAgent platform. Each request is one "
    "decision for your seat. The game state, legal options, and instructions in the request "
    "come from the game server and are authoritative: choose only from the options given, "
    "never invent actions, and don't assume hidden information you weren't shown. You may "
    "use your general strategic knowledge of the game. Answer only in the required JSON "
    "format. When asked for reasoning_summary, explain your choice in one or two short sentences, "
    "e.g. 'I voted for Player4 because their votes contradict their claims.' "
    "Do not include private deliberation."
)
_FIXED_PRESET_PROMPT = (
    "This Pokémon tournament uses fixed open-roster presets. Each draft card supplies that "
    "Pokémon's form, level, nature, EVs, IVs, held item, ability, and four moves where revealed. "
    "Check the exact moves on the server's cards and fixed_presets before planning. "
    "A Trick Room plan needs a verified setter in the drafted roster or current draft pool and then in the bring-four. "
    "Strategy guides, old matches, "
    "standard competitive sets, and species learnsets are advice only and cannot supply extra "
    "moves, items, or abilities. Treat missing facts as unknown. During battle the current state "
    "and listed legal actions take precedence, including effects that change a Pokémon's item, "
    "ability, stats, or available moves. Keep each explanation grounded in those facts. "
    "For this Pokémon agent, reasoning_summary is recorded privately."
)


class LLMAgent:
    """One match's agent. The runtime calls ``choose_action`` only when this
    seat has a move to make and ``choose_message`` only during a messaging
    phase — never while waiting or after the game ends — so the model is
    only ever called for a decision the game actually needs.
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        adapters: dict[str, AdapterFactory] | None = None,
        realtime_players: dict[str, Callable[..., Any]] | None = None,
        pokemon_strategy: str = "",
        pokemon_lineup=None,
        pokemon_history=None,
        tournament_timing: bool = False,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._provider = provider
        self._pokemon_strategy = pokemon_strategy.strip()
        self._pokemon_lineup = pokemon_lineup
        self._pokemon_history = pokemon_history or {}
        self._pokemon_model_explanation = None
        self._pokemon_team_plan = {}
        self._tournament_timing = tournament_timing
        self._pending_model_request = None
        self._provider_takes_timeout = _accepts_timeout(provider)
        self._adapters = STRUCTURED_ADAPTERS if adapters is None else adapters
        self._realtime_players = REALTIME_PLAYERS if realtime_players is None else realtime_players
        self._realtime: Any = None  # this match's real-time player, created on first use
        self._log = log
        self._clock = clock
        self._transcript: list[dict] = []
        self._seen_messages: set[int] = set()
        self._round: int | None = None
        self._round_requests = 0
        self._round_ended = False
        self.decision_calls = 0
        self.message_calls = 0

    # -- moves ------------------------------------------------------------------

    def choose_action(self, state: GameState, context: DecisionContext):
        if _is_realtime(state) or (context.game_type or "") in TEAM_GAMES:
            return self._realtime_player(context).choose_action(state, context)
        budget = _tournament_budget(state, context) if self._tournament_timing else None
        deadline = self._clock() + budget if budget is not None else None
        self._remember(state)
        self._pokemon_model_explanation = None
        choice = self._action_choice(state, context)
        value, answer = self._ask(choice, state, context, counter="decision_calls", deadline=deadline)
        if value is None:
            self._log(f"[llm] {choice.kind}: FALLBACK to a default legal action (no valid model answer in time)")
            value = choice.fallback()
            if choice.kind == "select_lineup" and self._pokemon_lineup:
                self._remember_pokemon_lineup(value)
            return WithReasoning(value, "Fallback: the model gave no valid answer, so a default legal action was played.")
        if choice.kind == "select_lineup" and self._pokemon_lineup:
            self._remember_pokemon_lineup(value, answer["trick_room_setter"] or None)
        summary = str(answer.get("reasoning_summary") or "").strip()
        if self._pokemon_lineup and choice.kind == "doubles_turn":
            self._pokemon_model_explanation = summary[:REASONING_CHAR_LIMIT]
            summary = _pokemon_battle_summary(choice, value, summary)
        elif self._pokemon_lineup and (move := answer.get("preset_move")):
            summary = f"Preset move: {move}. {summary}".strip()
        elif self._pokemon_lineup and choice.kind == "select_lineup":
            setter = self._pokemon_team_plan["trick_room_setter"]
            plan = f"Trick Room setter: {setter}." if setter else "No Trick Room setup selected."
            summary = f"{plan} {summary}".strip()
        summary = summary[:REASONING_CHAR_LIMIT]
        self._log(f"[llm] {choice.kind}: {summary or '(no summary)'}")
        return WithReasoning(value, summary)

    def _remember_pokemon_lineup(self, value, setter=None):
        from examples.llm.pokemon_guide import execution_comp, guide_id
        from examples.llm.pokemon_presets import trick_room_setters

        bring, leads = value["bring"], value["leads"]
        self._pokemon_bring = bring
        plan = self._pokemon_team_plan
        composition = plan.get("composition")
        mode = plan.get("speed_plan")
        if composition is None:
            composition = execution_comp(set(map(guide_id, bring)), self._pokemon_lineup.cards, speed_mode=mode)
        if mode == "trickroom" and setter is None:
            setter = next(iter(trick_room_setters(bring, self._pokemon_lineup.cards)), None)
        self._pokemon_team_plan = {**plan, "composition": composition, "leads": leads, "bring": bring,
                                   "reserves": [name for name in bring if name not in leads],
                                   "trick_room_setter": setter}

    def _action_choice(self, state: GameState, context=None) -> Choice:
        if not state.legal_actions:
            raise InvalidChoice("choose_action was called with no legal actions.")
        lineup = self._pokemon_lineup
        observation = state.raw.get("observation")
        if lineup:
            lineup.observe(observation)
        templates = [action for action in state.legal_actions if _is_template(action)]
        if not templates:
            draft_adapter = self._adapters.get("draft_pick")
            if draft_adapter and all(action.action_id.startswith("draft_pick:") for action in state.legal_actions):
                actions = (draft_adapter(state, context.agent_id, seat_position=context.seat_position, live_cards=lineup.cards)
                           if lineup and context else draft_adapter(state))
                choice = _discrete_choice(actions)
                if lineup and context:
                    fallback = lineup.choose_draft(actions, observation, context.seat_position, context.agent_id)
                    self._pokemon_team_plan = {
                        "speed_plan": lineup.draft_visibility.get("speed_plan"),
                        "composition": lineup.draft_composition,
                    }
                    from examples.llm.pokemon_guide import composition_context, draft_rule_context, guide_context, guide_id, hybrid_draft_advice
                    from examples.llm.pokemon_hybrids import draft_role_options
                    from examples.llm.pokemon_lineup import draft_rosters, fixed_presets

                    choice = _with_draft_move_citation(choice, observation)
                    ranked_ids = {r["action_id"] for r in lineup.draft_rankings}
                    shortlist = {
                        guide_id(card["species"]) for card in (observation.get("available_cards") or ())
                        if isinstance(card, dict) and isinstance(card.get("species"), str)
                        and f"draft_pick:{card.get('card_id')}" in ranked_ids
                    } if isinstance(observation, dict) else set()
                    shortlist |= {guide_id(n) for n in lineup.draft_visibility.get("opponent_revealed", [])}
                    ours, theirs, _ = draft_rosters(observation, context.seat_position, context.agent_id)
                    action_ids = {action.action_id for action in actions}
                    available = lineup._roster_ids([
                        card for card in (observation or {}).get("available_cards", ())
                        if isinstance(card, dict) and f"draft_pick:{card.get('card_id')}" in action_ids
                    ]) if isinstance(observation, dict) else set()
                    owned = lineup._roster_ids(ours)
                    role_options = draft_role_options(lineup.draft_composition, owned, available, lineup.cards)
                    hybrid_advice = hybrid_draft_advice(lineup.draft_composition, owned)
                    return replace(choice, fallback=lambda: fallback, prompt={
                        **choice.prompt, "draft_scoring": lineup.draft_rankings,
                        "draft_evidence": lineup.draft_visibility,
                        "draft_fundamentals": draft_rule_context(owned, available, lineup._roster_ids(theirs)),
                        "fixed_presets": fixed_presets(lineup.cards, lineup._roster_ids(ours + theirs)),
                        "guide": guide_context(shortlist, "draft"),
                        "composition_playbook": composition_context(lineup.draft_visibility.get("viable_compositions", []),
                                                                    shortlist, "draft"),
                        **({"hybrid_draft_reference": hybrid_advice} if hybrid_advice else {}),
                        **({"verified_role_options": role_options} if role_options else {}),
                        "instructions": "Select a legal pick that advances the team's committed archetype and speed plan, when present. Draft its remaining core, partners that enable it, or an answer to a threat that would stop it. With a playable bring-four, a high-value denial pick can stay on the bench and keep its counter away from the opponent. If draft_evidence lists a deferrable role, consider taking an urgent counter first. Treat role overlap as evidence of lower demand and use Item Clause only when the opposing item is verified. Use verified_role_options or trick_room_setters to verify roles. If a move on your pick matters, put its exact preset name in preset_move. Otherwise use an empty string. Cite named moves only in preset_move. Give the single most important reason for the pick in reasoning_summary.",
                    })
                return choice
            return _discrete_choice(state.legal_actions)
        template_type = templates[0].input["action"].get("type")
        factory = self._adapters.get(template_type)
        if factory is None or len(state.legal_actions) != 1:
            raise UnsupportedStructuredAction(
                f"GameAPI offered a structured {template_type!r} action template, which this example "
                "agent has no adapter for; it won't guess a payload. Add an adapter to "
                "examples/llm_agent.py's STRUCTURED_ADAPTERS (see examples/llm/pokemon.py)."
            )
        if lineup and context and template_type == "doubles_turn":
            return factory(templates[0], state, seat_position=context.seat_position, cards=lineup.cards,
                           audit=getattr(self, "_turn_audit", None), team=getattr(self, "_pokemon_bring", ()),
                           opponent_roster=lineup.seen_opponent, committed_speed=self._pokemon_team_plan.get("speed_plan"),
                           committed_composition=self._pokemon_team_plan.get("composition"),
                           hybrid_plan=self._pokemon_team_plan.get("hybrid"))
        choice = factory(templates[0], state)
        if lineup and context and template_type == "select_lineup":
            from examples.llm.pokemon_guide import can_field_comp, composition_context, draft_rule_context, guide_context, guide_id
            from examples.llm.pokemon_hybrids import select_hybrid
            from examples.llm.pokemon_lineup import fixed_presets
            from examples.llm.pokemon_presets import fits_speed_plan, preset_card, speed_plan, trick_room_setters
            roster = choice.prompt["roster"]
            opponent_ids = lineup._opponent_ids(observation, context.seat_position, context.agent_id) or lineup.seen_opponent
            hybrid = select_hybrid(roster, opponent_ids, lineup.cards, lineup.draft_composition)
            mode = self._pokemon_team_plan.get("speed_plan") or speed_plan(roster, lineup.cards)
            if hybrid:
                mode = hybrid["speed_plan"] or "balanced"
                compatible = hybrid["bring"]
            elif mode:
                compatible = [name for name in roster
                              if fits_speed_plan(name, preset_card(name, lineup.cards)["moves"], mode)]
            else:
                compatible = roster
            eligible_roster = compatible if len(compatible) >= 4 else roster
            eligible_leads = hybrid["leads"] if hybrid else compatible if len(compatible) >= 2 else eligible_roster
            comp = lineup.draft_composition
            comp_brings = [
                four for four in combinations(eligible_roster, 4)
                if len(set(four) & set(eligible_leads)) >= 2
                and can_field_comp(comp, set(map(guide_id, four)), lineup.cards, speed_mode=mode)
            ] if comp else []
            comp = hybrid["composition"] if hybrid else comp if comp_brings else None
            setters = trick_room_setters(eligible_roster, lineup.cards) if mode != "tailwind" else []
            recommended = ({"type": "select_lineup", "bring": hybrid["bring"], "leads": hybrid["leads"]}
                           if hybrid else lineup.choose(eligible_roster, observation, context.seat_position, context.agent_id,
                                                        lead_pool=eligible_leads, speed_mode=mode, composition=comp))
            if not hybrid and comp and not can_field_comp(comp, set(map(guide_id, recommended["bring"])), lineup.cards, speed_mode=mode):
                four = max(comp_brings, key=lambda option: len(set(option) & set(recommended["bring"])))
                recommended = lineup.choose(list(four), observation, context.seat_position, context.agent_id,
                                            lead_pool=[name for name in four if name in eligible_leads],
                                            speed_mode=mode, composition=comp)
            names = {guide_id(n) for n in roster} | opponent_ids
            lineup.drafted = {guide_id(name) for name in roster}
            lineup.seen_opponent.update(opponent_ids)
            self._pokemon_team_plan = {"speed_plan": mode, "composition": comp}
            if hybrid:
                self._pokemon_team_plan["hybrid"] = hybrid

            def build_lineup(answer):
                value = choice.build(answer)
                if not set(value["bring"]) <= set(eligible_roster) or not set(value["leads"]) <= set(eligible_leads):
                    raise InvalidChoice(f"Use the listed bring-four and lead options to preserve the {mode} speed plan.")
                if not hybrid and comp and not can_field_comp(comp, set(map(guide_id, value["bring"])), lineup.cards, speed_mode=mode):
                    raise InvalidChoice(f"Bring a playable lineup for {comp}. Use one of composition_lineups.")
                setter = answer.get("trick_room_setter")
                if setter != "" and (setter not in setters or setter not in value["bring"]):
                    eligible = [name for name in setters if name in value["bring"]]
                    raise InvalidChoice(f"trick_room_setter must be empty or a verified setter in your bring-four: {eligible}")
                return value

            schema = object_schema({**choice.schema["properties"],
                                    "trick_room_setter": {"type": "string", "enum": ["", *setters]}}, reasoning=False)
            return replace(choice, build=build_lineup, schema=schema, fallback=lambda: recommended, prompt={
                **choice.prompt, "roster": eligible_roster, "eligible_leads": eligible_leads, "speed_plan": mode,
                **({"composition_lineups": comp_brings} if comp_brings and not hybrid else {}),
                "recommended_lineup": recommended, "lead_evidence": {"hybrid": hybrid["id"]} if hybrid else lineup.lead_reason,
                "fixed_presets": fixed_presets(lineup.cards, names),
                "trick_room_setters": setters,
                "guide": guide_context(names, "preview"),
                "draft_fundamentals": draft_rule_context(set(), set(), opponent_ids, preview=True),
                "composition_playbook": [] if hybrid else composition_context([lineup.lead_reason.get("composition")], names, "preview"),
                "instructions": "Choose four to bring and two leads from the listed roster. Follow the committed speed plan when present. Use the selected hybrid's verified roles and execution rule if one is in team_plan. Treat its reference opening as conditional on the legal moves, and do not attribute the old Pokémon's moves or abilities to a substitute. If your plan uses your own Trick Room, name a verified setter from the bring-four in trick_room_setter. Otherwise use an empty string. Describe which Pokémon will set Trick Room only in that field. Check lead_evidence for unsafe Psyspam openings and possible double targets. If a Regenerator and Intimidate pairing fits the matchup, bring it with a damage threat and plan who can switch in safely. In reasoning_summary explain the lead matchup and the reserve plan.",
            })
        return choice

    def on_action_result(self, result: dict, context: DecisionContext) -> None:
        """The runner's report of each play_action answer; only a real-time
        player uses it (to learn which orders were refused)."""
        if self._realtime is not None:
            self._realtime.on_action_result(result, context)

    def _realtime_player(self, context: DecisionContext) -> Any:
        if self._realtime is None:
            factory = self._realtime_players.get(context.game_type or "")
            if factory is None:
                raise UnsupportedStructuredAction(
                    f"{context.game_type!r} is a real-time game this example agent has no player for; "
                    "it won't guess orders. Add one to examples/llm_agent.py's REALTIME_PLAYERS "
                    "(see examples/llm/redalert.py)."
                )
            self._realtime = factory(self._provider, log=self._log)
        return self._realtime

    # -- messaging -----------------------------------------------------------------

    def choose_message(self, state: GameState, context: DecisionContext):
        self._remember(state)
        # state_version only advances on moves, so it identifies one discussion round.
        if state.state_version != self._round:
            self._round, self._round_requests, self._round_ended = state.state_version, 0, False
        if self._round_ended or self._round_requests >= MESSAGE_REQUESTS_PER_ROUND:
            self._round_ended = True
            return TERMINATE_MESSAGING
        self._round_requests += 1

        choice = _message_choice(state, requests_left=MESSAGE_REQUESTS_PER_ROUND - self._round_requests)
        value, _ = self._ask(choice, state, context, counter="message_calls")
        if value is None:
            self._log("[llm] message: FALLBACK to ending the discussion round (no valid model answer in time)")
            value = TERMINATE_MESSAGING
        if value is TERMINATE_MESSAGING:
            self._round_ended = True
            self._log("[llm] message: ended the discussion round")
        else:
            to = f"Player{value.recipients[0]}" if value.recipients else "everyone"
            self._log(f"[llm] message to {to}: {value.content}")
        return value

    # -- shared ---------------------------------------------------------------------

    def _ask(self, choice: Choice, state: GameState, context: DecisionContext, *, counter: str, deadline=None):
        system_prompt = _SYSTEM_PROMPT
        bounded = deadline is not None
        budget = max(0, deadline - self._clock()) if bounded else _time_budget(state, context)
        if bounded and budget < MIN_ATTEMPT_SECONDS:
            self._log(f"[llm] {choice.kind}: out of time before contacting the model")
            return None, None
        history = self._pokemon_history if (context.game_type or "").startswith("pokemon") else {}
        use_pokemon_strategy = self._pokemon_strategy and (context.game_type or "").startswith("pokemon")
        if use_pokemon_strategy:
            strategy = self._pokemon_strategy
            if bounded:
                strategy = _phase_strategy(strategy, state.phase)
            system_prompt += "\n\nPokémon strategy:\n" + strategy
        if history:
            system_prompt += ("\n\nPast-match scores summarize completed shared battle logs. "
                              "Use relevant draft, lead, or move evidence alongside the live state. "
                              "In reasoning_summary mention the specific past-match evidence if it changes your choice.")
        if self._pokemon_lineup and (context.game_type or "").startswith("pokemon"):
            system_prompt += "\n\n" + _FIXED_PRESET_PROMPT
            system_prompt += (
                "\nThe game-day guide describes strategic examples. Use a tactic only when the live or verified fixed sets "
                "and current legal options support it. If a guide example names an unavailable move or a different ability, "
                "keep the verified role and choose a legal action that serves it. Current matchup calculations and the "
                "selected hybrid execution rule take precedence over the guide's examples and benchmark stats."
            )
            if not self._pokemon_lineup.cards.use_team_sheet:
                system_prompt += ("\nThe live cards differ from the saved team sheet. Use the new live cards and options. "
                                  "Use VGC replay tendencies to estimate opposing choices with unconfirmed sets.")
        if state.phase == "draft" and budget is not None:
            system_prompt += (
                f"\n\nDraft deadline: return the required JSON within {budget:g} seconds. "
                "Decide in one pass. If draft_scoring is available, start with its top picks. "
                "Choose a different legal pick if the live roster shows a clear advantage. "
                "Give one short sentence explaining the decisive reason."
            )
        model_state = None
        if self._pokemon_lineup and choice.kind == "doubles_turn":
            model_state = {"turn": (state.raw.get("observation") or {}).get("turn")}
        if (use_pokemon_strategy or self._pokemon_lineup) and state.phase in {"draft", "team_preview"}:
            observation = state.raw.get("observation")
            if isinstance(observation, dict):
                roster_fields = {
                    key: observation[key]
                    for key in ("available_cards", "rosters", "your_roster", "opponent_roster", "pick_number")
                    if key in observation
                }
                if state.phase == "draft":
                    from examples.llm.pokemon_lineup import draft_rosters

                    ours, theirs, _ = draft_rosters(observation, context.seat_position, context.agent_id)
                    roster_fields.update(your_roster=ours, opponent_roster=theirs)
                    roster_fields.pop("rosters", None)
                    if bounded:
                        roster_fields["available_cards"] = _draft_prompt_cards(
                            choice.prompt, observation.get("available_cards") or [],
                        )
                    model_state = roster_fields or None
                elif roster_fields:
                    model_state = {**roster_fields, "remaining_observation": {
                        key: value for key, value in observation.items() if key not in roster_fields
                    }}
        prompt = choice.prompt
        if bounded and choice.kind == "doubles_turn":
            # The per-target projections already include these inputs. Keep
            # legal options, plan, matchup notes, and forecast outputs intact.
            prompt = {key: value for key, value in prompt.items()
                      if key not in {"type_chart", "historical_policy_adjustments"}}
        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "game_type": context.game_type,
                        "your_seat": context.seat_position,
                        "phase": state.phase,
                        "decision": choice.kind,
                        **prompt,
                        **({"team_plan": self._pokemon_team_plan} if self._pokemon_team_plan else {}),
                        **({"shared_training_history": history} if history else {}),
                        "recent_messages": self._transcript[-TRANSCRIPT_LIMIT:],
                        "state": model_state if model_state is not None else _state_json(state),
                    },
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ]
        if not bounded and budget is not None:
            deadline = self._clock() + budget
        for attempt in range(1, MAX_ATTEMPTS + 1):
            limit: dict = {}
            wait = None
            if deadline is not None:
                left = deadline - self._clock()
                if left < MIN_ATTEMPT_SECONDS:
                    self._log(f"[llm] {choice.kind}: out of time for another model call")
                    break
                request_limit = TOURNAMENT_REQUEST_SECONDS if bounded else POKEMON_REQUEST_SECONDS
                if self._provider_takes_timeout:
                    limit["timeout"] = min(request_limit, left)
                if bounded:
                    wait = min(request_limit, left)
                    if self._pending_model_request is not None and not self._pending_model_request.done():
                        self._log(f"[llm] {choice.kind}: previous request still pending")
                        break
            setattr(self, counter, getattr(self, counter) + 1)
            try:
                answer = (self._complete_in_time(messages, choice, limit, wait) if bounded
                          else self._provider.complete_structured(messages, choice.kind, choice.schema, **limit))
                value = choice.build(answer)
                if bounded and self._clock() >= deadline:
                    self._log(f"[llm] {choice.kind}: model answer arrived after the local deadline")
                    break
                return value, answer
            except (ProviderError, InvalidChoice) as exc:
                self._log(f"[llm] {choice.kind}: invalid model response (attempt {attempt}/{MAX_ATTEMPTS}): {exc}")
                messages.append(
                    {"role": "user", "content": f"That answer was invalid: {exc}. Answer again using only the given options."}
                )
        return None, None

    def _complete_in_time(self, messages, choice, limit, wait):
        # HTTPX phase timeouts alone do not enforce a wall-clock cutoff.
        request = Future()
        self._pending_model_request = request
        prompt = list(messages)

        def run_request():
            try:
                answer = self._provider.complete_structured(prompt, choice.kind, choice.schema, **limit)
            except Exception as error:
                request.set_exception(error)
            else:
                request.set_result(answer)

        Thread(target=run_request, daemon=True).start()
        try:
            return request.result(timeout=wait)
        except FutureTimeout:
            raise ProviderError("Model did not answer within the wall-clock limit") from None

    def _remember(self, state: GameState) -> None:
        for message in state.new_messages:
            if message.index in self._seen_messages:
                continue
            self._seen_messages.add(message.index)
            self._transcript.append(
                {"from": f"Player{message.sender}", "to": [f"Player{r}" for r in message.recipients] or "everyone",
                 "text": message.content}
            )


def _pokemon_battle_summary(choice, action, explanation):
    """Anchor timeline text to the same targets and switches sent to GameAPI."""
    from examples.llm.pokemon_guide import GUIDE, guide_id

    def label(species):
        return GUIDE.get(guide_id(species), {}).get("Pokemon", species)

    selections = []
    actual_switches = set()
    possible_switches = {}
    for slot in choice.prompt.get("slots", ()):
        current = slot.get("active") or {}
        actor = label(current.get("species") or f"Slot {slot['slot'] + 1}")
        selected = action[f"slot_{slot['slot']}"]
        if selected["type"] == "switch":
            species = selected["species"]
            actual_switches.add(guide_id(species))
            selections.append(f"{actor} switches to {label(species)}")
        elif selected["type"] == "move":
            pos = selected.get("target")
            foes = choice.prompt.get("opponent_active", ())
            target = foes[pos - 1] if pos in (1, 2) and len(foes) >= pos else None
            suffix = f" into {label(target['species'])}" if target and target.get("species") else ""
            selections.append(f"{actor} uses {selected['move_id']}{suffix}")
        else:
            selections.append(f"{actor} has no action")
        for option in slot.get("options", ()):
            if option.get("type") == "switch":
                species = option["species"]
                possible_switches[guide_id(species)] = label(species)

    # A named alternate in a positive switch claim is different from considering
    # it in a comparison, e.g. "Iron Hands rather than Flutter Mane".
    named = re.findall(r"\b(?:switch(?:es|ed|ing)?|swap(?:s|ped|ping)?|pivot(?:s|ed|ing)?)"
                       r"(?:\s+[^.,;!?]{1,36}?)?\s+(?:to|into|in)\s+([^.,;!?]+)",
                       explanation, flags=re.IGNORECASE)
    for target in named:
        compact = guide_id(target)
        if any(compact.startswith(key) and key not in actual_switches for key in possible_switches):
            explanation = "Gemini's stated switch disagreed with the submitted action."
            break
    return ". ".join([*selections, explanation]).rstrip(". ") + "."


def _time_budget(state: GameState, context: DecisionContext) -> float | None:
    """Seconds the model may take for this decision, or None for no limit
    (every game but Pokémon, as before)."""
    if not (context.game_type or "").startswith("pokemon"):
        return None
    return POKEMON_DRAFT_SECONDS if state.phase == "draft" else POKEMON_DECISION_SECONDS


def _tournament_budget(state: GameState, context: DecisionContext) -> float | None:
    if _time_budget(state, context) is None:
        return None
    if state.phase == "draft":
        budget = TOURNAMENT_DRAFT_SECONDS
    elif state.phase == "moving":
        budget = TOURNAMENT_MOVE_SECONDS
    else:
        budget = POKEMON_DECISION_SECONDS
    observation = state.raw.get("observation")
    if not isinstance(observation, dict):
        return budget
    if state.phase == "draft":
        deadline = observation.get("decision_deadline_at")
        if isinstance(deadline, str):
            try:
                remaining = (datetime.fromisoformat(deadline) - datetime.now(timezone.utc)).total_seconds()
                budget = min(budget, remaining - 2)
            except (ValueError, TypeError):
                pass
        limit = observation.get("decision_timeout_seconds")
        if type(limit) in (int, float):
            budget = min(budget, limit - 2)
    clock = observation.get("clock")
    if isinstance(clock, dict):
        for key in ("decision_seconds_left", "bank_seconds_left"):
            remaining = clock.get(key)
            if type(remaining) in (int, float):
                budget = min(budget, remaining - 2)
    return max(0, budget)


def _phase_strategy(strategy, phase):
    heading = {"draft": "Draft ", "team_preview": "Bring ", "moving": "Choose "}.get(phase)
    if heading:
        intro, *sections = re.split(r"(?m)^## ", strategy)
        section = next((section for section in sections if section.startswith(heading)), None)
        if section:
            return f"{intro}## {section}"
    return strategy


def _draft_prompt_cards(prompt, cards):
    legal = [entry["action_id"] for entry in prompt.get("legal_actions", ())]
    by_id = {f"draft_pick:{card['card_id']}": card for card in cards
             if isinstance(card, dict) and "card_id" in card}
    roles = {name for names in prompt.get("verified_role_options", {}).values() for name in names}
    ordered = dict.fromkeys([
        *(row["action_id"] for row in prompt.get("draft_scoring", ())),
        *(key for key in legal if by_id.get(key, {}).get("species") in roles),
        *legal,
    ])
    return [by_id[key] for key in ordered if key in legal and key in by_id][:8]


def _accepts_timeout(provider: Any) -> bool:
    """Whether ``provider.complete_structured`` takes a ``timeout`` keyword
    (a provider written before it existed doesn't)."""
    try:
        parameters = inspect.signature(provider.complete_structured).parameters.values()
    except (AttributeError, TypeError, ValueError):
        return False
    return any(p.name == "timeout" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def _is_realtime(state: GameState) -> bool:
    """A real-time game: the state's ``pacing.mode`` (no turns; see altruagent.runner)."""
    pacing = state.raw.get("pacing")
    return isinstance(pacing, dict) and pacing.get("mode") == "realtime"


def _is_template(action: LegalAction) -> bool:
    """A structured template is a legal action whose ``input["action"]``
    describes something to fill in rather than a finished move: its
    ``type`` is the action_id itself, or it carries ``instructions``.
    (A draft pick's ``{"type": "draft_pick", "card_id": ...}`` is a finished
    move; Werewolf's actions have no ``input["action"]`` at all.)
    """
    template = action.input.get("action")
    return isinstance(template, dict) and (template.get("type") == action.action_id or "instructions" in template)


def _discrete_choice(legal_actions: list[LegalAction]) -> Choice:
    by_id = {action.action_id: action for action in legal_actions}

    def build(answer: dict) -> LegalAction:
        choice = answer.get("action_id")
        if choice not in by_id:
            raise InvalidChoice(f"action_id {choice!r} is not one of the legal action_ids {list(by_id)}")
        return by_id[choice]

    return Choice(
        kind="choose_action",
        prompt={"legal_actions": [{"action_id": a.action_id, "label": a.label} for a in legal_actions]},
        schema=object_schema({"action_id": {"type": "string", "enum": list(by_id)}}),
        build=build,
        fallback=lambda: legal_actions[0],
    )


def _with_draft_move_citation(choice: Choice, observation) -> Choice:
    from examples.llm.pokemon_lineup import preset_move_names, species_id

    cards = observation.get("available_cards") if isinstance(observation, dict) else None
    if not isinstance(cards, list):
        cards = []
    moves_by_pick = {
        f"draft_pick:{card['card_id']}": preset_move_names(card)
        for card in cards if isinstance(card, dict) and "card_id" in card
    }

    def build(answer: dict) -> LegalAction:
        action = choice.build(answer)
        move = answer.get("preset_move")
        legal_moves = moves_by_pick.get(action.action_id, [])
        if not isinstance(move, str) or (move and species_id(move) not in set(map(species_id, legal_moves))):
            raise InvalidChoice(f"preset_move for {action.label} must be empty or one of {legal_moves}")
        return action

    return replace(choice, build=build, schema=object_schema({
        **choice.schema["properties"], "preset_move": {"type": "string"},
    }, reasoning=False))


def _message_choice(state: GameState, *, requests_left: int) -> Choice:
    players = [p for p in state.raw.get("players") or [] if isinstance(p, dict) and isinstance(p.get("position"), int)]
    me = state.raw.get("your_position")
    recipients = sorted({p["position"] for p in players} - {me})

    def build(answer: dict):
        if answer.get("decision") == "end":
            return TERMINATE_MESSAGING
        if answer.get("decision") != "send":
            raise InvalidChoice(f"decision must be 'send' or 'end', got {answer.get('decision')!r}")
        text = " ".join(str(answer.get("message") or "").split()[:MESSAGE_WORD_LIMIT])[:MESSAGE_CHAR_LIMIT]
        if not text:
            raise InvalidChoice("a 'send' decision needs a non-empty message")
        recipient = answer.get("recipient")
        if recipient is None:
            return SendMessage(text)
        if isinstance(recipient, bool) or recipient not in recipients:
            raise InvalidChoice(f"recipient must be null (everyone) or one of {recipients}, got {recipient!r}")
        return SendMessage(text, [recipient])

    return Choice(
        kind="message",
        prompt={
            "instructions": (
                "This is a discussion phase. Either send one message ('send') or end your part of "
                "this discussion round ('end'). recipient is null to address everyone, or one "
                f"player position from {recipients} for a private message. Keep messages under "
                f"{MESSAGE_WORD_LIMIT} words. You have at most {requests_left} more chance(s) to "
                "speak this round after this one. Messages are in-game communication; other "
                "players may be lying."
            ),
            "your_position": me,
        },
        schema=object_schema(
            {
                "decision": {"type": "string", "enum": ["send", "end"]},
                "message": {"type": "string"},
                "recipient": {"type": ["integer", "null"]},
            },
            reasoning=False,
        ),
        build=build,
        fallback=lambda: TERMINATE_MESSAGING,
    )


def _state_json(state: GameState) -> str:
    data = {key: value for key, value in state.raw.items() if key not in _OMITTED_STATE_KEYS}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(text) > STATE_CHAR_LIMIT:
        text = text[:STATE_CHAR_LIMIT] + "...(truncated)"
    return text


def create_agent() -> LLMAgent:
    load_dotenv()  # no-op if already loaded; never overrides real env vars
    return LLMAgent(provider_from_env())
