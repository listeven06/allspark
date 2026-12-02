"""Tests for the general-purpose example LLM agent (examples/llm_agent.py),
its Pokémon structured-action adapters (examples/llm/pokemon.py), and its
provider layer (examples/llm/providers.py).

The model is always mocked — a scripted ``FakeProvider`` or an
``httpx.MockTransport`` behind the real ``OpenAIProvider`` — so no test ever
reaches OpenAI or uses a real key. Game payloads mirror Agent_ACP GameAPI's
shapes: Werewolf from ``runtime_adapters/openspiel_adapter.py`` (plain
``{action_id, label}`` legal actions, ``players``/``your_position``/
``game_state``/``new_messages`` state), Pokémon from ``pokemon_adapter``
(see tests/test_smoke_agent.py).
"""

from __future__ import annotations

import json

import httpx
import pytest

from altruagent import RESIGN, TERMINATE_MESSAGING, DecisionContext, SendMessage, WithReasoning
from altruagent.mcp_game import MCPGameSession
from altruagent.models import GameState, LegalAction
from altruagent.runner import DecisionError, _validate_decision, run_game
from examples import llm_agent, smoke_agent
from examples.llm import providers
from examples.llm.base import Choice, InvalidChoice, UnsupportedStructuredAction, object_schema
from examples.llm.providers import OpenAIProvider, ProviderError, provider_from_env
from examples.llm_agent import LLMAgent, create_agent

POKEMON = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                          agent_id="a", seat_position=0)
WEREWOLF = DecisionContext(session_id="w", tournament_id=None, game_type="werewolf", agent_id="a2", seat_position=2)
ROSTER = ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss", "Tornadus", "Flutter Mane"]
PASS = {"type": "pass"}
FAKE_KEY = "sk-test-DO-NOT-LEAK-1234567890"


# -- fixtures ------------------------------------------------------------------------------


class FakeProvider:
    """Returns scripted answers in order (a dict, or an exception to raise)."""

    model = "fake-model"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list[dict] = []

    def complete_structured(self, messages, schema_name, schema):
        self.calls.append({"messages": [dict(m) for m in messages], "schema_name": schema_name, "schema": schema})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def prompt(self, index=0) -> dict:
        return json.loads(self.calls[index]["messages"][1]["content"])


def _agent(provider, log=None, **kwargs):
    lines = log if log is not None else []
    return LLMAgent(provider, log=lines.append, **kwargs)


def _answer(**fields):
    fields.setdefault("reasoning_summary", "Because it is good.")
    return fields


def _raw_state(*legal, phase="moving", my_turn=True, version=3, terminal=False, **extra):
    state = {
        "session_id": "s",
        "status": "completed" if terminal else "in_progress",
        "phase": phase,
        "is_current_actor": my_turn,
        "is_terminal": terminal,
        "state_version": version,
        "observation": {"turn": 1},
        **extra,
    }
    if my_turn and legal:
        state["legal_actions"] = {"session_id": "s", "state_version": version, "actions": list(legal)}
    return state


def _state(*legal, **kwargs) -> GameState:
    return GameState.from_mcp_state(_raw_state(*legal, **kwargs))


# Pokémon payloads


def _templated(action_id, template):
    return {"action_id": action_id, "label": action_id, "input": {"action_id": action_id, "action": template}}


def _draft(*card_ids):
    return [
        {"action_id": f"draft_pick:{c}", "label": f"Draft {c}",
         "input": {"action_id": f"draft_pick:{c}", "action": {"type": "draft_pick", "card_id": c}}}
        for c in card_ids
    ]


def _lineup():
    return _templated("select_lineup", {"type": "select_lineup", "roster": ROSTER, "bring_count": 4,
                                         "lead_count": 2, "instructions": "Choose exactly 4..."})


def _move(move_id, targets):
    return {"type": "move", "move_id": move_id, "base_power": 80, "category": "physical",
            "move_type": "normal", "current_pp": 10, "accuracy": 100, "targets": targets}


def _switch(species):
    return {"type": "switch", "species": species}


def _doubles(slot_0, slot_1, forced=(False, False)):
    slots = [
        {"slot": 0, "board_position": -1, "active": {"species": "Incineroar"}, "force_switch": forced[0], "options": slot_0},
        {"slot": 1, "board_position": -2, "active": {"species": "Rillaboom"}, "force_switch": forced[1], "options": slot_1},
    ]
    return _templated("doubles_turn", {"type": "doubles_turn", "slots": slots, "target_legend": {"1": "opp A"},
                                        "instructions": "Submit one action per slot..."})


# Werewolf payloads

PLAYERS = [{"position": i, "name": f"Player{i}", "agent_id": f"a{i}"} for i in range(7)]


def _ww_actions(*pairs):
    return [{"action_id": aid, "label": label, "input": {"session_id": "w", "action_id": aid, "state_version": 4}}
            for aid, label in pairs]


def _ww_raw(*legal, phase="moving", sub_phase="day_vote", my_turn=True, version=4, messages=(), terminal=False):
    return _raw_state(
        *legal, phase=phase, my_turn=my_turn, version=version, terminal=terminal,
        observation="You are Player2. Your role: villager.",
        game_type="werewolf", your_position=2, players=PLAYERS, eliminated=False,
        game_state={"phase": sub_phase, "day": 1, "alive": [p["name"] for p in PLAYERS], "dead": []},
        new_messages=[{"seq": m[0], "sender": m[1], "recipients": list(m[3]) if len(m) > 3 else [], "content": m[2],
                       "type": "chat"} for m in messages],
    )


def _ww(*legal, **kwargs) -> GameState:
    return GameState.from_mcp_state(_ww_raw(*legal, **kwargs))


class ScriptedGame:
    """A fake MCPGameSession for the real run_game loop."""

    def __init__(self, states, result, send_results=()):
        self.states = list(states)
        self.result = result
        self.send_results = list(send_results)
        self.play_calls: list[dict] = []
        self.send_calls: list[dict] = []
        self.waits = 0

    def get_state(self):
        return GameState.from_mcp_state(self.states.pop(0))

    def wait_for_update(self, **kwargs):
        self.waits += 1
        return GameState.from_mcp_state(self.states.pop(0))

    def play_action(self, **kwargs):
        self.play_calls.append(kwargs)
        return {"accepted": True, "state": self.states.pop(0)}

    def send_message(self, **kwargs):
        self.send_calls.append(kwargs)
        return self.send_results.pop(0)

    def get_result(self):
        return self.result


RESULT = {"is_terminal": True, "status": "completed", "returns": {"a": 1.0}, "termination_reason": "normal"}


# -- generic core ---------------------------------------------------------------------------


def test_discrete_action_is_one_exact_legal_action_with_reasoning():
    provider = FakeProvider(_answer(action_id="east", reasoning_summary="East reaches the goal fastest."))
    legal = [{"action_id": "north", "label": "Move north"}, {"action_id": "east", "label": "Move east"}]

    decision = _agent(provider).choose_action(_state(*legal), DecisionContext("s", None, "future_maze_game", "a"))

    assert isinstance(decision, WithReasoning)
    assert isinstance(decision.action, LegalAction) and decision.action.action_id == "east"
    assert decision.reasoning_summary == "East reaches the goal fastest."
    schema = provider.calls[0]["schema"]
    assert schema["properties"]["action_id"]["enum"] == ["north", "east"]
    assert schema["additionalProperties"] is False and set(schema["required"]) == {"action_id", "reasoning_summary"}
    prompt = provider.prompt()
    assert prompt["game_type"] == "future_maze_game"
    assert prompt["legal_actions"] == [{"action_id": "north", "label": "Move north"},
                                       {"action_id": "east", "label": "Move east"}]
    assert "authoritative" in provider.calls[0]["messages"][0]["content"]


def test_prompt_state_omits_transport_keys_and_is_capped(monkeypatch):
    monkeypatch.setattr(llm_agent, "STATE_CHAR_LIMIT", 200)
    provider = FakeProvider(_answer(action_id="x"))
    state = _state({"action_id": "x", "label": "x"}, observation={"big": "y" * 5000})

    _agent(provider).choose_action(state, POKEMON)

    text = provider.prompt()["state"]
    assert text.endswith("...(truncated)") and len(text) <= 200 + len("...(truncated)")
    assert '"legal_actions"' not in text


def test_malformed_output_retries_with_the_error_fed_back():
    log: list[str] = []
    provider = FakeProvider(ProviderError("the model's reply was not valid JSON"), _answer(action_id="a"))

    decision = _agent(provider, log).choose_action(_state({"action_id": "a", "label": "A"}), POKEMON)

    assert decision.action.action_id == "a"
    assert "not valid JSON" in provider.calls[1]["messages"][-1]["content"]
    assert any("attempt 1/2" in line for line in log)


def test_illegal_choice_retries():
    provider = FakeProvider(_answer(action_id="nope"), _answer(action_id="b"))

    decision = _agent(provider).choose_action(_state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "b"
    assert "not one of the legal action_ids" in provider.calls[1]["messages"][-1]["content"]


def test_retry_exhaustion_falls_back_to_first_legal_action_and_says_so():
    log: list[str] = []
    provider = FakeProvider(_answer(action_id="nope"), ProviderError("OpenAI request failed (HTTP 500)"))

    decision = _agent(provider, log).choose_action(_state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert len(provider.calls) == llm_agent.MAX_ATTEMPTS
    assert decision.action.action_id == "a"
    assert decision.reasoning_summary.startswith("Fallback")
    assert any("FALLBACK" in line for line in log)


def test_reasoning_summary_is_trimmed_and_capped():
    provider = FakeProvider(_answer(action_id="a", reasoning_summary="  " + "x" * 1000 + "  "))

    decision = _agent(provider).choose_action(_state({"action_id": "a"}), POKEMON)

    assert decision.reasoning_summary == "x" * llm_agent.REASONING_CHAR_LIMIT


def test_unknown_structured_template_fails_safely_without_calling_the_model():
    provider = FakeProvider()
    legal = _templated("submit_plan", {"type": "submit_plan", "plan": "Pass a list of steps", "instructions": "..."})

    with pytest.raises(UnsupportedStructuredAction, match="submit_plan"):
        _agent(provider).choose_action(_state(legal), DecisionContext("s", None, "future_planning_game", "a"))
    assert provider.calls == []


def test_unknown_structured_template_fails_the_match_through_the_runner():
    game = ScriptedGame([_raw_state(_templated("submit_team", {"type": "submit_team", "team": "Pass a list"}))], RESULT)

    with pytest.raises(DecisionError, match="submit_team"):
        run_game(game, POKEMON, _agent(FakeProvider()))
    assert game.play_calls == []


def test_template_detection_treats_concrete_payloads_as_ordinary_actions():
    # A draft pick's input.action is a finished move, not a template.
    provider = FakeProvider(_answer(action_id="draft_pick:b"))

    decision = _agent(provider).choose_action(_state(*_draft("a", "b"), phase="draft"), POKEMON)

    assert decision.action.action_id == "draft_pick:b"
    assert provider.calls[0]["schema_name"] == "choose_action"


def test_a_new_structured_game_only_needs_an_adapter():
    def plan_adapter(action, state):
        steps = action.input["action"]["steps"]

        def build(answer):
            if answer.get("step") not in steps:
                raise InvalidChoice("unknown step")
            return {"type": "submit_plan", "step": answer["step"]}

        return Choice("submit_plan", {"steps": steps}, object_schema({"step": {"type": "string", "enum": steps}}),
                      build, lambda: {"type": "submit_plan", "step": steps[0]})

    provider = FakeProvider(_answer(step="scout"))
    legal = _templated("submit_plan", {"type": "submit_plan", "steps": ["build", "scout"], "instructions": "..."})

    decision = _agent(provider, adapters={"submit_plan": plan_adapter}).choose_action(_state(legal), POKEMON)

    assert decision.action == {"type": "submit_plan", "step": "scout"}


def test_no_legal_actions_is_a_clear_error():
    with pytest.raises(InvalidChoice):
        _agent(FakeProvider()).choose_action(GameState.from_mcp_state({"session_id": "s"}), POKEMON)


# -- Pokémon ---------------------------------------------------------------------------------


def test_pokemon_draft_pick():
    observation = {"phase": "draft", "available_cards": [{"card_id": "b", "species": "Incineroar"}], "rosters": {}}
    provider = FakeProvider(_answer(action_id="draft_pick:b", reasoning_summary="Incineroar for Intimidate."))

    decision = _agent(provider).choose_action(_state(*_draft("a", "b"), phase="draft", observation=observation), POKEMON)

    assert decision.action.action_id == "draft_pick:b"
    assert decision.reasoning_summary == "Incineroar for Intimidate."
    prompt = provider.prompt()
    assert prompt["phase"] == "draft" and "Incineroar" in prompt["state"]


def test_pokemon_lineup_uses_model_bring_and_leads():
    provider = FakeProvider(_answer(bring=["Urshifu", "Amoonguss", "Incineroar", "Tornadus"], leads=["Tornadus", "Urshifu"]))

    decision = _agent(provider).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action == {"type": "select_lineup", "bring": ["Urshifu", "Amoonguss", "Incineroar", "Tornadus"],
                               "leads": ["Tornadus", "Urshifu"]}
    assert provider.calls[0]["schema"]["properties"]["bring"]["items"]["enum"] == ROSTER
    assert provider.prompt()["roster"] == ROSTER


@pytest.mark.parametrize(
    "bring, leads",
    [
        (["Urshifu", "Amoonguss", "Incineroar"], ["Urshifu", "Amoonguss"]),
        (["Urshifu", "Urshifu", "Incineroar", "Tornadus"], ["Urshifu", "Tornadus"]),
        (["Urshifu", "Amoonguss", "Incineroar", "Mew"], ["Urshifu", "Amoonguss"]),
        (["Urshifu", "Amoonguss", "Incineroar", "Tornadus"], ["Rillaboom", "Urshifu"]),
    ],
)
def test_pokemon_invalid_lineup_is_retried(bring, leads):
    provider = FakeProvider(_answer(bring=bring, leads=leads), _answer(bring=ROSTER[:4], leads=ROSTER[:2]))

    decision = _agent(provider).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action["bring"] == ROSTER[:4]
    assert len(provider.calls) == 2


def test_pokemon_normal_doubles_move():
    provider = FakeProvider(_answer(slot_0={"option": 1, "target": 2}, slot_1={"option": 0, "target": 1}))
    legal = _doubles([_move("fakeout", [1, 2]), _move("flareblitz", [1, 2]), _switch("Amoonguss")],
                     [_move("grassyglide", [1, 2]), _switch("Amoonguss")])

    decision = _agent(provider).choose_action(_state(legal), POKEMON)

    assert decision.action == {
        "type": "doubles_turn",
        "slot_0": {"type": "move", "move_id": "flareblitz", "target": 2},
        "slot_1": {"type": "move", "move_id": "grassyglide", "target": 1},
    }
    assert provider.prompt()["slots"][0]["options"][1]["move_id"] == "flareblitz"


def test_pokemon_target_must_be_legal_and_targetless_moves_omit_it():
    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}),
        _answer(slot_0={"option": 0, "target": -2}, slot_1={"option": 0, "target": None}),
    )

    decision = _agent(provider).choose_action(_state(_doubles([_move("pollenpuff", [-2, 1])], [_move("protect", [])])), POKEMON)

    assert decision.action["slot_0"] == {"type": "move", "move_id": "pollenpuff", "target": -2}
    assert decision.action["slot_1"] == {"type": "move", "move_id": "protect"}
    assert "not legal for pollenpuff" in provider.calls[1]["messages"][-1]["content"]


def test_pokemon_forced_switch():
    provider = FakeProvider(_answer(slot_0={"option": 1, "target": None}, slot_1={"option": 0, "target": None}))

    decision = _agent(provider).choose_action(
        _state(_doubles([_switch("Amoonguss"), _switch("Tornadus")], [PASS], forced=(True, False))), POKEMON
    )

    assert decision.action["slot_0"] == {"type": "switch", "species": "Tornadus"}
    assert decision.action["slot_1"] == PASS


def test_pokemon_double_switch_conflict_is_retried():
    options = [_switch("Amoonguss"), _switch("Tornadus")]
    provider = FakeProvider(
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 0, "target": None}),
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 1, "target": None}),
    )

    decision = _agent(provider).choose_action(_state(_doubles(options, list(options), forced=(True, True))), POKEMON)

    assert decision.action["slot_1"] == {"type": "switch", "species": "Tornadus"}
    assert "same Pokémon" in provider.calls[1]["messages"][-1]["content"]


def test_pokemon_pass_only_slot_and_both_pass_rule():
    provider = FakeProvider(
        _answer(slot_0={"option": 1, "target": None}, slot_1={"option": 1, "target": None}),  # both pass: invalid
        _answer(slot_0={"option": 0, "target": None}, slot_1={"option": 1, "target": None}),
    )

    decision = _agent(provider).choose_action(
        _state(_doubles([_switch("Amoonguss"), PASS], [_switch("Amoonguss"), PASS], forced=(True, True))), POKEMON
    )

    assert decision.action["slot_0"] == {"type": "switch", "species": "Amoonguss"}
    assert decision.action["slot_1"] == PASS


def test_pokemon_retry_exhaustion_uses_smoke_agent_fallback():
    legal = _doubles([_move("fakeout", [-2, 1]), _move("protect", [])], [_switch("Amoonguss"), PASS])
    bad = _answer(slot_0={"option": 9, "target": None}, slot_1={"option": 0, "target": None})

    decision = _agent(FakeProvider(bad, dict(bad))).choose_action(_state(legal), POKEMON)

    assert decision.action == smoke_agent.choose_action(_state(legal), POKEMON)
    assert decision.reasoning_summary.startswith("Fallback")


def test_pokemon_malformed_template_raises_before_any_model_call():
    provider = FakeProvider()

    with pytest.raises(smoke_agent.SmokeAgentError):
        _agent(provider).choose_action(_state(_templated("doubles_turn", {"type": "doubles_turn", "slots": []})), POKEMON)
    assert provider.calls == []


def test_pokemon_full_loop_keeps_reasoning_local_and_skips_waits():
    provider = FakeProvider(
        _answer(action_id="draft_pick:b", reasoning_summary="Took Incineroar for Intimidate."),
        _answer(slot_0={"option": 0, "target": 1}, slot_1={"option": 0, "target": None},
                reasoning_summary="Fake Out their lead while Rillaboom sets up."),
    )
    game = ScriptedGame(
        [
            _raw_state(phase="draft", my_turn=False, version=1),
            _raw_state(*_draft("a", "b"), phase="draft", version=2),
            _raw_state(phase="moving", my_turn=False, version=3),
            _raw_state(_doubles([_move("fakeout", [1, 2])], [PASS]), version=4),
            _raw_state(phase="moving", my_turn=False, version=5),
            _raw_state(phase="moving", my_turn=False, version=6, terminal=True),
        ],
        RESULT,
    )

    local_log = []
    final = run_game(game, POKEMON, _agent(provider, log=local_log))

    assert final.is_terminal
    assert len(provider.calls) == 2 and game.waits == 3
    assert any("Took Incineroar for Intimidate." in line for line in local_log)
    assert any("Fake Out their lead while Rillaboom sets up." in line for line in local_log)
    assert game.play_calls[0]["action_id"] == "draft_pick:b"
    assert "reasoning_summary" not in game.play_calls[0]
    assert game.play_calls[1]["action"]["type"] == "doubles_turn"
    assert "reasoning_summary" not in game.play_calls[1]


# -- Werewolf ---------------------------------------------------------------------------------


def test_werewolf_night_action():
    provider = FakeProvider(_answer(action_id="3", reasoning_summary="I checked Player3 because they were quiet."))
    state = _ww(*_ww_actions(("0", "Investigate Player0"), ("3", "Investigate Player3")), sub_phase="night_seer")

    decision = _agent(provider).choose_action(state, WEREWOLF)

    assert decision.action.action_id == "3"
    prompt = provider.prompt()
    assert "night_seer" in prompt["state"] and "Your role: villager" in prompt["state"]
    assert provider.calls[0]["schema"]["properties"]["action_id"]["enum"] == ["0", "3"]


def test_werewolf_day_vote_including_abstain_option():
    provider = FakeProvider(_answer(action_id="4", reasoning_summary="I voted for Player4; their votes are suspicious."))
    state = _ww(*_ww_actions(("0", "Vote to lynch Player0"), ("4", "Vote to lynch Player4"), ("7", "Abstain")))

    decision = _agent(provider).choose_action(state, WEREWOLF)

    play = _validate_decision(decision, state.legal_actions)
    assert (play.action_id, play.reasoning_summary) == ("4", "I voted for Player4; their votes are suspicious.")


def test_werewolf_message_send_broadcast_and_private():
    provider = FakeProvider(
        {"decision": "send", "message": "Player4 is lying.", "recipient": None},
        {"decision": "send", "message": "Let's vote 4.", "recipient": 5},
    )
    agent = _agent(provider)

    first = agent.choose_message(_ww(phase="messaging", messages=[(0, 4, "I am the seer.")]), WEREWOLF)
    second = agent.choose_message(_ww(phase="messaging"), WEREWOLF)

    assert isinstance(first, SendMessage) and first.content == "Player4 is lying." and first.recipients == []
    assert second.recipients == [5]
    schema = provider.calls[0]["schema"]
    assert "reasoning_summary" not in schema["properties"]  # chat and public reasoning are separate
    prompt = provider.prompt()
    assert prompt["recent_messages"] == [{"from": "Player4", "to": "everyone", "text": "I am the seer."}]
    assert prompt["decision"] == "message"


def test_werewolf_message_invalid_recipient_retries_and_long_text_is_capped():
    provider = FakeProvider(
        {"decision": "send", "message": "hi", "recipient": 2},  # self
        {"decision": "send", "message": "word " * 100, "recipient": None},
    )

    message = _agent(provider).choose_message(_ww(phase="messaging"), WEREWOLF)

    assert len(message.content.split()) == llm_agent.MESSAGE_WORD_LIMIT
    assert "recipient must be" in provider.calls[1]["messages"][-1]["content"]


def test_werewolf_discussion_round_is_bounded_and_ends():
    provider = FakeProvider(
        {"decision": "send", "message": "one", "recipient": None},
        {"decision": "send", "message": "two", "recipient": None},
    )
    agent = _agent(provider)
    state = _ww(phase="messaging", version=5)

    replies = [agent.choose_message(state, WEREWOLF) for _ in range(4)]

    assert [r.content for r in replies[:2]] == ["one", "two"]
    assert replies[2] is TERMINATE_MESSAGING and replies[3] is TERMINATE_MESSAGING
    assert agent.message_calls == llm_agent.MESSAGE_REQUESTS_PER_ROUND == 2


def test_werewolf_model_ending_the_round_stops_further_message_calls_until_next_round():
    provider = FakeProvider({"decision": "end", "message": "", "recipient": None},
                            {"decision": "end", "message": "", "recipient": None})
    agent = _agent(provider)

    assert agent.choose_message(_ww(phase="messaging", version=5), WEREWOLF) is TERMINATE_MESSAGING
    assert agent.choose_message(_ww(phase="messaging", version=5), WEREWOLF) is TERMINATE_MESSAGING
    assert agent.message_calls == 1
    agent.choose_message(_ww(phase="messaging", version=9), WEREWOLF)  # next day's round
    assert agent.message_calls == 2


def test_werewolf_message_fallback_ends_the_round():
    log: list[str] = []
    provider = FakeProvider({"decision": "shout"}, ProviderError("OpenAI request failed (HTTP 500)"))

    assert _agent(provider, log).choose_message(_ww(phase="messaging"), WEREWOLF) is TERMINATE_MESSAGING
    assert any("FALLBACK" in line for line in log)


def test_werewolf_full_loop():
    """Wait -> night action -> discussion (send, end, auto-end) -> day vote -> wait -> terminal."""
    provider = FakeProvider(
        _answer(action_id="3", reasoning_summary="Night: I chose Player3."),
        {"decision": "send", "message": "I think Player4 is a wolf.", "recipient": None},
        {"decision": "end", "message": "", "recipient": None},
        _answer(action_id="4", reasoning_summary="I voted for Player4 because of their claims."),
    )
    night = _ww_actions(("0", "Kill Player0"), ("3", "Kill Player3"))
    vote = _ww_actions(("0", "Vote to lynch Player0"), ("4", "Vote to lynch Player4"), ("7", "Abstain"))
    game = ScriptedGame(
        [
            _ww_raw(my_turn=False, sub_phase="night_wolf", version=1),                        # get_state: waiting
            _ww_raw(*night, sub_phase="night_wolf", version=1),                                # wait -> my night move
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(0, 5, "Morning.")]),  # after move
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(1, 2, "I think..."), (2, 4, "Not me!")]),
            _ww_raw(phase="messaging", my_turn=False, version=2, messages=[(3, 6, "Vote soon.")]),
            _ww_raw(*vote, version=2),                                                         # get_state: vote
            _ww_raw(my_turn=False, version=3),                                                 # after vote
            _ww_raw(my_turn=False, version=4, terminal=True),                                  # wait -> over
        ],
        RESULT,
        send_results=[{"phase": "messaging"}, {"phase": "messaging"}, {"phase": "moving"}],
    )
    agent = _agent(provider)

    final = run_game(game, WEREWOLF, agent)

    assert final.is_terminal
    assert (agent.decision_calls, agent.message_calls) == (2, 2)
    assert provider.answers == []
    assert [c["action_id"] for c in game.play_calls] == ["3", "4"]
    assert game.play_calls[1]["reasoning_summary"] == "I voted for Player4 because of their claims."
    assert [c["message_type"] for c in game.send_calls] == ["chat", "terminate", "terminate"]
    assert game.send_calls[0]["content"] == "I think Player4 is a wolf."
    assert game.send_calls[0]["content"] != game.play_calls[1]["reasoning_summary"]
    vote_prompt = provider.prompt(3)
    assert {"from": "Player4", "to": "everyone", "text": "Not me!"} in vote_prompt["recent_messages"]


def test_no_model_call_while_waiting_or_after_terminal():
    provider = FakeProvider()
    game = ScriptedGame(
        [_ww_raw(my_turn=False, version=1), _ww_raw(my_turn=False, version=1), _ww_raw(my_turn=False, version=2, terminal=True)],
        RESULT,
    )

    run_game(game, WEREWOLF, _agent(provider))

    assert provider.calls == [] and game.waits == 2


# -- reasoning plumbing -------------------------------------------------------------------------


def test_with_reasoning_validates_inner_action_and_rejects_resign():
    legal = _state(*_draft("a")).legal_actions

    play = _validate_decision(WithReasoning(legal[0], "Good pick."), legal)

    assert (play.action_id, play.reasoning_summary) == ("draft_pick:a", "Good pick.")
    with pytest.raises(DecisionError):
        _validate_decision(WithReasoning(RESIGN, "x"), legal)
    with pytest.raises(DecisionError):
        _validate_decision(WithReasoning("draft_pick:nope", "x"), legal)


def test_mcp_play_action_sends_reasoning_summary_only_when_given(monkeypatch):
    import altruagent.mcp_game as mcp_game_module

    calls = []
    monkeypatch.setattr(mcp_game_module, "call_tool", lambda client, url, tool, args: calls.append(args) or {})
    game = MCPGameSession(object(), session_id="s", game_server_url="https://g.example.test")

    game.play_action(action_id="x", state_version=1)
    game.play_action(action={"type": "t"}, state_version=2, reasoning_summary="Because.")

    assert "reasoning_summary" not in calls[0]
    assert calls[1] == {"session_id": "s", "state_version": 2, "action": {"type": "t"}, "reasoning_summary": "Because."}


# -- provider -----------------------------------------------------------------------------------------


def _openai(handler, **kwargs):
    return OpenAIProvider(FAKE_KEY, "gpt-test", base_url="https://openai.example.test/v1",
                          transport=httpx.MockTransport(handler), **kwargs)


def test_openai_request_uses_strict_json_schema_bearer_key_and_base_url():
    seen = {}

    def handler(request):
        seen.update(auth=request.headers["authorization"], url=str(request.url), body=json.loads(request.content))
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    answer = _openai(handler).complete_structured([{"role": "user", "content": "hi"}], "choose_action", {"type": "object"})

    assert answer == {"action_id": "a", "reasoning_summary": "ok"}
    assert seen["auth"] == f"Bearer {FAKE_KEY}"
    assert seen["url"] == "https://openai.example.test/v1/chat/completions"
    assert seen["body"]["model"] == "gpt-test"
    assert seen["body"]["response_format"]["json_schema"] == {"name": "choose_action", "strict": True,
                                                             "schema": {"type": "object"}}


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": "[1, 2]"}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": None, "refusal": "no"}}]}),
        httpx.Response(200, json={"unexpected": True}),
    ],
)
def test_openai_malformed_replies_raise_provider_error(response):
    with pytest.raises(ProviderError):
        _openai(lambda request: response).complete_structured([], "x", {})


def test_api_key_never_appears_in_errors_logs_or_repr(capsys):
    def handler(request):
        # Real providers can echo part of the key in an auth error body.
        return httpx.Response(401, json={"error": {"message": f"Incorrect API key provided: {FAKE_KEY}"}})

    provider = _openai(handler)
    agent = LLMAgent(provider)  # default log=print

    decision = agent.choose_action(_state({"action_id": "a"}), POKEMON)
    agent.choose_message(_ww(phase="messaging"), WEREWOLF)

    out = capsys.readouterr().out
    assert "HTTP 401" in out and "FALLBACK" in out
    assert FAKE_KEY not in out
    assert FAKE_KEY not in repr(provider) and FAKE_KEY not in repr(agent) and FAKE_KEY not in repr(decision)
    with pytest.raises(ProviderError) as exc_info:
        provider.complete_structured([], "x", {})
    assert FAKE_KEY not in str(exc_info.value)


def test_network_error_message_hides_key():
    def handler(request):
        raise httpx.ConnectError(f"failed for {FAKE_KEY}")

    with pytest.raises(ProviderError) as exc_info:
        _openai(handler).complete_structured([], "x", {})

    assert FAKE_KEY not in str(exc_info.value) and exc_info.value.__cause__ is None


def test_provider_from_env_configures_model_and_base_url(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-custom")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.test/v1/")

    provider = provider_from_env()

    assert provider.model == "gpt-custom"
    assert str(provider._http.base_url) == "https://proxy.example.test/v1/"


def test_provider_from_env_defaults(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    provider = provider_from_env()

    assert provider.model == providers.DEFAULT_OPENAI_MODEL == "gpt-4o-mini"
    assert str(provider._http.base_url).startswith(providers.DEFAULT_OPENAI_BASE_URL)


def test_create_agent_without_key_fails_clearly(monkeypatch):
    monkeypatch.setattr(llm_agent, "load_dotenv", lambda: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        create_agent()


def test_create_agent_builds_an_llm_agent_with_the_pokemon_adapters(monkeypatch):
    monkeypatch.setattr(llm_agent, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)

    agent = create_agent()

    assert isinstance(agent, LLMAgent)
    assert set(llm_agent.STRUCTURED_ADAPTERS) == {"select_lineup", "doubles_turn"}


def _named_move(move_id, target_options):
    move = _move(move_id, [t["target"] for t in target_options])
    move["target_options"] = target_options
    return move


def test_pokemon_prompt_names_every_target_and_sends_the_integer_back():
    # The real turn-4 board: own [Dondozo, Chien-Pao] vs [Hatterene, Cresselia].
    # The model once attacked its own Dondozo reading -1 as a foe.
    wave_crash = _named_move("wavecrash", [
        {"target": -2, "side": "ally", "species": "chienpao"},
        {"target": 1, "side": "opponent", "species": "hatterene"},
        {"target": 2, "side": "opponent", "species": "cresselia"},
    ])
    sacred_sword = _named_move("sacredsword", [
        {"target": -1, "side": "ally", "species": "dondozo"},
        {"target": 1, "side": "opponent", "species": "hatterene"},
        {"target": 2, "side": "opponent", "species": "cresselia"},
    ])
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": 1}, slot_1={"option": 0, "target": -1}))

    decision = _agent(provider).choose_action(_state(_doubles([wave_crash], [sacred_sword])), POKEMON)

    prompt = provider.prompt()
    slot_1_targets = prompt["slots"][1]["options"][0]["targets"]
    assert slot_1_targets == [
        {"target": -1, "is": "ALLY dondozo — your OTHER active Pokémon (legal, but it hits your own side)"},
        {"target": 1, "is": "OPPONENT hatterene"},
        {"target": 2, "is": "OPPONENT cresselia"},
    ]
    assert "target_options" not in prompt["slots"][1]["options"][0]
    for word in ("SELF", "ALLY", "OPPONENT"):
        assert word in prompt["instructions"]
    # Ally targeting stays legal, and GameAPI still receives the plain integer.
    assert decision.action["slot_0"] == {"type": "move", "move_id": "wavecrash", "target": 1}
    assert decision.action["slot_1"] == {"type": "move", "move_id": "sacredsword", "target": -1}


def test_pokemon_self_and_targetless_moves_are_named_too():
    acupressure = _named_move("acupressure", [
        {"target": -1, "side": "self", "species": "dondozo"},
        {"target": -2, "side": "ally", "species": "chienpao"},
    ])
    protect = _named_move("protect", [{"target": 0, "side": "none", "species": None}])
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": -1}, slot_1={"option": 0, "target": 0}))

    _agent(provider).choose_action(_state(_doubles([acupressure], [protect])), POKEMON)

    slots = provider.prompt()["slots"]
    assert slots[0]["options"][0]["targets"][0]["is"] == "SELF dondozo — this Pokémon itself"
    assert slots[1]["options"][0]["targets"] == [
        {"target": 0, "is": "no target needed (self, field or spread move)"}
    ]


def test_pokemon_prompt_without_target_options_keeps_the_raw_integers():
    # An older GameAPI that sends no target_options: unchanged behaviour.
    provider = FakeProvider(_answer(slot_0={"option": 0, "target": 2}, slot_1={"option": 0, "target": None}))

    _agent(provider).choose_action(_state(_doubles([_move("fakeout", [1, 2])], [PASS])), POKEMON)

    assert provider.prompt()["slots"][0]["options"][0]["targets"] == [1, 2]


# -- Pokémon's clocks: 55 s per battle decision, 90 s at Team Preview, 15 s per draft pick ------


class TimedProvider:
    """A provider that takes ``timeout`` and spends scripted seconds on a fake clock."""

    model = "fake-model"

    def __init__(self, clock, *steps, honors_timeout=True):
        self.clock = clock
        self.steps = list(steps)  # (seconds spent, answer or exception)
        self.honors_timeout = honors_timeout
        self.timeouts: list[float | None] = []

    def complete_structured(self, messages, schema_name, schema, *, timeout=None):
        self.timeouts.append(timeout)
        spent, answer = self.steps.pop(0)
        if self.honors_timeout and timeout is not None and spent > timeout:
            self.clock["t"] += timeout
            raise ProviderError("OpenAI request failed (ReadTimeout)")
        self.clock["t"] += spent
        if isinstance(answer, Exception):
            raise answer
        return answer


def _timed_agent(provider, clock, log=None):
    return LLMAgent(provider, log=(log if log is not None else []).append, clock=lambda: clock["t"])


def test_a_pokemon_battle_decision_never_waits_longer_than_its_budget_even_when_the_model_hangs():
    clock = {"t": 0.0}
    legal = _doubles([_move("fakeout", [-2, 1]), _move("protect", [])], [_switch("Amoonguss"), PASS])
    provider = TimedProvider(clock, (999, None), (999, None))
    log: list[str] = []

    decision = _timed_agent(provider, clock, log).choose_action(_state(legal), POKEMON)

    assert decision.action == smoke_agent.choose_action(_state(legal), POKEMON)  # the fallback, in time
    assert clock["t"] <= llm_agent.POKEMON_DECISION_SECONDS < 45  # Showdown plays a default move at 55 s
    assert provider.timeouts == [llm_agent.POKEMON_REQUEST_SECONDS,
                                 llm_agent.POKEMON_DECISION_SECONDS - llm_agent.POKEMON_REQUEST_SECONDS]
    assert any("FALLBACK" in line for line in log)


def test_a_slow_invalid_first_answer_leaves_the_retry_only_the_time_that_is_left():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (20, _answer(action_id="nope")), (5, _answer(action_id="b")))

    decision = _timed_agent(provider, clock).choose_action(
        _state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "b"
    assert provider.timeouts == [25.0, 20.0]


def test_no_retry_is_started_with_almost_no_time_left():
    clock = {"t": 0.0}
    # A request that overran its timeout (slow DNS, a proxy) leaves 2 s: too little to try again.
    provider = TimedProvider(clock, (38, _answer(action_id="nope")), honors_timeout=False)
    log: list[str] = []

    decision = _timed_agent(provider, clock, log).choose_action(
        _state({"action_id": "a"}, {"action_id": "b"}), POKEMON)

    assert decision.action.action_id == "a" and len(provider.timeouts) == 1
    assert any("out of time" in line for line in log)


def test_team_preview_fits_its_90_seconds():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (999, None), (999, None))

    decision = _timed_agent(provider, clock).choose_action(_state(_lineup(), phase="team_preview"), POKEMON)

    assert decision.action["type"] == "select_lineup"
    assert clock["t"] <= llm_agent.POKEMON_DECISION_SECONDS < 90


def test_a_draft_pick_fits_its_15_seconds():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (999, None), (999, None))

    decision = _timed_agent(provider, clock).choose_action(_state(*_draft("a", "b"), phase="draft"), POKEMON)

    assert decision.action.action_id == "draft_pick:a"
    assert clock["t"] <= llm_agent.POKEMON_DRAFT_SECONDS < 15
    assert provider.timeouts[0] == llm_agent.POKEMON_DRAFT_SECONDS


def test_tournament_draft_charges_preparation_to_the_local_budget(monkeypatch):
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (999, None))
    agent = LLMAgent(provider, clock=lambda: clock["t"], tournament_timing=True, log=lambda _: None)
    build_choice = agent._action_choice

    def slow_preparation(state, context):
        clock["t"] += 2
        return build_choice(state, context)

    monkeypatch.setattr(agent, "_action_choice", slow_preparation)
    result = agent.choose_action(_state(*_draft("a", "b"), phase="draft"), POKEMON)
    assert provider.timeouts == [llm_agent.TOURNAMENT_DRAFT_SECONDS - 2]
    assert clock["t"] == llm_agent.TOURNAMENT_DRAFT_SECONDS
    assert result.action.action_id == "draft_pick:a"


def test_tournament_moving_uses_live_clock_and_rejects_late_answer():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (8, _answer(action_id="b")), honors_timeout=False)
    agent = LLMAgent(provider, clock=lambda: clock["t"], tournament_timing=True, log=lambda _: None)
    state = _state({"action_id": "a"}, {"action_id": "b"},
                   observation={"clock": {"decision_seconds_left": 9}})
    assert agent.choose_action(state, POKEMON).action.action_id == "a"
    assert provider.timeouts == [7.0]


def test_wall_clock_guard_releases_agent_while_provider_is_still_waiting():
    from threading import Event

    class WaitingProvider:
        def complete_structured(self, *args, **kwargs):
            release.wait(2)
            return _answer(action_id="a")

    release = Event()
    agent = LLMAgent(WaitingProvider(), tournament_timing=True)
    choice = agent._action_choice(_state(*_draft("a"), phase="draft"), POKEMON)
    try:
        with pytest.raises(ProviderError, match="wall-clock limit"):
            agent._complete_in_time([], choice, {}, 0.03)
        assert not agent._pending_model_request.done()
    finally:
        release.set()
    assert agent._pending_model_request.result(timeout=1)["action_id"] == "a"


def test_werewolf_keeps_its_old_timing():
    clock = {"t": 0.0}
    provider = TimedProvider(clock, (70, _answer(action_id="1")))

    decision = _timed_agent(provider, clock).choose_action(_ww(*_ww_actions(("1", "Player1"))), WEREWOLF)

    assert decision.action.action_id == "1" and provider.timeouts == [None]


def test_a_provider_without_a_timeout_parameter_still_works_and_only_its_attempts_are_limited():
    clock = {"t": 0.0}

    class OldProvider:
        model = "old"

        def __init__(self):
            self.calls = 0

        def complete_structured(self, messages, schema_name, schema):
            self.calls += 1
            clock["t"] += 39
            return _answer(action_id="nope")

    provider = OldProvider()
    decision = _timed_agent(provider, clock).choose_action(_state({"action_id": "a"}), POKEMON)

    assert decision.action.action_id == "a" and provider.calls == 1


def test_openai_provider_applies_a_per_request_timeout_only_when_asked():
    seen = []

    def handler(request):
        seen.append(request.extensions.get("timeout"))
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    provider = _openai(handler)
    provider.complete_structured([], "x", {})
    provider.complete_structured([], "x", {}, timeout=12.5)

    assert seen[0]["read"] == providers.REQUEST_TIMEOUT_SECONDS
    assert seen[1] == {"connect": 12.5, "read": 12.5, "write": 12.5, "pool": 12.5}


def test_the_real_openai_provider_is_given_the_pokemon_timeout():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"]["read"])
        content = json.dumps({"action_id": "a", "reasoning_summary": "ok"})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    LLMAgent(_openai(handler), log=lambda line: None).choose_action(_state({"action_id": "a"}), POKEMON)
    LLMAgent(_openai(handler), log=lambda line: None).choose_action(_ww(*_ww_actions(("1", "Player1"))), WEREWOLF)

    assert seen[0] <= llm_agent.POKEMON_REQUEST_SECONDS
    assert seen[1] == providers.REQUEST_TIMEOUT_SECONDS


def test_roster_model_uses_scored_draft_and_compact_turn_context():
    from examples.llm import pokemon
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice, paired_draft_actions

    provider = FakeProvider(_answer(action_id="draft_pick:vgc-rillaboom", preset_move="Grassy Glide"),
                            _answer(slot_0=0, slot_1=0))
    agent = _agent(provider, pokemon_strategy="Use the live preset.", pokemon_lineup=PracticeLineup(None),
                   adapters={**pokemon.ADAPTERS, "draft_pick": paired_draft_actions,
                             "doubles_turn": numbered_doubles_choice})
    cards = [{"species": "Rillaboom", "card_id": "vgc-rillaboom", "evs": {"spe": 148}, "nature": "Adamant",
              "moves": ["Grassy Glide"]}]
    context = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                              agent_id="a1", seat_position=0)
    draft = _state(*_draft("vgc-rillaboom"), phase="draft", observation={"available_cards": cards, "pick_number": 1})
    agent.choose_action(draft, context)
    assert provider.prompt()["draft_scoring"][0]["action_id"] == "draft_pick:vgc-rillaboom"
    draft_system = provider.calls[0]["messages"][0]["content"]
    assert f"Draft deadline: return the required JSON within {llm_agent.POKEMON_DRAFT_SECONDS:g} seconds" in draft_system
    assert "start with its top picks" in draft_system
    turn = _state(_doubles([_move("tackle", [1])], [_move("tackle", [1])]),
                  observation={"turn": 2, "opponent_active_pokemon": [{"species": "Kingambit"}],
                               "protocol_log": ["|turn|2", "UNRELATED LOG CONTENT"]})
    agent.choose_action(turn, context)
    prompt = provider.prompt(1)
    assert "Draft deadline" not in provider.calls[1]["messages"][0]["content"]
    assert prompt["state"] == {"turn": 2}
    assert {r["species"]: r["speed"] for r in prompt["speed_order"]["normal_priority"]}["Rillaboom"] == 124
    assert set(prompt["strategy_guide"]) == {"Incineroar", "Rillaboom", "Kingambit"}
    presets = {row["species"]: row for row in prompt["fixed_presets"]}
    assert set(presets) == {"Incineroar", "Rillaboom", "Kingambit"}
    assert presets["Rillaboom"]["evs"] == {"spe": 148} and presets["Rillaboom"]["nature"] == "Adamant"
    assert "Grassy Glide" in presets["Rillaboom"]["moves"] and len(presets["Rillaboom"]["moves"]) == 4


def test_roster_model_retries_a_draft_move_citation_outside_the_live_preset():
    from examples.llm import pokemon
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import paired_draft_actions

    action_id = "draft_pick:vgc-lucario"
    card = {"species": "Lucario", "card_id": "vgc-lucario", "level": 50, "nature": "Jolly",
            "evs": {"atk": 252, "spe": 252}, "ability": "Inner Focus", "item": "Focus Sash",
            "moves": ["Close Combat", "Bullet Punch", "Poison Jab", "Protect"]}
    provider = FakeProvider(_answer(action_id=action_id, preset_move="Fake Out"),
                            _answer(action_id=action_id, preset_move="Bullet Punch",
                                    reasoning_summary="Adds priority and Steel coverage."))
    lineup = PracticeLineup(None)
    agent = _agent(provider, pokemon_lineup=lineup, adapters={**pokemon.ADAPTERS, "draft_pick": paired_draft_actions})
    draft = _state(*_draft("vgc-lucario"), phase="draft", observation={"available_cards": [card]})
    decision = agent.choose_action(draft, POKEMON)

    assert "fixed open-roster presets" in provider.calls[0]["messages"][0]["content"]
    assert provider.prompt()["state"]["available_cards"] == [card]
    assert "preset_move" in provider.calls[0]["schema"]["required"]
    assert "preset_move for Draft vgc-lucario must be empty or one of" in provider.calls[1]["messages"][-1]["content"]
    assert decision.action.action_id == action_id
    assert decision.reasoning_summary == "Preset move: Bullet Punch. Adds priority and Steel coverage."

    lineup.observe({"your_roster": [{"species": "Lucario", "moves": ["bulletpunch"], "item": None}]})
    assert lineup.cards["lucario"]["moves"] == card["moves"]
    assert lineup.cards["lucario"]["item"] == card["item"]


@pytest.mark.parametrize("wrong_setter", ["Cresselia", "Porygon2"])
def test_pokemon_preview_rejects_a_false_or_benched_trick_room_setter(wrong_setter):
    from examples.llm.pokemon_lineup import PracticeLineup

    roster = ["Incineroar", "Cresselia", "Ursaluna", "Torkoal", "Indeedee-F", "Porygon2"]
    template = _lineup()
    template["input"]["action"]["roster"] = roster
    preview = _state(template, phase="team_preview")
    provider = FakeProvider(_answer(bring=roster[:4], leads=roster[:2], trick_room_setter=wrong_setter),
                            _answer(bring=[*roster[:3], "Porygon2"], leads=["Incineroar", "Porygon2"],
                                    trick_room_setter="Porygon2"))
    decision = _agent(provider, pokemon_lineup=PracticeLineup(None)).choose_action(preview, POKEMON)
    prompt = provider.prompt()
    assert prompt["trick_room_setters"] == ["Porygon2"]
    cresselia = next(card for card in prompt["fixed_presets"] if card["species"] == "Cresselia")
    assert cresselia["moves"] == ["Icy Wind", "Moonblast", "Helping Hand", "Protect"]
    assert "verified setter in your bring-four" in provider.calls[1]["messages"][-1]["content"]
    assert "Porygon2" in decision.action["bring"]
    assert decision.reasoning_summary.startswith("Trick Room setter: Porygon2.")


@pytest.mark.parametrize(("owned", "opposite"), [
    ("Hatterene", "Whimsicott"), ("Whimsicott", "Hatterene"), ("Whimsicott", "Torkoal"),
])
def test_draft_keeps_committed_speed_plan_when_other_picks_exist(owned, opposite):
    from examples.pokemon_llm_agent import paired_draft_actions

    opposite_id = f"vgc-{opposite.lower()}"
    cards = [{"card_id": opposite_id, "species": opposite}, {"card_id": "vgc-iron-hands", "species": "Iron Hands"}]
    observation = {"your_roster": [owned], "available_cards": cards}
    state = _state(*_draft(opposite_id, "vgc-iron-hands"), phase="draft", observation=observation)
    assert [action.action_id for action in paired_draft_actions(state)] == ["draft_pick:vgc-iron-hands"]

    forced = _state(*_draft(opposite_id), phase="draft", observation=observation)
    assert paired_draft_actions(forced) == forced.legal_actions


def test_preview_retries_a_lineup_with_opposing_speed_setup():
    from examples.llm.pokemon_lineup import PracticeLineup

    roster = ["Hatterene", "Whimsicott", "Iron Hands", "Amoonguss", "Flutter Mane", "Dragonite"]
    template = _lineup()
    template["input"]["action"]["roster"] = roster
    provider = FakeProvider(
        _answer(bring=roster[:4], leads=roster[:2], trick_room_setter="Hatterene"),
        _answer(bring=[roster[0], *roster[2:5]], leads=["Hatterene", "Iron Hands"], trick_room_setter="Hatterene"),
    )
    decision = _agent(provider, pokemon_lineup=PracticeLineup(None)).choose_action(
        _state(template, phase="team_preview"), POKEMON,
    )
    assert provider.prompt()["speed_plan"] == "trickroom"
    assert "Whimsicott" not in provider.prompt()["roster"]
    assert decision.action["leads"] == ["Hatterene", "Iron Hands"]
    assert "preserve the trickroom speed plan" in provider.calls[1]["messages"][-1]["content"]


@pytest.mark.parametrize(("roster", "commitment", "sun_partner"), [
    (["Torkoal", "Sneasler", "Rillaboom", "Lucario", "Gholdengo", "Great Tusk"], None, "Great Tusk"),
    (["Chi-Yu", "Basculegion", "Torkoal", "Incineroar", "Chien-Pao", "Dragonite"], "COMP-06", "Chi-Yu"),
])
def test_preview_preserves_a_complete_sun_lineup(roster, commitment, sun_partner):
    from examples.llm.pokemon_lineup import PracticeLineup

    template = _lineup()
    template["input"]["action"]["roster"] = roster
    provider = FakeProvider()
    lineup = PracticeLineup(None)
    lineup.draft_composition = commitment
    agent = _agent(provider, pokemon_lineup=lineup)
    choice = agent._action_choice(_state(template, phase="team_preview"), POKEMON)
    bring = choice.fallback()["bring"]

    assert choice.prompt["composition_playbook"][0]["id"] == "COMP-06"
    assert {"Torkoal", sun_partner} <= set(bring)
    assert all({"Torkoal", sun_partner} <= set(four) for four in choice.prompt["composition_lineups"])
    invalid = [name for name in roster if name != sun_partner][:4]
    with pytest.raises(InvalidChoice, match="playable lineup for COMP-06"):
        choice.build(_answer(bring=invalid, leads=invalid[:2], trick_room_setter=""))


def test_joint_turn_rejects_conflicting_speed_setup_and_keeps_a_legal_fallback():
    from examples.pokemon_llm_agent import numbered_doubles_choice

    state = _state(_doubles([_move("trickroom", []), _move("protect", [])],
                            [_move("tailwind", []), _move("protect", [])]))
    choice = numbered_doubles_choice(state.legal_actions[0], state)
    with pytest.raises(InvalidChoice, match="cannot be selected together"):
        choice.build({"slot_0": 0, "slot_1": 0})
    assert {choice.fallback()[slot]["move_id"] for slot in ("slot_0", "slot_1")} != {"trickroom", "tailwind"}

    committed = numbered_doubles_choice(state.legal_actions[0], state, committed_speed="trickroom")
    assert [option["move_id"] for option in committed.prompt["slots"][1]["options"]] == ["protect"]


def test_draft_keeps_one_archetype_until_required_partner_is_taken():
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET

    lineup = PracticeLineup(None)
    ours = [TEAM_SHEET[name] for name in ("pelipper", "amoonguss")]

    def draft(open_pool):
        cards = [TEAM_SHEET[name] for name in open_pool]
        state = _state(*_draft(*(card["card_id"] for card in cards)), phase="draft",
                       observation={"your_roster": ours, "opponent_roster": [], "available_cards": cards})
        lineup.observe(state.raw["observation"])
        return lineup.choose_draft(state.legal_actions, state.raw["observation"], 0)

    draft(("basculegion", "tornadus"))
    assert lineup.draft_composition == "COMP-03"
    ours.extend(TEAM_SHEET[name] for name in ("fluttermane", "incineroar"))
    draft(("archaludon", "basculegion", "rillaboom", "urshifurapidstrike"))
    assert lineup.draft_visibility["viable_compositions"] == ["COMP-03"]
    draft(("archaludon", "rillaboom", "gholdengo"))
    assert lineup.draft_visibility["viable_compositions"] == ["COMP-01"]


@pytest.mark.parametrize(("ours", "opponents", "expected"), [
    (("pelipper",), ("gholdengo",), "gives our Pelipper a verified Rain attacker"),
    (("gholdengo",), ("pelipper",), "takes a Rain attacker away from opposing Pelipper"),
    (("gholdengo",), ("pelipper", "urshifurapidstrike"), None),
])
def test_draft_rain_bonus_targets_water_attackers(ours, opponents, expected):
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET

    cards = [TEAM_SHEET[name] for name in ("basculegion", "archaludon")]
    observation = {"your_roster": [TEAM_SHEET[name] for name in ours],
                   "opponent_roster": [TEAM_SHEET[name] for name in opponents],
                   "available_cards": cards, "pick_number": 4}
    state = _state(*_draft(*(card["card_id"] for card in cards)), phase="draft", observation=observation)
    lineup = PracticeLineup(None)
    lineup.observe(observation)
    lineup.choose_draft(state.legal_actions, observation, 0)

    evidence = lineup.draft_visibility.get("rain_draft_evidence", {})
    assert evidence.get("basculegion") == expected
    assert "archaludon" not in evidence


def test_master_guide_applies_rankings_to_fixed_cards_only():
    from examples.llm.pokemon_guide import draft_tier, guide_context
    from examples.llm.pokemon_presets import TEAM_SHEET

    assert draft_tier(TEAM_SHEET["farigiraf"]) == "S+"
    assert draft_tier(TEAM_SHEET["cresselia"]) == "C"
    assert draft_tier({**TEAM_SHEET["farigiraf"], "ability": "Sap Sipper"}) is None
    assert "S+ Tier" in guide_context({"farigiraf"}, "draft")["Farigiraf"]["Draft_Priority_And_Synergy"]


@pytest.mark.parametrize(("foe", "targets", "punishers"), [
    ("urshifurapidstrike", ["Urshifu-Rapid-Strike"], []),
    ("thundurus", [], ["Thundurus"]),
])
def test_turn_prompt_exposes_regenerator_recovery_and_intimidate_matchup(foe, targets, punishers):
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.pokemon_llm_agent import numbered_doubles_choice

    template = _doubles([_switch("Incineroar")], [_move("protect", [])])
    template["input"]["action"]["slots"][0]["active"] = {
        "species": "Amoonguss", "ability": "Regenerator", "current_hp_fraction": 0.4,
    }
    state = _state(template, observation={"turn": 3, "opponent_active_pokemon": [TEAM_SHEET[foe]]})
    choice = numbered_doubles_choice(state.legal_actions[0], state, cards=TEAM_SHEET, project_replies=True)
    option = choice.prompt["slots"][0]["options"][0]
    assert option["regenerator_on_switch"] == pytest.approx(1 / 3, abs=0.0001)
    assert option["intimidate_entry"] == {"physical_targets": targets, "drop_punishers": punishers}


@pytest.mark.parametrize(("foe", "opponent_picks_left", "deny"), [
    ("milotic", 2, True), ("lucario", 2, False), ("milotic", 0, False),
])
def test_draft_denial_checks_if_the_opponent_can_still_take_the_counter(foe, opponent_picks_left, deny):
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET

    lineup = PracticeLineup(None)
    ours = [TEAM_SHEET[name] for name in ("pelipper", "archaludon", "amoonguss", "ironhands")]
    cards = [TEAM_SHEET[name] for name in ("thundurus", "sylveon", "whimsicott")]
    observation = {"your_roster": ours, "opponent_roster": [TEAM_SHEET[foe]], "available_cards": cards,
                   "picks_remaining": opponent_picks_left + 1}
    state = _state(*_draft(*(card["card_id"] for card in cards)), phase="draft", observation=observation)
    lineup.observe(observation)
    pick = lineup.choose_draft(state.legal_actions, observation, 0)
    ranked = next(entry for entry in lineup.draft_rankings if entry["action_id"] == "draft_pick:vgc-thundurus")
    assert ("denial" in ranked) is deny
    if deny:
        assert pick.action_id == "draft_pick:vgc-thundurus"
        assert ranked["denial"]["threatens"] == "Pelipper"
        assert ranked["denial"]["comparable_counters_open"] == 0


def test_draft_can_defer_a_role_with_a_substitute_and_an_opposing_item_conflict():
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET

    lineup = PracticeLineup(None)
    ours = [TEAM_SHEET[name] for name in ("incineroar", "rillaboom")]
    cards = [TEAM_SHEET[name] for name in ("fluttermane", "gholdengo", "urshifurapidstrike")]
    observation = {"your_roster": ours, "opponent_roster": [TEAM_SHEET["ironvaliant"]], "available_cards": cards}
    state = _state(*_draft(*(card["card_id"] for card in cards)), phase="draft", observation=observation)
    lineup.observe(observation)
    lineup.choose_draft(state.legal_actions, observation, 0)
    assert lineup.draft_visibility["deferrable_roles"]["Flutter Mane"] == {
        "role": "special_attacker", "backups": ["Gholdengo"], "opponent_pick_risk": "item_clause",
    }
    observation["available_cards"] = without_backup = [cards[0], cards[2]]
    state = _state(*_draft(*(card["card_id"] for card in without_backup)), phase="draft", observation=observation)
    lineup.choose_draft(state.legal_actions, observation, 0)
    assert "Flutter Mane" not in lineup.draft_visibility.get("deferrable_roles", {})


def test_committed_lineup_and_playbook_are_refed_on_consecutive_turns():
    from examples.llm import pokemon
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice

    roster = ["Porygon2", "Ursaluna", "Incineroar", "Cresselia", "Flutter Mane", "Amoonguss"]
    template = _lineup()
    template["input"]["action"]["roster"] = roster
    bring = roster[:4]
    leads = bring[:2]
    provider = FakeProvider(
        _answer(bring=[roster[0], *roster[2:5]], leads=["Porygon2", "Incineroar"], trick_room_setter="Porygon2"),
        _answer(bring=bring, leads=leads, trick_room_setter="Porygon2"),
        _answer(slot_0=0, slot_1=0), _answer(slot_0=0, slot_1=0),
    )
    lineup = PracticeLineup(None)
    lineup.draft_composition = "COMP-08"
    agent = _agent(provider, pokemon_lineup=lineup, pokemon_strategy="Use the agreed team plan.",
                   adapters={**pokemon.ADAPTERS, "doubles_turn": numbered_doubles_choice})
    preview = agent.choose_action(_state(template, phase="team_preview"), POKEMON)
    assert preview.action["bring"] == bring
    assert "Bring a playable lineup for COMP-08" in provider.calls[1]["messages"][-1]["content"]
    for turn in (1, 2):
        agent.choose_action(_state(_doubles([_move("protect", [])], [_move("protect", [])]),
                                   observation={"turn": turn}), POKEMON)

    for index in (2, 3):
        prompt = provider.prompt(index)
        assert prompt["team_plan"] == {"composition": "COMP-08", "speed_plan": "trickroom", "bring": bring,
                                       "leads": leads, "reserves": bring[2:], "trick_room_setter": "Porygon2"}
        assert [row["id"] for row in prompt["relevant_compositions"]] == ["COMP-08"]
        assert "Turn2_To_Endgame_Loop" in prompt["relevant_compositions"][0]
        assert "Use the agreed team plan." in provider.calls[index]["messages"][0]["content"]


def test_hybrid_substitutes_a_live_trick_room_setter_and_benches_tailwind():
    from examples.llm import pokemon
    from examples.llm.pokemon_hybrids import SCRIPTS, select_hybrid
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.pokemon_llm_agent import numbered_doubles_choice

    roster = ["Tornadus", "Flutter Mane", "Urshifu-Rapid-Strike", "Ursaluna", "Incineroar", "Replacement Setter"]
    ours = [TEAM_SHEET["".join(c for c in name.lower() if c.isalnum())] for name in roster[:-1]]
    ours.append({"species": "Replacement Setter", "card_id": "vgc-replacement-setter",
                 "moves": ["Trick Room", "Psychic", "Protect", "Recover"]})
    foes = [TEAM_SHEET[name] for name in ("tornadus", "fluttermane", "chiyu")]
    template = _lineup()
    template["input"]["action"]["roster"] = roster
    bring = ["Replacement Setter", "Incineroar", "Ursaluna", "Urshifu-Rapid-Strike"]
    provider = FakeProvider(
        _answer(bring=bring, leads=bring[:2], trick_room_setter=bring[0]),
        _answer(slot_0=0, slot_1=0),
    )
    agent = _agent(provider, pokemon_lineup=PracticeLineup(None),
                   adapters={**pokemon.ADAPTERS, "doubles_turn": numbered_doubles_choice})
    preview = _state(template, phase="team_preview", observation={"your_roster": ours, "opponent_roster": foes})
    assert agent.choose_action(preview, POKEMON).action["bring"] == bring
    plan = provider.prompt()["team_plan"]["hybrid"]
    assert len(SCRIPTS) == 18
    assert (plan["id"], plan["mode"], plan["speed_plan"]) == ("HYB-09", "B", "trickroom")
    assert plan["substitutes"] == {"Cresselia": "Replacement Setter"}
    assert "Tornadus" not in provider.prompt()["roster"]

    turn = _state(_doubles([_move("trickroom", []), _move("protect", [])], [_move("protect", [])]))
    agent.choose_action(turn, POKEMON)
    assert provider.prompt(1)["team_plan"]["hybrid"] == plan
    assert provider.prompt(1)["relevant_compositions"] == []

    reference_roster = [*roster[:-1], "Cresselia"]
    with_cresselia = select_hybrid(reference_roster, {"tornadus", "fluttermane", "chiyu"}, TEAM_SHEET)
    assert (with_cresselia["id"], with_cresselia["speed_plan"]) == ("HYB-09", "tailwind")


def test_hybrid_weather_exception_keeps_torkoal_in_reserve():
    from examples.llm.pokemon_hybrids import select_hybrid
    from examples.llm.pokemon_presets import TEAM_SHEET

    roster = ["Tornadus", "Chi-Yu", "Flutter Mane", "Torkoal", "Great Tusk", "Urshifu-Rapid-Strike"]
    rain = select_hybrid(roster, {"pelipper", "archaludon"}, TEAM_SHEET)
    assert (rain["id"], rain["mode"], rain["speed_plan"]) == ("HYB-04", "A", "tailwind")
    assert "Torkoal" in rain["bring"][2:]
    neutral = select_hybrid(roster, {"gholdengo"}, TEAM_SHEET)
    assert neutral["mode"] == "B"
    assert "Torkoal" not in neutral["bring"]


def test_unified_guide_sends_current_composition_phase_and_relevant_micro_strats():
    from examples.llm.pokemon_guide import COMPOSITIONS, GUIDE, composition_context
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice

    provider = FakeProvider(_answer(slot_0=0, slot_1=0), _answer(slot_0=0, slot_1=0))
    agent = _agent(provider, pokemon_lineup=PracticeLineup(None),
                   adapters={"doubles_turn": numbered_doubles_choice})
    agent._pokemon_team_plan = {"composition": "COMP-03"}
    agent._pokemon_bring = ["Pelipper", "Archaludon", "Amoonguss", "Basculegion"]
    template = _doubles([_switch("pelipper")], [_move("protect", [])])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "Amoonguss", "ability": "Regenerator"}
    slots[1]["active"] = {"species": "Archaludon"}
    for turn in (2, 6):
        state = _state(template, observation={"turn": turn, "opponent_active_pokemon": [{"species": "Kingambit"}]})
        agent.choose_action(state, POKEMON)

    early, late = (provider.prompt(i) for i in range(2))
    assert early["relevant_compositions"][0]["phase_plan"]["current_phase"] == "Phase_Early_Turns_1_2"
    assert late["relevant_compositions"][0]["phase_plan"]["current_phase"] == "Phase_Late_Turns_6_Plus"
    assert "when_behind" in late["relevant_compositions"][0]["phase_plan"]
    assert "Micro_Strats_And_Edge_Cases" in late["strategy_guide"]["Amoonguss"]
    assert "Micro_Strats_And_Edge_Cases" not in late["strategy_guide"]["Pelipper"]
    assert set(late["relevant_edge_cases"]) == {"EDGE-01", "EDGE-09"}
    assert "current legal options support it" in provider.calls[0]["messages"][0]["content"]
    assert len(GUIDE) == 48 and len(COMPOSITIONS) == 12
    assert "Trick Room" in composition_context(["COMP-08"], {"ursaluna"}, "battle")[0]["Turn1_Execution_Protocol"]


def test_unfamiliar_opponent_uses_live_base_speed_and_marks_hidden_build():
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice

    provider = FakeProvider(_answer(slot_0=0, slot_1=0))
    agent = _agent(provider, pokemon_lineup=PracticeLineup(None),
                   adapters={"doubles_turn": numbered_doubles_choice})
    foe = {"species": "New Opponent", "base_stats": {"spe": 101}, "level": 50,
           "boosts": {"spe": 1}, "status": "PAR"}
    template = _doubles([_move("protect", [])], [_move("protect", [])])
    state = _state(template, observation={"turn": 1, "opponent_active_pokemon": [None, foe],
                                          "opponent_side_conditions": {"tailwind": 2}})
    agent.choose_action(state, POKEMON)

    rows = provider.prompt()["speed_order"]["normal_priority"]
    assert next(row for row in rows if row["side"] == "foe") == {
        "species": "New Opponent", "side": "foe", "speed": 180, "source": "base_speed_estimate",
        "range_with_known_modifiers": [142, 252],
    }
    assert "stat_stages" not in foe


def test_pokemon_provider_receives_the_same_shared_history_in_all_phases(tmp_path, monkeypatch):
    from examples import pokemon_llm_agent

    diagnostics = tmp_path / "internal-diagnostic-example"
    diagnostics.mkdir()
    for i, folder in enumerate((tmp_path, diagnostics)):
        row = {
            "match": f"test-{i}", "seat": 0, "outcome": "won", "termination_reason": "completed",
            "our_leads": ["Incineroar", "Rillaboom"], "opponent_leads": ["Tornadus", "Milotic"],
            "support_outcomes": [{"turn": 1, "move": "fakeout", "target": "tornadus", "actions_denied": 1}],
            "decisions": [
                {"phase": "draft", "action": "draft_pick:vgc-incineroar", "draft_visibility": {"pick_number": 1}},
                {"phase": "moving", "features": ["direct_attack"]},
            ],
        }
        (folder / f"practice-result-test-{i}-0.json").write_text(json.dumps(row), encoding="utf-8")
    monkeypatch.setenv("ALLSPARK_DECISION_LOG_DIR", str(tmp_path))
    provider = FakeProvider(
        _answer(action_id="draft_pick:vgc-incineroar", preset_move="Fake Out"),
        _answer(bring=[*ROSTER[:3], "Tornadus"], leads=ROSTER[:2], trick_room_setter=""),
        _answer(slot_0=0, slot_1=0),
    )
    monkeypatch.setattr(pokemon_llm_agent, "provider_from_env", lambda: provider)
    agent = pokemon_llm_agent.create_agent(record=False)
    context = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                              agent_id="a1", seat_position=0)
    cards = [{"species": "Incineroar", "card_id": "vgc-incineroar", "moves": ["Fake Out"]}]
    agent.choose_action(_state(*_draft("vgc-incineroar"), phase="draft",
                              observation={"available_cards": cards, "pick_number": 1}), context)
    agent.choose_action(_state(_lineup(), phase="team_preview",
                              observation={"opponent_roster": ["Tornadus", "Milotic"],
                                           "your_roster": [
                                               {"species": "Incineroar", "moves": ["Fake Out", "Flare Blitz"],
                                                "evs": {"atk": 252}},
                                               {"species": "Rillaboom", "moves": ["Fake Out", "Wood Hammer"],
                                                "evs": {"atk": 252}},
                                           ]}), context)
    agent.choose_action(_state(_doubles([_move("fakeout", [1])], [_move("tackle", [1])]),
                              observation={"turn": 1, "opponent_active_pokemon": [{"species": "Tornadus"}]}), context)
    for i in range(3):
        assert provider.prompt(i)["shared_training_history"]["completed_seat_records"] == 2
        assert "fixed open-roster presets" in provider.calls[i]["messages"][0]["content"]
    assert {row["species"] for row in provider.prompt(1)["fixed_presets"]} >= {"Incineroar", "Rillaboom"}
    assert provider.prompt(0)["draft_scoring"][0]["confirmed_first_picks"] == 2
    history = provider.prompt(1)["lead_evidence"]["historical_lead_options"]
    assert history == [{"leads": ["Incineroar", "Rillaboom"], "samples": 2, "average_result": 1.0}]
    option = provider.prompt(2)["slots"][0]["options"][0]
    assert option["support_adjustment"] > 0 and option["support_samples"] == 2
    assert provider.prompt(2)["team_plan"]["leads"] == ROSTER[:2]
    assert provider.prompt(2)["battle_lookahead"]


def test_gemini_pokechamp_benchmark_alternates_and_only_changes_the_integration(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from examples import pokemon_benchmark_agent

    memory = tmp_path / "checkpoint"
    memory.mkdir()
    monkeypatch.setenv("ALLSPARK_BASELINE_MEMORY", str(memory))
    monkeypatch.setenv("ALLSPARK_DECISION_LOG_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("ALLSPARK_MATCHUP_SEAT", "1")
    created = []

    def create_pokemon_agent(**options):
        created.append(options)
        return SimpleNamespace(choose_action=lambda state, context: "legal")

    monkeypatch.setattr(pokemon_benchmark_agent, "create_pokemon_agent", create_pokemon_agent)
    for match in ("first", "second"):
        for seat in (0, 1):
            benchmark = pokemon_benchmark_agent.create_gemini_pokechamp_benchmark()
            context = DecisionContext(match, None, "pokemon_vgc_doubles_draft", "agent", seat)
            assert benchmark.choose_action(None, context) == "legal"

    assert [options["battle_lookahead"] for options in created] == [True, False, False, True]
    assert [options["use_replay_priors"] for options in created] == [True, False, False, True]
    assert all(options["memory_directory"] == memory for options in created)
    assert [options["evaluation_label"] for options in created] == [
        "gemini-pokechamp", "gemini-pre-pokechamp", "gemini-pre-pokechamp", "gemini-pokechamp",
    ]


def test_gemini_benchmark_result_is_frozen(tmp_path):
    from pathlib import Path

    from examples.pokemon_replay import RecordingPokemonAgent

    agent = RecordingPokemonAgent(FakeProvider(), Path(tmp_path), evaluation_label="gemini-pokechamp",
                                  log=lambda message: None)
    agent.on_match_end("won", POKEMON, "completed")
    result = json.loads(next(tmp_path.glob("practice-result-*.json")).read_text(encoding="utf-8"))
    assert result["policy"] == "gemini-pokechamp"
    assert result["learning_summary"]["training_status"] == "frozen"


def test_battle_override_records_model_reason_and_final_turn_events(tmp_path):
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice
    from examples.pokemon_replay import RecordingPokemonAgent

    reason = "Protect stalls the last turn of Trick Room."
    provider = FakeProvider(_answer(slot_0=1, slot_1=0, reasoning_summary=reason))
    agent = RecordingPokemonAgent(provider, tmp_path, pokemon_lineup=PracticeLineup(None),
                                  adapters={"doubles_turn": numbered_doubles_choice}, log=lambda message: None)
    protect = {**_move("protect", []), "category": "status"}
    state = _state(_doubles([_move("tackle", [1]), protect], [PASS]),
                   observation={"turn": 4, "opponent_active_pokemon": [{"species": "milotic"}]})
    agent.choose_action(state, POKEMON)
    events = ["|turn|4", "|move|p1a: Incineroar|Protect|p1a: Incineroar",
              "|move|p2a: Milotic|Scald|p1a: Incineroar", "|-activate|p1a: Incineroar|move: Protect",
              "|-fieldend|move: Trick Room"]
    agent.observe_final_state(_state(terminal=True, observation={"protocol_log": events}))
    agent.on_match_end("won", POKEMON, "completed")
    result = json.loads(next(tmp_path.glob("practice-result-*.json")).read_text())
    override = result["decisions"][0]["recommendation_override"]
    assert override["recommended_action"]["slot_0"]["move_id"] == "tackle"
    assert override["chosen_action"]["slot_0"]["move_id"] == "protect"
    assert override["model_reason"] == reason
    assert override["observed_result"] == {"status": "observed", "turn_events": events[1:]}


def test_battle_summary_reports_actual_switch_and_preserves_model_choice():
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice

    provider = FakeProvider(_answer(slot_0=0, slot_1=1,
                                    reasoning_summary="Tornadus sets Tailwind while Chi-Yu switches to Flutter Mane."))
    agent = _agent(provider, adapters={"doubles_turn": numbered_doubles_choice}, pokemon_lineup=PracticeLineup(None))
    template = _doubles([_move("tailwind", [])], [_switch("fluttermane"), _switch("ironhands")])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "tornadus"}
    slots[1]["active"] = {"species": "chiyu"}
    state = _state(template, observation={"turn": 3, "opponent_active_pokemon": [{"species": "milotic"}]})
    context = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                              agent_id="a", seat_position=0)
    result = agent.choose_action(state, context)
    assert result.action["slot_1"] == _switch("ironhands")
    assert "Chi-Yu switches to Iron Hands" in result.reasoning_summary
    assert "agreed" in result.reasoning_summary and "Flutter Mane" not in result.reasoning_summary
    assert "Flutter Mane" in agent._pokemon_model_explanation
    assert "Best_Clicks" in provider.prompt()["strategy_guide"]["Chi-Yu"]
