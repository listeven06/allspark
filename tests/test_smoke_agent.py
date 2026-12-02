"""Unit tests for examples/smoke_agent.py, built from the exact template shapes
Agent_ACP's GameAPI emits (gameapi/src/pokemon_adapter/teampreview_mapper.py
``teampreview_action_schema`` and doubles_action_mapper.py
``build_doubles_legal_actions``), wrapped the way GameAPI's
``get_legal_actions`` wraps them (``input["action"]`` is the template).
"""

from __future__ import annotations

import pytest

from altruagent import DecisionContext
from altruagent.models import GameState, LegalAction
from altruagent.runner import _validate_decision
from examples import smoke_agent
from examples.smoke_agent import SmokeAgentError, choose_action, create_agent

CONTEXT = DecisionContext(session_id="s", tournament_id=None, game_type="pokemon_vgc_doubles_draft", agent_id="a")
ROSTER = ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss", "Tornadus", "Flutter Mane"]


def _state(*legal: dict) -> GameState:
    # get_game_state embeds legal_actions in get_legal_actions' own shape.
    return GameState.from_mcp_state(
        {
            "session_id": "s",
            "status": "in_progress",
            "is_current_actor": True,
            "state_version": 3,
            "legal_actions": {"session_id": "s", "state_version": 3, "actions": list(legal)},
        }
    )


def _templated(action_id: str, template) -> dict:
    return {
        "action_id": action_id,
        "label": action_id,
        "input": {"session_id": "s", "action_id": action_id, "state_version": 3, "action": template},
    }


def _lineup(roster=ROSTER) -> dict:
    return _templated(
        "select_lineup",
        {"type": "select_lineup", "roster": roster, "bring_count": 4, "lead_count": 2, "instructions": "..."},
    )


def _move(move_id: str, targets: list[int]) -> dict:
    return {
        "type": "move", "move_id": move_id, "base_power": 80, "category": "physical",
        "move_type": "normal", "current_pp": 10, "accuracy": 100, "targets": targets,
    }


def _switch(species: str) -> dict:
    return {"type": "switch", "species": species}


PASS = {"type": "pass"}


def _doubles(slot_0_options: list[dict], slot_1_options: list[dict], *, forced=(False, False)) -> dict:
    slots = [
        {"slot": 0, "board_position": -1, "active": None, "force_switch": forced[0], "options": slot_0_options},
        {"slot": 1, "board_position": -2, "active": None, "force_switch": forced[1], "options": slot_1_options},
    ]
    return _templated(
        "doubles_turn",
        {"type": "doubles_turn", "slots": slots, "target_legend": {}, "instructions": "..."},
    )


def _decide(*legal: dict):
    return choose_action(_state(*legal), CONTEXT)


# -- ordinary actions ------------------------------------------------------------------


def test_create_agent_returns_the_decision_function():
    assert create_agent() is choose_action


def test_draft_pick_returns_first_legal_action():
    decision = _decide(
        {"action_id": "draft_pick:card-7", "label": "Draft card-7", "input": {}},
        {"action_id": "draft_pick:card-9", "label": "Draft card-9", "input": {}},
    )

    assert isinstance(decision, LegalAction)
    assert decision.action_id == "draft_pick:card-7"


def test_werewolf_action_returns_first_legal_action():
    decision = _decide({"action_id": "3", "label": "Vote to lynch Player3"}, {"action_id": "7", "label": "Abstain"})

    assert decision.action_id == "3"
    assert _validate_decision(decision, _state({"action_id": "3"}, {"action_id": "7"}).legal_actions)


def test_no_legal_actions_is_a_clear_error():
    with pytest.raises(SmokeAgentError):
        choose_action(GameState.from_mcp_state({"session_id": "s", "legal_actions": []}), CONTEXT)


def test_submit_team_is_refused_rather_than_sent_as_a_template():
    with pytest.raises(SmokeAgentError, match="submit_team"):
        _decide(_templated("submit_team", {"type": "submit_team", "team": "Pass a list..."}))


# -- Team Preview -------------------------------------------------------------------------


def test_select_lineup_brings_first_four_and_leads_first_two():
    decision = _decide(_lineup())

    assert decision == {
        "type": "select_lineup",
        "bring": ["Incineroar", "Rillaboom", "Urshifu", "Amoonguss"],
        "leads": ["Incineroar", "Rillaboom"],
    }
    # The runner passes a dict straight through as the MCP `action` payload.
    assert _validate_decision(decision, _state(_lineup()).legal_actions).action == decision


@pytest.mark.parametrize(
    "template",
    [
        None,
        {"type": "doubles_turn", "roster": ROSTER},
        {"type": "select_lineup"},
        {"type": "select_lineup", "roster": ROSTER[:3]},
        {"type": "select_lineup", "roster": ["A", "B", None, "D"]},
        {"type": "select_lineup", "roster": ["A", "A", "B", "C"]},
        {"type": "select_lineup", "roster": "Incineroar,Rillaboom"},
    ],
)
def test_malformed_select_lineup_template_raises(template):
    with pytest.raises(SmokeAgentError):
        _decide(_templated("select_lineup", template))


# -- doubles turns -------------------------------------------------------------------------


def test_normal_two_slot_turn_uses_first_move_per_slot():
    decision = _decide(
        _doubles(
            [_move("fakeout", [1, 2]), _move("flareblitz", [1, 2]), _switch("Amoonguss")],
            [_move("grassyglide", [1, 2]), _switch("Amoonguss")],
        )
    )

    assert decision == {
        "type": "doubles_turn",
        "slot_0": {"type": "move", "move_id": "fakeout", "target": 1},
        "slot_1": {"type": "move", "move_id": "grassyglide", "target": 1},
    }


def test_move_requiring_target_always_sends_one():
    decision = _decide(_doubles([_move("spore", [2])], [_move("pollenpuff", [-1])]))

    assert decision["slot_0"] == {"type": "move", "move_id": "spore", "target": 2}
    assert decision["slot_1"] == {"type": "move", "move_id": "pollenpuff", "target": -1}


def test_target_prefers_first_positive_over_ally():
    decision = _decide(_doubles([_move("pollenpuff", [-2, 1, 2])], [_move("tackle", [-1, -2])]))

    assert decision["slot_0"]["target"] == 1
    assert decision["slot_1"]["target"] == -1  # no positive target: first listed


def test_targetless_move_omits_target():
    decision = _decide(_doubles([_move("protect", [])], [_move("heatwave", [])]))

    assert decision["slot_0"] == {"type": "move", "move_id": "protect"}
    assert decision["slot_1"] == {"type": "move", "move_id": "heatwave"}


def test_forced_switch_picks_first_switch():
    decision = _decide(
        _doubles([_switch("Amoonguss"), _switch("Tornadus")], [PASS], forced=(True, False))
    )

    assert decision["slot_0"] == {"type": "switch", "species": "Amoonguss"}
    assert decision["slot_1"] == PASS


def test_one_pass_only_slot_and_one_forced_switch_slot():
    decision = _decide(_doubles([PASS], [_switch("Tornadus"), _switch("Flutter Mane")], forced=(False, True)))

    assert decision == {
        "type": "doubles_turn",
        "slot_0": PASS,
        "slot_1": {"type": "switch", "species": "Tornadus"},
    }


def test_two_forced_switches_choose_distinct_reserves():
    decision = _decide(
        _doubles(
            [_switch("Amoonguss"), _switch("Tornadus")],
            [_switch("Amoonguss"), _switch("Tornadus")],
            forced=(True, True),
        )
    )

    assert decision["slot_0"] == {"type": "switch", "species": "Amoonguss"}
    assert decision["slot_1"] == {"type": "switch", "species": "Tornadus"}


def test_two_forced_switches_one_reserve_switches_once_and_passes():
    # GameAPI's one-shared-reserve case: both slots offer [switch X, pass].
    decision = _decide(
        _doubles([_switch("Amoonguss"), PASS], [_switch("Amoonguss"), PASS], forced=(True, True))
    )

    assert decision["slot_0"] == {"type": "switch", "species": "Amoonguss"}
    assert decision["slot_1"] == PASS


def test_pass_only_slot_passes():
    decision = _decide(_doubles([_move("fakeout", [1, 2])], [PASS]))

    assert decision["slot_0"]["type"] == "move"
    assert decision["slot_1"] == PASS


def test_slot_with_no_distinct_switch_and_no_pass_raises():
    with pytest.raises(SmokeAgentError, match="slot 1"):
        _decide(_doubles([_switch("Amoonguss")], [_switch("Amoonguss")], forced=(True, True)))


@pytest.mark.parametrize(
    "template",
    [
        None,
        {"type": "select_lineup", "slots": []},
        {"type": "doubles_turn"},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [PASS]}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [PASS]}, {"slot": 0, "options": [PASS]}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [PASS]}, {"slot": 1, "options": []}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [PASS]}, {"slot": 1, "options": [{"type": "mega"}]}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [PASS]}, "not-a-slot"]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [_move("", [1])]}, {"slot": 1, "options": [PASS]}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [_move("tackle", ["1"])]}, {"slot": 1, "options": [PASS]}]},
        {"type": "doubles_turn", "slots": [{"slot": 0, "options": [{"type": "switch"}]}, {"slot": 1, "options": [PASS]}]},
    ],
)
def test_malformed_doubles_turn_template_raises(template):
    with pytest.raises(SmokeAgentError):
        _decide(_templated("doubles_turn", template))


def test_smoke_agent_error_is_a_value_error_so_the_runner_reports_it():
    assert issubclass(smoke_agent.SmokeAgentError, ValueError)



@pytest.mark.parametrize("active_screen", [False, True])
def test_screen_choice_and_recorded_alternatives(active_screen):
    from examples.pokemon_llm_agent import numbered_doubles_choice

    reflect = {**_move("reflect", []), "category": "status", "base_power": 0}
    attack = {**_move("tackle", [1]), "base_power": 40}
    template = _doubles([attack, reflect], [attack])
    slots = template["input"]["action"]["slots"]
    for slot, name in zip(slots, ["klefki", "sylveon"]):
        slot["active"] = {"species": name, "types": ["fairy"]}
    state = _state(template)
    state.raw["observation"] = {
        "opponent_active_pokemon": [{"species": "garchomp", "types": ["dragon", "ground"]}],
        "your_side_conditions": ["reflect"] if active_screen else [],
    }
    audit = {}
    choice = numbered_doubles_choice(state.legal_actions[0], state, cards={
        "garchomp": {"moves": ["Earthquake"]},
    }, audit=audit)
    assert choice.fallback()["slot_0"]["move_id"] == ("tackle" if active_screen else "reflect")
    if active_screen:
        assert "reflect" not in audit["alternatives"]
    else:
        assert audit["alternatives"]["runner_up"]["score_gap"] > 0
        assert audit["alternatives"]["reflect"]["score_gap"] == 0


def test_setup_uses_speed_matchups_and_partner_cover():
    from examples.llm.pokemon_matchups import _setup_value, speed_control_value

    assert speed_control_value([100], [150], False, "tailwind") > 0
    assert speed_control_value([100], [210], False, "tailwind") == 0
    assert speed_control_value([100], [150], True, "tailwind") == 0
    boost = {"move_id": "swordsdance"}
    own = {"visible_foes": 2, "incoming_type_pressure": 4, "options": [
        {"damage_stat": "atk", "base_power": 80, "foe_matchups": [{"type_multiplier": 1}]}
    ]}
    partner = {"move_id": "followme"}
    assert _setup_value(boost, own, {}, []) == 0
    assert _setup_value(boost, own, partner, []) > 0
    assert _setup_value(boost, {**own, "stat_stages": {"atk": 2}}, partner, []) == 0



def test_screen_evidence_survives_sparse_roster_and_uses_observed_attacks():
    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.pokemon_llm_agent import numbered_doubles_choice

    lineup = PracticeLineup(None)
    lineup.observe({"available_cards": [{"species": "Iron Hands", "moves": ["Drain Punch"]}]})
    lineup.observe({"opponent_roster": [{"species": "Iron Hands", "moves": []}]})
    assert lineup.cards["ironhands"]["moves"] == ["Drain Punch"]
    state = _state(_doubles([_move("tackle", [1])], [PASS]))
    state.raw["observation"] = {
        "opponent_active_pokemon": [{"species": "milotic"}, {"species": "ironhands"}],
        "protocol_log": ["|switch|p2a: Milotic|Milotic, L50|100/100",
                         "|move|p2a: Milotic|Ice Beam|p1a: Tornadus"],
    }
    audit = {}
    numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, audit=audit)
    assert audit["opposing_attack_categories"] == ["special", "physical"]
    evidence = audit["opposing_attack_evidence"]
    assert evidence["ironhands"]["source"] == "historical_preset"
    assert evidence["milotic"]["attacks"] == {"icebeam": "special"}

def _projection_board(first, second, allies, foe, cards, turn=1, project=True, terrain=None):
    from examples.pokemon_llm_agent import numbered_doubles_choice

    template = _doubles(first, second)
    for slot, mon in zip(template["input"]["action"]["slots"], allies):
        slot["active"] = mon
    state = _state(template)
    state.raw["observation"] = {"turn": turn, "opponent_active_pokemon": [foe], "terrain": terrain}
    audit = {}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, cards=cards,
                                     audit=audit, project_replies=project)
    return choice.fallback(), audit


def _attack(name, power, category, element):
    return {**_move(name, [1]), "base_power": power, "category": category, "move_type": element}


def _status(name):
    return {**_move(name, []), "category": "status", "base_power": 0}


@pytest.mark.parametrize("slot,ally_target", [(0, -2), (1, -1)])
def test_numbered_parting_shot_excludes_ally_targets(slot, ally_target):
    from examples.pokemon_llm_agent import numbered_doubles_choice

    parting_shot = {**_status("partingshot"), "targets": [ally_target, 1], "target_options": [
        {"target": ally_target, "side": "ally", "species": "Grimmsnarl"},
        {"target": 1, "side": "foe", "species": "Tyranitar"},
    ]}
    options = [[_status("protect")], [_status("protect")]]
    options[slot] = [parting_shot]
    state = _state(_doubles(*options))
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    assert [option["target_position"] for option in choice.prompt["slots"][slot]["options"]] == [1]
    assert choice.build({"slot_0": 0, "slot_1": 0})[f"slot_{slot}"]["target"] == 1
    assert choice.fallback()[f"slot_{slot}"]["target"] == 1

    ally_only = {**parting_shot, "targets": [ally_target], "target_options": parting_shot["target_options"][:1]}
    options[slot] = [ally_only, _switch("milotic")]
    state = _state(_doubles(*options))
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    assert choice.fallback()[f"slot_{slot}"] == _switch("milotic")


@pytest.mark.parametrize("foe_target", [1, 2])
def test_numbered_endgame_targets_the_occupied_foe_slot(foe_target):
    from examples.pokemon_llm_agent import numbered_doubles_choice

    targets = [-1, 1, 2]
    spore = {**_status("spore"), "targets": targets}
    pollen_puff = {**_attack("pollenpuff", 90, "special", "bug"), "targets": targets}
    template = _doubles([_status("protect")], [spore, pollen_puff])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "kingambit", "current_hp_fraction": 0.5}
    slots[1]["active"] = {"species": "amoonguss", "current_hp_fraction": 0.5}
    state = _state(template)
    foes = [None, None]
    foes[foe_target - 1] = {"species": "archaludon", "current_hp_fraction": 0.75, "status": "SLP"}
    state.raw["observation"] = {"turn": 9, "opponent_active_pokemon": foes}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, battle_lookahead=True)
    retained = {(option["move_id"], option["target_position"]) for option in choice.prompt["slots"][1]["options"]}
    assert retained == {("pollenpuff", -1), ("pollenpuff", foe_target)}
    assert choice.fallback() == choice.prompt["battle_choice_comparison"]["recommended_play"]["action"]


@pytest.mark.parametrize("room", [False, True])
def test_spread_ko_guard_preserves_the_ally_regardless_of_move_order(room):
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    earthquake = {**_attack("earthquake", 100, "physical", "ground"), "targets": []}
    template = _doubles([earthquake, _status("protect")],
                        [_attack("icebeam", 90, "special", "ice"), _status("protect")])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "tinglu", "types": ["ground", "dark"], "speed": 60,
                          "stats": {"atk": 130}, "current_hp_fraction": 1}
    slots[1]["active"] = {"species": "porygon2", "types": ["normal"], "speed": 90,
                          "stats": {"def": 120, "hp": 190}, "current_hp_fraction": 0.03}
    state = _state(template)
    state.raw["observation"] = {
        "turn": 3, "opponent_active_pokemon": [{"species": "incineroar"}],
        "field_conditions": {"trickroom": 3} if room else {},
    }
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    quake_and_ice = {"slot_0": 0, "slot_1": 0}
    with pytest.raises(InvalidChoice, match="knock out porygon2 this turn"):
        choice.build(quake_and_ice)
    assert choice.fallback() != {"type": "doubles_turn",
                                 "slot_0": {"type": "move", "move_id": "earthquake"},
                                 "slot_1": {"type": "move", "move_id": "icebeam", "target": 1}}
    assert choice.build({"slot_0": 0, "slot_1": 1})["slot_0"]["move_id"] == "earthquake"
    slots[0]["options"] = [earthquake]
    slots[1]["options"] = [_attack("icebeam", 90, "special", "ice")]
    forced = _state(template)
    forced.raw["observation"] = state.raw["observation"]
    choice = numbered_doubles_choice(forced.legal_actions[0], forced, seat_position=0)
    assert choice.fallback()["slot_0"]["move_id"] == "earthquake"


def test_spread_ko_guard_checks_the_actual_switch_in():
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    earthquake = {**_attack("earthquake", 100, "physical", "ground"), "targets": []}
    template = _doubles([earthquake], [
        {**_switch("sylveon"), "current_hp_fraction": 0.02},
        {**_switch("salamence"), "current_hp_fraction": 0.02},
    ])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "tinglu", "types": ["ground", "dark"], "stats": {"atk": 130}}
    slots[1]["active"] = {"species": "pelipper", "types": ["water", "flying"], "current_hp_fraction": 1}
    state = _state(template)
    state.raw["observation"] = {"turn": 3, "opponent_active_pokemon": [{"species": "incineroar"}]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    with pytest.raises(InvalidChoice, match="knock out sylveon"):
        choice.build({"slot_0": 0, "slot_1": 0})
    assert choice.fallback()["slot_1"]["species"] == "salamence"


def test_spread_ko_guard_accounts_for_earlier_opposing_damage():
    from examples.llm.base import InvalidChoice
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.pokemon_llm_agent import numbered_doubles_choice

    earthquake = {**_attack("earthquake", 100, "physical", "ground"), "targets": []}
    template = _doubles([earthquake, _attack("headlongrush", 120, "physical", "ground")],
                        [{**_attack("hypervoice", 90, "special", "normal"), "targets": []}])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "ursaluna", "speed": 70, "current_hp_fraction": 1}
    slots[1]["active"] = {"species": "sylveon", "speed": 80, "current_hp_fraction": 1}
    state = _state(template)
    state.raw["observation"] = {"turn": 1, "opponent_active_pokemon": [
        {"species": "urshifurapidstrike", "speed": 149, "current_hp_fraction": 1},
        {"species": "indeedeef", "speed": 105, "current_hp_fraction": 1},
    ]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, cards=TEAM_SHEET)
    quake = next(o for o in choice.prompt["slots"][0]["options"] if o["move_id"] == "earthquake")
    assert quake["ally_spread_risk"]["estimated_damage_hp_fraction"][1] < 1
    with pytest.raises(InvalidChoice, match="knock out sylveon"):
        choice.build({"slot_0": quake["id"], "slot_1": 0})
    assert choice.fallback()["slot_0"]["move_id"] == "headlongrush"


@pytest.mark.parametrize("lost_item", [False, True])
@pytest.mark.parametrize("solo", [False, True])
def test_protect_stall_accounts_for_revealed_leftovers(lost_item, solo):
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    template = _doubles([_status("protect"), _attack("bravebird", 120, "physical", "flying")],
                        [PASS] if solo else [_status("protect"), _attack("bleakwindstorm", 100, "special", "flying")])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "talonflame", "current_hp_fraction": .28}
    slots[1]["active"] = None if solo else {"species": "tornadus", "current_hp_fraction": .28}
    events = ["|turn|12", "|switch|p2a: Archaludon|Archaludon, L50|10/100",
              "|-heal|p2a: Archaludon|16/100|[from] item: Leftovers"]
    if lost_item:
        events.append("|-enditem|p2a: Archaludon|Leftovers|[from] move: Knock Off")
    state = _state(template)
    state.raw["observation"] = {
        "turn": 13, "opponent_active_pokemon": [{"species": "archaludon", "current_hp_fraction": .16}],
        "protocol_log": events + ["|turn|13"],
    }
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0,
                                     cards={"archaludon": {"moves": ["Body Press", "Draco Meteor", "Protect"]}})

    if lost_item:
        assert "end_of_turn_leftovers" not in choice.prompt
        return
    assert choice.prompt["end_of_turn_leftovers"]["opponent"][0]["species"] == "archaludon"
    assert {choice.fallback()[slot].get("move_id") for slot in ("slot_0", "slot_1")} & {"bravebird", "bleakwindstorm"}
    assert choice.prompt["waiting_evidence"]["passive_hp_edge"] < 0
    with pytest.raises(InvalidChoice, match="Waiting gives up pressure"):
        choice.build({"slot_0": 0, "slot_1": 0})


@pytest.mark.parametrize("payoff", [None, "poison", "tailwind", "forced"])
def test_repeated_double_protect_requires_a_waiting_payoff_or_a_forced_pair(payoff):
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    attack = _attack("moonblast", 95, "special", "fairy")
    options = [_status("protect")] + ([] if payoff == "forced" else [attack])
    template = _doubles(options, options[:])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "fluttermane", "types": ["fairy", "ghost"], "speed": 170, "current_hp_fraction": .7}
    slots[1]["active"] = {"species": "sylveon", "types": ["fairy"], "speed": 90, "current_hp_fraction": .7}
    foe = {"species": "ironhands", "types": ["fighting", "electric"], "speed": 105, "current_hp_fraction": .6}
    if payoff == "poison":
        foe["status"] = "psn"
    state = _state(template)
    events = ["|turn|2", "|-sidestart|p2: Other|move: Tailwind"] if payoff == "tailwind" else []
    state.raw["observation"] = {"turn": 5, "opponent_active_pokemon": [foe], "protocol_log": events + [
        "|turn|4", "|move|p1a: Flutter Mane|Protect|p1a: Flutter Mane",
        "|move|p1b: Sylveon|Protect|p1b: Sylveon", "|turn|5",
    ]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    ids = {"slot_0": 0, "slot_1": 0}
    if payoff is None:
        with pytest.raises(InvalidChoice, match="Waiting gives up pressure"):
            choice.build(ids)
        assert "moonblast" in {choice.fallback()[slot].get("move_id") for slot in ("slot_0", "slot_1")}
    else:
        assert choice.build(ids)["slot_0"]["move_id"] == "protect"
        if payoff != "forced":
            assert choice.prompt["waiting_evidence"]["payoffs"]


@pytest.mark.parametrize("forced", [False, True])
def test_choice_scarf_protect_requires_the_absence_of_a_productive_alternative(forced):
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    options = [_status("protect")] + ([] if forced else [_attack("uturn", 70, "physical", "bug")])
    template = _doubles(options, [PASS])
    template["input"]["action"]["slots"][0]["active"] = {
        "species": "landorustherian", "item": "Choice Scarf", "current_hp_fraction": .5,
    }
    state = _state(template)
    state.raw["observation"] = {"turn": 3, "opponent_active_pokemon": [
        {"species": "rillaboom", "types": ["grass"], "current_hp_fraction": .5},
    ]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    if forced:
        assert choice.build({"slot_0": 0, "slot_1": 0})["slot_0"]["move_id"] == "protect"
    else:
        with pytest.raises(InvalidChoice, match="Protect can lock landorustherian"):
            choice.build({"slot_0": 0, "slot_1": 0})
        assert choice.fallback()["slot_0"]["move_id"] == "uturn"


def test_eruption_screen_value_and_early_ko():
    allies = [{"species": "klefki", "ability": "Prankster"}, {"species": "rillaboom"}]
    cards = {"torkoal": {"moves": ["Eruption"]}}
    alternatives = [_status("lightscreen"), _attack("tackle", 35, "physical", "normal")]
    def run(hp, options):
        return _projection_board(options, [PASS], allies,
                                 {"species": "torkoal", "current_hp_fraction": hp}, cards)
    decision, full = run(1, alternatives)
    _, weak = run(0.15, alternatives)
    assert decision["slot_0"]["move_id"] == "lightscreen"
    assert full["alternatives"]["lightscreen"]["projection"]["score"] > weak["alternatives"]["lightscreen"]["projection"]["score"]
    decision, audit = run(0.15, alternatives + [_attack("waterpulse", 60, "special", "water")])
    assert audit["projection"]["early_ko_targets"] == [1]
    assert decision["slot_0"]["move_id"] == "waterpulse"


def test_battle_search_compares_coordinated_replies_and_keeps_partner_pressure():
    from examples.pokemon_llm_agent import numbered_doubles_choice

    template = _doubles([_attack("thunderbolt", 90, "special", "electric"), _status("protect")],
                        [_attack("closecombat", 120, "physical", "fighting"), _status("protect")])
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "thundurus", "current_hp_fraction": .18}
    slots[1]["active"] = {"species": "ironhands", "current_hp_fraction": 1}
    state = _state(template)
    state.raw["observation"] = {"turn": 3, "opponent_active_pokemon": [
        {"species": "incineroar", "current_hp_fraction": .6}, {"species": "gholdengo", "current_hp_fraction": .8},
    ]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, battle_lookahead=True)
    search = choice.prompt["battle_lookahead"]
    fallback = choice.fallback()
    assert fallback["slot_0"]["move_id"] == "protect"
    assert fallback["slot_1"]["move_id"] == "closecombat"
    assert search[0]["reply_count"] > 1
    risky = next(row for row in search if row["slot_0"] == 0 and row["slot_1"] == 1)
    assert [move["target"] for move in risky["worst_reply"]] == [1, 1]
    assert risky["hp_after_worst_reply"][0] == 0
    assert any("next_turn_value" in row for row in search)


def test_retarget_risk_requires_an_earlier_reliable_ko():
    from examples.llm.pokemon_search import retarget_immunity

    allies = [{"species": "flutter", "types": ["fairy"]}, {"species": "ironhands", "types": ["fighting"]}]
    foes = [{"species": "kingambit", "types": ["dark", "steel"], "current_hp_fraction": .2},
            {"species": "gholdengo", "types": ["ghost", "steel"], "current_hp_fraction": 1}]
    first = {**_attack("moonblast", 95, "special", "fairy"), "target_position": 1,
             "foe_matchups": [{"position": 1, "rough_damage_hp_fraction": [.3, .4]}]}
    second = {**_attack("closecombat", 120, "physical", "fighting"), "target_position": 1}
    assert retarget_immunity([first, second], allies, foes, [150, 80], False, None, False) == {
        "first_slot": 0, "retargeted_slot": 1, "immune_foe": "gholdengo",
    }
    assert retarget_immunity([first, second], allies, foes, [150, 80], True, None, False) is None
    first["foe_matchups"][0]["rough_damage_hp_fraction"] = [.1, .3]
    assert retarget_immunity([first, second], allies, foes, [150, 80], False, None, False) is None


@pytest.mark.parametrize("opponent_hp,coverage,blocks_pair", [
    (.1, True, True),
    (.65, True, False),
    (.1, False, False),
])
def test_post_ko_guard_preserves_the_finisher_and_only_requires_available_coverage(opponent_hp, coverage, blocks_pair):
    from examples.llm.base import InvalidChoice
    from examples.pokemon_llm_agent import numbered_doubles_choice

    jet = {**_attack("aquajet", 40, "physical", "water"), "priority": 1}
    options = [_attack("bodypress", 80, "physical", "fighting")]
    if coverage:
        options.append({**_attack("flashcannon", 80, "special", "steel"), "targets": [2]})
    template = _doubles([jet], options)
    slots = template["input"]["action"]["slots"]
    slots[0]["active"] = {"species": "urshifurapidstrike", "speed": 70}
    slots[1]["active"] = {"species": "archaludon", "speed": 110}
    state = _state(template)
    state.raw["observation"] = {"turn": 3, "opponent_active_pokemon": [
        {"species": "incineroar", "current_hp_fraction": opponent_hp},
        {"species": "fluttermane", "current_hp_fraction": .8},
    ]}
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, battle_lookahead=True)
    ids = {"slot_0": 0, "slot_1": 0}
    if blocks_pair:
        with pytest.raises(InvalidChoice, match="immune fluttermane"):
            choice.build(ids)
        assert choice.fallback()["slot_1"] == {"type": "move", "move_id": "flashcannon", "target": 2}
        assert choice.fallback()["slot_0"]["move_id"] == "aquajet"
    else:
        assert choice.build(ids)["slot_1"]["move_id"] == "bodypress"


def test_spread_ko_can_retarget_a_later_attack_into_an_immune_switch():
    from examples.llm.pokemon_search import PASS, _targeted_switch_replies, retarget_immunity

    allies = [{"species": "garchomp"}, {"species": "ursaluna"}]
    foes = [{"species": "chiyu", "types": ["dark", "fire"], "current_hp_fraction": .2},
            {"species": "incineroar", "types": ["fire", "dark"], "current_hp_fraction": .8}]
    switch = {"species": "dragonite", "types": ["dragon", "flying"]}
    first = {**_attack("earthquake", 100, "physical", "ground"), "target_position": None,
             "foe_matchups": [{"position": 1, "rough_damage_hp_fraction": [.3, .4]},
                              {"position": 2, "rough_damage_hp_fraction": [.3, .4]}]}
    later = {**_attack("headlongrush", 120, "physical", "ground"), "target_position": 1}
    speeds = [150, 80]
    assert retarget_immunity([first, later], allies, [foes[0], switch], speeds, False, None, False) == {
        "first_slot": 0, "retargeted_slot": 1, "immune_foe": "dragonite",
    }
    replies = list(_targeted_switch_replies([first, later], allies, foes, [switch],
                                            [[PASS], [PASS]], None, False, {}, speeds=speeds))
    assert any(left == PASS and right["species"] == "dragonite" for left, right in replies)
    assert retarget_immunity([first, later], allies, [foes[0], switch], speeds, True, None, False) is None


def test_switch_replies_include_an_immunity_into_the_attacked_slot():
    from examples.llm.pokemon_search import PASS, _targeted_switch_replies

    attack = {**_attack("thunderbolt", 90, "special", "electric"), "target_position": 2}
    ally = {"species": "ironhands", "types": ["electric"], "item": "Choice Specs"}
    foes = [{"species": "incineroar", "types": ["fire", "dark"]},
            {"species": "pelipper", "types": ["water", "flying"]}]
    reserves = [{"species": "garchomp", "types": ["ground", "dragon"]},
                {"species": "rillaboom", "types": ["grass"]}]
    replies = list(_targeted_switch_replies([attack, PASS], [ally, {}], foes, reserves,
                                             [[PASS], [PASS]], None, False, {}))
    assert len(replies) == 1
    assert replies[0][0] == PASS
    assert replies[0][1]["species"] == "garchomp"


@pytest.mark.parametrize("reserve_state", ["seen", "drafted", "fainted", "none"])
def test_battle_search_brings_coverage_into_the_beam_for_a_credible_immune_switch(monkeypatch, reserve_state):
    from examples.llm import pokemon_search as search
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant

    monkeypatch.setattr(search, "MAX_CANDIDATES", 4)
    active = combatant({"species": "ironhands", "current_hp_fraction": 1}, TEAM_SHEET)
    kingambit = combatant({"species": "kingambit", "current_hp_fraction": .15}, TEAM_SHEET)
    reserve = combatant({"species": "gholdengo", "current_hp_fraction": .6,
                         "confirmed_brought": reserve_state == "seen", "fainted": reserve_state == "fainted"}, TEAM_SHEET)
    slots = [{"active": active, "options": [
        {**_attack("closecombat", 120, "physical", "fighting"), "target_position": 1, "damage_stat": "atk"},
        {**_attack("firepunch", 75, "physical", "fire"), "target_position": 1, "damage_stat": "atk"},
    ]}, {"options": [PASS]}]
    ranked = [{"slot_0": 0, "slot_1": 0}, {"slot_0": 1, "slot_1": 0}]
    cards = {**TEAM_SHEET, "kingambit": {**TEAM_SHEET["kingambit"], "card_id": "test-set", "moves": ["kowtowcleave"]}}
    kingambit["moves"] = ["kowtowcleave"]
    results = search.battle_search(slots, [kingambit, {}], ranked, cards, [80, None, 70, None],
                                   reserves=() if reserve_state == "none" else [reserve])
    if reserve_state in {"seen", "drafted"}:
        assert results[0]["slot_0"] == 1
        assert results[0]["immune_switch_coverage"] == [
            {"foe_slot": 1, "switch_in": "gholdengo", "confirmed_brought": reserve_state == "seen"},
        ]
        direct = results[1]
        assert direct["slot_0"] == 0
        assert direct["reply_count"] == results[0]["reply_count"]
        assert direct["target_immunity_risks"] == [{"cause": "switch", "slot": 0, "foe": "gholdengo"}]
    else:
        assert [row["slot_0"] for row in results] == [0]
        assert results[0]["hp_after_worst_reply"][2] == 0


def test_battle_lookahead_reads_opponent_reserves_from_the_live_roster():
    from examples.pokemon_llm_agent import numbered_doubles_choice

    template = _doubles([_attack("closecombat", 120, "physical", "fighting")], [PASS])
    template["input"]["action"]["slots"][0]["active"] = {"species": "ironhands", "speed": 80}
    state = _state(template)
    state.raw["observation"] = {
        "turn": 3, "opponent_roster": ["kingambit", "gholdengo"],
        "opponent_active_pokemon": [{"species": "kingambit", "current_hp_fraction": .2}],
    }
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, battle_lookahead=True)
    assert choice.prompt["battle_lookahead"][0]["target_immunity_risks"] == [
        {"cause": "switch", "slot": 0, "foe": "Gholdengo"},
    ]


@pytest.mark.parametrize("reply,promotes", [("unconfirmed", True), ("confirmed", False), ("stay", False)])
def test_stay_in_ko_ranking_preserves_coverage_against_strong_known_replies(reply, promotes):
    from examples.llm.pokemon_search import _prefer_stay_in_ko

    coverage = {"worst": .2, "switch_projection": {
        "stay": {"worst": .3, "average": .6, "early_ko_support": {}},
        "confirmed_switch": {"worst": .2}, "unconfirmed_switch": {"worst": .2},
    }}
    ko = {"worst": -.2, "switch_projection": {
        "stay": {"worst": .8, "average": 1.4, "early_ko_support": {"farigiraf": .75}},
        "confirmed_switch": {"worst": .4}, "unconfirmed_switch": {"worst": -.2},
    }}
    branch = reply if reply == "stay" else f"{reply}_switch"
    ko["switch_projection"][branch]["worst"] = -.2
    table = [coverage, ko]
    _prefer_stay_in_ko(table)
    assert table[0] is (ko if promotes else coverage)
    assert ko.get("preferred_stay_in_ko") == (["farigiraf"] if promotes else None)


@pytest.mark.parametrize("foe_speed,expected", [(50, {0}), (90, set())])
def test_stay_in_ko_forecast_only_credits_damage_dealt_before_the_threat_acts(foe_speed, expected):
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    hands = combatant({"species": "ironhands"}, TEAM_SHEET)
    tyranitar = combatant({"species": "tyranitar", "current_hp_fraction": .25}, TEAM_SHEET)
    attack = {**_move("closecombat", hands), "target_position": 1}
    reply = {**_move("rockslide", tyranitar), "target_position": 0}
    kos = set()
    _forecast([hands, {}], [tyranitar, {}], [attack, PASS], [reply, PASS],
              [80, None, foe_speed, None], False, None, False, (), False, early_kos=kos)
    assert kos == expected


def test_switch_forecast_applies_intimidate_and_defiant_before_attacks():
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    def mon(species, **facts):
        return combatant({"species": species, **facts}, TEAM_SHEET)

    ours = [mon("rillaboom"), mon("archaludon")]
    foes = [mon("kingambit", ability="Defiant"), mon("ironhands", ability="Quark Drive")]
    attack = {**_move("drainpunch", foes[1]), "target_position": 2}
    def forecast(ability):
        reserve = mon("incineroar", ability=ability)
        return _forecast(ours, foes, [{"type": "switch", "combatant": reserve}, PASS], [PASS, attack],
                         [100, 80, 70, 60], False, None, False, (), False)

    dropped = forecast("Intimidate")
    neutral = forecast("Blaze")
    assert dropped[2][2]["stat_stages"]["atk"] == 1
    assert dropped[2][3]["stat_stages"]["atk"] == -1
    assert dropped[1][1] > neutral[1][1]
    assert "stat_stages" not in foes[1]


def test_switch_forecast_applies_weather_to_damage_and_speed_on_the_same_turn():
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    fish = combatant({"species": "basculegion", "ability": "Swift Swim"}, TEAM_SHEET)
    foe = combatant({"species": "incineroar"}, TEAM_SHEET)
    water = {**_move("waterfall", fish), "target_position": 1}
    def forecast(ability):
        pelipper = combatant({"species": "pelipper", "ability": ability}, TEAM_SHEET)
        return _forecast([fish, {}], [foe, {}], [water, {"type": "switch", "combatant": pelipper}], [PASS, PASS],
                         [72, 80, 120, None], False, None, False, (), False, weather="sun")

    rain = forecast("Drizzle")
    sun = forecast("Keen Eye")
    assert rain[7][0] == "rain"
    assert rain[7][2][0] == 144
    assert rain[1][2] < sun[1][2]


def test_switch_forecast_applies_psychic_terrain_before_fake_out():
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    hands = combatant({"species": "ironhands"}, TEAM_SHEET)
    steel = combatant({"species": "archaludon", "item": ""}, TEAM_SHEET)
    fake_out = {**_move("fakeout", hands), "target_position": 1}
    def forecast(ability):
        reserve = combatant({"species": "indeedeef", "ability": ability}, TEAM_SHEET)
        return _forecast([hands, {}], [steel, {}], [fake_out, PASS],
                         [PASS, {"type": "switch", "combatant": reserve}], [70, None, 90, None],
                         False, None, False, (), False)

    assert forecast("Psychic Surge")[1][2] == 1
    assert forecast("Own Tempo")[1][2] < 1


@pytest.mark.parametrize("ability,item,expected_hp", [
    ("Unseen Fist", "", 0.),
    ("Unseen Fist", "Protective Pads", .21),
    ("Magic Guard", "", .21),
])
def test_multi_hit_contact_can_ko_the_attacker_before_the_move_finishes(ability, item, expected_hp):
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    user = combatant({"species": "urshifurapidstrike", "ability": ability, "item": item,
                      "current_hp_fraction": .21}, TEAM_SHEET)
    foe = combatant({"species": "amoonguss", "item": "Rocky Helmet"}, TEAM_SHEET)
    move = {**_move("surgingstrikes", user), "target_position": 1}
    forecast = _forecast([user, {}], [foe, {}], [move, PASS], [PASS, PASS], [130, None, 40, None],
                         False, None, False, (), False)
    assert forecast[1][0] == pytest.approx(expected_hp)
    if expected_hp:
        assert forecast[1][2] < .78
    else:
        assert forecast[1][2] > .78


def test_recoil_is_capped_by_the_hp_actually_removed():
    from examples.llm.pokemon_presets import TEAM_SHEET
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_search import _forecast, _move

    rilla = combatant({"species": "rillaboom", "current_hp_fraction": .2}, TEAM_SHEET)
    foe = combatant({"species": "gyarados", "current_hp_fraction": .05}, TEAM_SHEET)
    wood_hammer = {**_move("woodhammer", rilla), "target_position": 1, "estimated_recoil_hp_fraction": .4}
    forecast = _forecast([rilla, {}], [foe, {}], [wood_hammer, PASS], [PASS, PASS], [100, None, 80, None],
                         False, None, False, (), False)
    assert forecast[1][2] == 0.
    assert .15 < forecast[1][0] < .2


@pytest.mark.parametrize("enemy_speed,early", [(150, True), (90, True), (210, False)])
def test_tailwind_ko_window(enemy_speed, early):
    allies = [{"species": "tornadus", "ability": "Prankster"}, {"species": "gholdengo", "speed": 100}]
    foe = {"species": "torkoal", "speed": enemy_speed, "current_hp_fraction": 0.1}
    _, audit = _projection_board([_status("tailwind"), _attack("tackle", 1, "physical", "normal")],
                                 [_attack("shadowball", 80, "special", "ghost")], allies, foe,
                                 {"torkoal": {"moves": ["Eruption"]}})
    wind = audit["alternatives"]["tailwind"]
    assert bool(wind["projection"]["early_ko_targets"]) == early
    if enemy_speed == 150:
        assert wind["score_gap"] == 0


def test_trick_room_checks_active_speed_and_preserves_a_slow_reserve_line():
    from examples.pokemon_llm_agent import numbered_doubles_choice

    def choose(with_reserve):
        reserve = {**_switch("ursaluna"), "speed": 45, "current_hp_fraction": 1}
        template = _doubles([_status("trickroom"), _status("protect")],
                            [_status("protect"), reserve] if with_reserve else [_status("protect")])
        slots = template["input"]["action"]["slots"]
        slots[0]["active"] = {"species": "hatterene", "speed": 100, "current_hp_fraction": 1}
        slots[1]["active"] = {"species": "fluttermane", "speed": 160, "current_hp_fraction": 1}
        state = _state(template)
        state.raw["observation"] = {"turn": 2, "opponent_active_pokemon": [
            {"species": "milotic", "speed": 78, "current_hp_fraction": 1},
            {"species": "toxapex", "speed": 54, "current_hp_fraction": 1},
        ]}
        return numbered_doubles_choice(state.legal_actions[0], state, seat_position=0, battle_lookahead=True)

    bad = choose(False)
    assert bad.prompt["speed_control_comparison"]["trickroom"]["losses"] == 4
    assert "trickroom" not in {option["move_id"] for option in bad.prompt["slots"][0]["options"]}

    future = choose(True)
    assert future.prompt["speed_control_comparison"]["trickroom"]["reserve_beneficiaries"][0]["species"] == "ursaluna"
    room = next(option for option in future.prompt["slots"][0]["options"] if option["move_id"] == "trickroom")
    switch = next(option for option in future.prompt["slots"][1]["options"] if option["type"] == "switch")
    assert future.build({"slot_0": room["id"], "slot_1": switch["id"]})["slot_1"]["species"] == "ursaluna"
    assert any("next_turn_speed_setup_delta" in row for row in future.prompt.get("battle_lookahead", []))


def test_draft_fundamentals_are_retrieved_by_own_picks_and_roster():
    from examples.llm.pokemon_guide import DRAFT_RULES, GUIDE, draft_rule_context

    assert len(GUIDE) == 48 and len(DRAFT_RULES) == 8
    opening = draft_rule_context({"incineroar"}, {"unfamiliar"}, {"pelipper"})
    assert {row["id"] for row in opening} == {"DRAFT-01", "DRAFT-04", "DRAFT-05", "DRAFT-06"}
    middle = draft_rule_context({"incineroar", "rillaboom"}, {"tornadus"}, set())
    assert middle[0]["id"] == "DRAFT-02"
    late = draft_rule_context({"a", "b", "c", "d"}, {"tornadus"}, set())
    assert {row["id"] for row in late} == {"DRAFT-03", "DRAFT-06", "DRAFT-07"}
    assert draft_rule_context(set(), set(), set(), preview=True)[0]["id"] == "DRAFT-08"


def test_switch_reset_competes_with_ko_and_unsafe_reserve():
    allies = [{"species": "gholdengo", "boosts": {"spa": -2}}, {"species": "klefki"}]
    foe = {"species": "torkoal", "current_hp_fraction": 1}
    cards = {"torkoal": {"moves": ["Eruption"]}}
    attack = _attack("shadowball", 80, "special", "ghost")
    def run(hp, reserve):
        return _projection_board([attack, _switch(reserve)], [_attack("tackle", 20, "physical", "normal")],
                                 allies, {**foe, "current_hp_fraction": hp}, cards)
    safe, _ = run(1, "milotic")
    assert safe["slot_0"]["type"] == "switch"
    strike, _ = run(0.05, "milotic")
    assert strike["slot_0"]["type"] == "move"
    fragile = {**_switch("ironbundle"), "current_hp_fraction": 0.05}
    _, audit = _projection_board([attack, fragile], [PASS], allies, foe, cards)
    assert audit["alternatives"]["switch"]["projection"]["estimated_remaining_hp"][0] == 0
    assert audit["alternatives"]["switch"]["score_gap"] > 0


def test_mixed_categories_and_fake_out_cover():
    cards = {"klefki": {"moves": ["Dazzling Gleam", "Foul Play"], "evs": {"atk": 252}}}
    allies = [{"species": "incineroar"}, {"species": "sylveon"}]
    def run(turn, ability):
        return _projection_board([_attack("fakeout", 40, "physical", "normal"), _status("protect")],
                                 [_status("calmmind"), _attack("moonblast", 95, "special", "fairy")],
                                 allies, {"species": "klefki", "ability": ability}, cards, turn=turn)
    _, fresh = run(1, "Prankster")
    _, stale = run(3, "Prankster")
    _, immune = run(1, "Inner Focus")
    assert set(fresh["opposing_attack_categories"]) == {"physical", "special"}
    covered = fresh["alternatives"]["calmmind"]
    assert covered["action"]["slot_0"]["move_id"] == "fakeout"
    assert covered["projection"]["score"] > immune["alternatives"]["calmmind"]["projection"]["score"]
    assert stale["alternatives"]["calmmind"]["action"]["slot_0"]["move_id"] != "fakeout"

@pytest.mark.parametrize("hp,expected", [(0.2, "grassyglide"), (1, "woodhammer")])
def test_rillaboom_uses_only_as_much_power_as_needed(hp, expected):
    attacks = [_attack("woodhammer", 120, "physical", "grass"), _attack("grassyglide", 55, "physical", "grass")]
    decision, audit = _projection_board(attacks, [PASS], [{"species": "rillaboom"}, None],
                                        {"species": "milotic", "current_hp_fraction": hp},
                                        {"milotic": {"moves": ["Ice Beam"]}}, terrain="Grassy Terrain")
    assert decision["slot_0"]["move_id"] == expected
    assert audit["alternatives"]["woodhammer"]["projection"]["estimated_recoil_hp_fraction"][0] > 0
    assert audit["alternatives"]["grassyglide"]["projection"]["estimated_recoil_hp_fraction"][0] == 0


@pytest.mark.parametrize("bait", [_status("nastyplot"), _switch("sylveon")])
def test_sucker_punch_bait_keeps_other_replies_live(bait):
    allies = [{"species": "gholdengo", "current_hp_fraction": 0.25}, None]
    attack = _attack("shadowball", 80, "special", "ghost")
    foe = {"species": "kingambit"}
    key = bait.get("move_id", "switch")
    options = [attack, bait]
    chosen, audit = _projection_board(options, [PASS], allies, foe, {"kingambit": {"moves": ["Sucker Punch"]}})
    assert chosen["slot_0"].get("move_id", "switch") == key
    forecast = audit["alternatives"][key]["projection"]
    assert forecast["sucker_punch_avoided_slots"][1] == [0]
    _, mixed = _projection_board(options, [PASS], allies, foe, {"kingambit": {"moves": ["Sucker Punch", "Iron Head"]}})
    assert mixed["alternatives"][key]["projection"]["opposing_replies"][1] == "ironhead"



def test_sucker_punch_can_still_hit_the_attacking_partner():
    allies = [{"species": "gholdengo"}, {"species": "fluttermane"}]
    _, audit = _projection_board([_status("nastyplot")], [_attack("moonblast", 95, "special", "fairy")],
                                 allies, {"species": "kingambit"}, {"kingambit": {"moves": ["Sucker Punch"]}})
    forecast = audit["projection"]
    assert forecast["sucker_punch_avoided_slots"][1] == [0]
    first, second = forecast["estimated_remaining_hp"]
    assert first == 1 and second < 1



def test_recurring_memory_counts_each_completed_seat_once(tmp_path):
    import json
    from examples.llm.pokemon_learning import completed_records, train_battle_policy
    from examples.llm.pokemon_lineup import PracticeLineup

    archive = tmp_path / "evaluation-test"
    archive.mkdir()
    decision = {"phase": "moving", "features": ["direct_attack"],
                "comparison": {"observed_board": [[{"species": "Iron Hands"}], [{"species": "Incineroar"}]]},
                "action": {"slot_0": {"type": "move", "move_id": "closecombat", "target": 1}}}
    row = {"seat": 0, "termination_reason": "completed", "outcome": "won",
           "our_leads": ["Iron Hands", "Sylveon"], "opponent_leads": ["Incineroar", "Klefki"],
           "decisions": [decision, decision]}
    for i in range(4):
        (archive / f"practice-result-{i}.json").write_text(json.dumps({**row, "match": str(i)}))
    (tmp_path / "practice-result-copy.json").write_text(json.dumps({**row, "match": "0"}))
    (archive / "practice-result-incomplete.json").write_text(json.dumps({**row, "match": "x", "termination_reason": "timeout"}))
    (archive / "practice-result-loss.json").write_text(json.dumps({**row, "match": "loss", "outcome": "lost",
                                                                 "decisions": [{"features": ["ordinary_switch"]}]}))
    rows = list(completed_records(tmp_path, include_experiments=True))
    assert len(rows) == 5
    assert len(list(completed_records(tmp_path))) == 1
    policy = train_battle_policy(None, records=rows)
    points, samples = policy.matchup_adjustments["ironhands", "closecombat", "incineroar"]
    assert samples == 4 and points > 0
    lineup = PracticeLineup(None, records=rows)
    assert len(lineup.results[(("incineroar", "klefki"), ("ironhands", "sylveon"))]) == 5



def test_immediate_credit_uses_actual_move_damage_and_tagged_recoil():
    from examples.llm.pokemon_turn_outcomes import attach_turn_outcomes
    from examples.llm.pokemon_learning import train_battle_policy

    choice = {"phase": "moving", "turn": 3, "features": ["direct_attack"],
              "comparison": {"observed_board": [[{"species": "Rillaboom", "hp": 1}],
                                                [{"species": "Iron Hands", "hp": .25}]]},
              "move_predictions": {"slot_0": {"user": "Rillaboom", "move": "woodhammer", "target": 1,
                                              "foe": "Iron Hands", "target_hp": .25, "safer_ko_moves": ["grassyglide"]}}}
    events = ["|turn|3", "|move|p2a: Hands|Drain Punch|p1a: Boom",
              "|-damage|p1a: Boom|70/100", "|move|p1a: Boom|Wood Hammer|p2a: Hands",
              "|-damage|p2a: Hands|0 fnt", "|faint|p2a: Hands", "|-damage|p1a: Boom|60/100|[from] Recoil",
              "|-damage|p1a: Boom|50/100|[from] psn"]
    attach_turn_outcomes([choice], 0, events)
    result = choice["turn_outcomes"]["slot_0"]
    assert result["ko"] and result["damage"] == .25 and result["recoil"] == pytest.approx(.1)
    record = {"outcome": "won", "decisions": [choice]}
    learned = train_battle_policy(None, records=[record, record]).turn_adjustments
    points, samples = learned["rillaboom", "woodhammer", "ironhands", "low"]
    assert points < 0 and samples == 2
    assert len(learned) == 1


def test_switched_target_and_missing_final_turn_get_no_outcome_label():
    from examples.llm.pokemon_turn_outcomes import attach_turn_outcomes

    decision = {"phase": "moving", "turn": 2, "move_predictions": {"slot_0": {"target": 1, "move": "grassyglide"}},
                "comparison": {"observed_board": [[{"hp": 1}], [{"hp": .2}]]}}
    for log in ([], ["|turn|2", "|switch|p2a: Fire|Arcanine|100/100",
                     "|move|p1a: Boom|Grassy Glide|p2a: Fire", "|-damage|p2a: Fire|78/100"]):
        attach_turn_outcomes([decision], 0, log)
        assert "turn_outcomes" not in decision



def test_preset_item_and_nature_change_damage_estimates():
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_matchups import move_facts, status_blocked

    target = combatant({"species": "gholdengo"}, {})
    attack = {**_attack("kowtowcleave", 85, "physical", "dark"), "damage_stat": "atk"}
    def damage(nature, item):
        attacker = combatant({"species": "kingambit"}, {"kingambit": {"nature": nature, "item": item}})
        return move_facts(attack, 1, None, [target], False, attacker=attacker)["foe_matchups"][0]["rough_damage_hp_fraction"][0]
    assert damage("Adamant", "Black Glasses") > damage("Adamant", "") > damage("Timid", "")
    assert status_blocked("spore", {"types": ["fire"], "item": "Safety Goggles"}, [], None, False, {})


def test_prankster_taunt_and_encore_lock():
    allies = [{"species": "whimsicott", "ability": "Prankster", "speed": 100}, None]
    foe = {"species": "tornadus", "speed": 150}
    taunt = {**_status("taunt"), "targets": [1]}
    attack = _attack("tackle", 20, "physical", "normal")
    decision, _ = _projection_board([taunt, attack], [PASS], allies, foe, {"tornadus": {"moves": ["Tailwind"]}})
    assert decision["slot_0"]["move_id"] == "taunt"
    decision, _ = _projection_board([taunt, attack], [PASS], [{"species": "whimsicott", "speed": 100}, None],
                                    foe, {"tornadus": {"moves": ["Tailwind"]}})
    assert decision["slot_0"]["move_id"] == "tackle"

    from examples.pokemon_llm_agent import numbered_doubles_choice
    template = _doubles([_status("reflect"), _switch("milotic")], [PASS])
    template["input"]["action"]["slots"][0]["active"] = {"species": "klefki"}
    state = _state(template)
    state.raw["observation"] = {
        "turn": 2, "your_side_conditions": ["Reflect"],
        "protocol_log": ["|turn|1", "|move|p1a: Klefki|Reflect|p1a: Klefki",
                         "|-start|p1a: Klefki|Encore", "|turn|2"],
    }
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    assert choice.fallback()["slot_0"] == _switch("milotic")


def test_observed_protect_and_wide_guard_get_turn_error_tags():
    from examples.llm.pokemon_turn_outcomes import attach_turn_outcomes

    decision = {"phase": "moving", "turn": 1, "comparison": {"observed_board": [[], []]}}
    attach_turn_outcomes([decision], 0, ["|turn|1", "|move|p1a: A|Tackle|p2a: B",
                                        "|-activate|p2a: B|move: Protect",
                                        "|move|p1b: C|Rock Slide|p2b: D",
                                        "|-activate|p2b: D|move: Wide Guard"])
    assert decision["error_tags"] == ["attack_blocked_by_protect", "attacked_into_wide_guard"]


def test_composition_plan_prefers_revealed_psyspam_leads():
    from examples.llm.pokemon_guide import COMPOSITIONS, composition_context, execution_comp
    from examples.llm.pokemon_lineup import PracticeLineup

    roster = ["Hatterene", "Indeedee-F", "Ursaluna", "Milotic", "Gyarados", "Archaludon"]
    assert len(COMPOSITIONS) == 12
    assert execution_comp({"hatterene", "indeedeef", "ursaluna"}) == "COMP-04"
    choice = PracticeLineup(None).choose(roster, {})
    assert set(choice["leads"]) == {"Hatterene", "Indeedee-F"}
    assert "Ursaluna" in choice["bring"]
    context = composition_context(["COMP-04"], {"hatterene", "indeedeef"}, "battle")
    assert "Trick Room" in context[0]["Turn1_Execution_Protocol"]
    assert len(context) == 1


def test_trick_room_composition_requires_a_setter_on_the_team_sheet():
    from examples.llm.pokemon_guide import execution_comp, viable_comps
    from examples.llm.pokemon_presets import TEAM_SHEET, trick_room_setters

    roster = {"incineroar", "cresselia", "ursaluna", "torkoal", "ironhands", "indeedeef"}
    assert len(TEAM_SHEET) == 48 and all(len(card["moves"]) == 4 for card in TEAM_SHEET.values())
    assert set(trick_room_setters(TEAM_SHEET)) == {"farigiraf", "hatterene", "porygon2"}
    assert execution_comp(roster) != "COMP-08"
    assert "COMP-08" not in viable_comps(roster, {"amoonguss"})
    assert execution_comp(roster | {"porygon2"}) == "COMP-08"
    changed = {"porygon2": {"moves": ["Protect", "Tri Attack", "Ice Beam", "Recover"]}}
    assert execution_comp(roster | {"porygon2"}, changed) != "COMP-08"


def test_psyspam_lead_guard_preserves_core_in_back_against_a_counter():
    from examples.llm.pokemon_lineup import PracticeLineup

    roster = ["Hatterene", "Indeedee-F", "Ursaluna", "Milotic", "Gyarados", "Archaludon"]
    observation = {"opponent_roster": ["Incineroar", "Basculegion"]}
    baseline = PracticeLineup(None, guard_psyspam_leads=False)
    candidate = PracticeLineup(None)
    assert baseline.choose(roster, observation)["leads"] == roster[:2]
    decision = candidate.choose(roster, observation)
    assert decision["leads"] != roster[:2]
    assert set(roster[:2]) <= set(decision["bring"])
    assert candidate.lead_reason["psyspam_lead_risk"]["counters"] == ["incineroar"]


def test_psyspam_lead_guard_checks_damage_from_revealed_sets():
    from examples.llm.pokemon_lineup import PracticeLineup

    roster = ["Hatterene", "Indeedee-F", "Ursaluna", "Milotic", "Gyarados", "Archaludon"]
    observation = {"your_roster": [{"species": "Hatterene", "moves": ["Trick Room"]},
                                   {"species": "Indeedee-F", "moves": ["Follow Me"]}],
                   "opponent_roster": [{"species": "Chi-Yu", "moves": ["Overheat"],
                                        "evs": {"spa": 252}, "nature": "Modest"},
                                       {"species": "Archaludon", "moves": ["Flash Cannon"],
                                        "evs": {"spa": 252}, "nature": "Modest"}]}
    candidate = PracticeLineup(None)
    candidate.observe(observation)
    decision = candidate.choose(roster, observation)
    risk = candidate.lead_reason["psyspam_lead_risk"]
    assert not risk["counters"] and risk["unsafe_setup"]
    assert set(decision["leads"]) != set(roster[:2])


def test_opening_pressure_changes_the_replacement_for_an_unsafe_psyspam_lead():
    from examples.llm.pokemon_lineup import PracticeLineup

    def card(species, moves, **stats):
        return {"species": species, "moves": moves, **stats}

    ours = [card("Iron Bundle", ["Hydro Pump", "Freeze-Dry", "Protect"]),
            card("Indeedee-F", ["Psychic", "Follow Me"], ability="Psychic Surge"),
            card("Hatterene", ["Psychic", "Trick Room"]), card("Talonflame", ["Brave Bird", "Tailwind"]),
            card("Iron Hands", ["Wild Charge", "Drain Punch", "Fake Out"], evs={"hp": 252}),
            card("Garchomp", ["Earthquake", "Dragon Claw"])]
    theirs = [card("Arcanine", ["Flare Blitz"], evs={"atk": 252}, nature="Adamant"),
              card("Iron Valiant", ["Close Combat"], evs={"atk": 252}, nature="Adamant"),
              card("Rillaboom", ["Wood Hammer"], evs={"atk": 252}, nature="Adamant")]
    observation = {"your_roster": ours, "opponent_roster": theirs}

    def preview(guard_opening_pressure):
        planner = PracticeLineup(None, guard_opening_pressure=guard_opening_pressure)
        planner.observe(observation)
        planner.openings.update({("arcanine", "ironvaliant"): 2, ("arcanine", "rillaboom"): 1,
                                 ("ironvaliant", "rillaboom"): 1})
        return planner.choose([card["species"] for card in ours], observation), planner.lead_reason

    baseline, _ = preview(False)
    candidate, evidence = preview(True)
    assert baseline["leads"] == ["Iron Bundle", "Indeedee-F"]
    assert candidate["leads"] == ["Talonflame", "Iron Hands"]
    assert set(candidate["bring"][2:]) == {"Hatterene", "Indeedee-F"}
    assert evidence["opening_pressure"]["original_ko_risk_openers"] == 3
    pressure = evidence["opening_pressure"]
    assert pressure["scenarios_tested"] == 3
    assert pressure["original_ko_risk_share"] - pressure["chosen_ko_risk_share"] >= .20


def test_lead_forecast_assigns_weight_to_unobserved_roster_pairs():
    from itertools import combinations

    from examples.llm.pokemon_lineup import PracticeLineup
    from examples.llm.pokemon_presets import TEAM_SHEET

    planner = PracticeLineup(None)
    opponents = {"pelipper", "basculegion", "incineroar", "ironhands"}
    planner.observe({"opponent_roster": [TEAM_SHEET[name] for name in opponents]})
    planner.openings.update({("basculegion", "pelipper"): 5, ("amoonguss", "pelipper"): 100})
    scenarios = planner._opposing_openings(opponents, ["Torkoal", "Flutter Mane"])

    assert {pair for pair, _ in scenarios} == set(combinations(sorted(opponents), 2))
    assert all(weight > 0 for _, weight in scenarios)
    assert sum(weight for _, weight in scenarios) == pytest.approx(1)
    assert scenarios[0][0] == ("basculegion", "pelipper")


@pytest.mark.parametrize("mode", ["PSYSPAM_LEADS", "OPENING_PRESSURE", "BATTLE_SEARCH", "REPLAY_PRIORS"])
def test_lead_benchmarks_use_same_snapshot_and_swap_seats(tmp_path, monkeypatch, mode):
    from examples import pokemon_benchmark_agent

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    monkeypatch.setenv("ALLSPARK_BASELINE_MEMORY", str(checkpoint))
    monkeypatch.setenv("ALLSPARK_TRAINED_MEMORY", str(checkpoint))
    monkeypatch.setenv("ALLSPARK_DECISION_LOG_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("ALLSPARK_COMPARE_PSYSPAM_LEADS", raising=False)
    monkeypatch.delenv("ALLSPARK_COMPARE_OPENING_PRESSURE", raising=False)
    monkeypatch.delenv("ALLSPARK_COMPARE_BATTLE_SEARCH", raising=False)
    monkeypatch.delenv("ALLSPARK_COMPARE_REPLAY_PRIORS", raising=False)
    monkeypatch.setenv(f"ALLSPARK_COMPARE_{mode}", "1")
    monkeypatch.setenv("ALLSPARK_MATCHUP_SEAT", "1")
    monkeypatch.delenv("ALLSPARK_COMPARE_REPLY_POLICY", raising=False)
    created = []

    def create_practice(**options):
        created.append(options)
        return lambda state, context: None

    monkeypatch.setattr(pokemon_benchmark_agent.smoke_agent, "create_practice_agent", create_practice)
    for session_id in ("first", "second"):
        for seat in (0, 1):
            agent = pokemon_benchmark_agent.create_learning_benchmark()
            agent(None, DecisionContext(session_id, None, "pokemon_vgc_doubles_draft", "agent", seat))

    alternating = [True, False, False, True]
    assert [entry["guard_psyspam_leads"] for entry in created] == (alternating if mode == "PSYSPAM_LEADS" else [True] * 4)
    assert [entry["guard_opening_pressure"] for entry in created] == (
        alternating if mode == "OPENING_PRESSURE" else [mode in {"BATTLE_SEARCH", "REPLAY_PRIORS"}] * 4)
    assert [entry["battle_lookahead"] for entry in created] == (
        alternating if mode == "BATTLE_SEARCH" else [mode == "REPLAY_PRIORS"] * 4)
    assert [entry["use_replay_priors"] for entry in created] == (alternating if mode == "REPLAY_PRIORS" else [False] * 4)
    assert all(entry["memory_directory"] == checkpoint and entry["project_replies"] for entry in created)


def test_replay_prior_falls_back_to_doubles_tendencies_for_new_presets():
    from examples.llm.pokemon_replay_priors import load_replay_priors, replay_context

    priors = load_replay_priors()
    assert sum(priors["matches_by_format"].values()) >= 500
    context = replay_context(priors, "opening", [{"species": "Not in the old pool"}, {"species": "Incineroar"}],
                             {"incineroar": {"fakeout"}})
    assert context["opponent_moves"]["Not in the old pool"] == {"use_general_doubles_tendencies": True}
    assert set(context["opponent_moves"]["Incineroar"]) == {"fakeout"}
    assert context["general_action_counts"]["protect"] > 0


def test_changed_live_team_sheet_keeps_moves_separate_from_replay_guesses():
    from examples.llm.pokemon_lineup import PracticeLineup, fixed_presets
    from examples.llm.pokemon_replay_priors import inferred_replies, load_replay_priors

    lineup = PracticeLineup(None)
    moves = ["Fake Out", "Parting Shot", "Flare Blitz", "Protect"]
    lineup.observe({"available_cards": [{"species": "Incineroar", "card_id": "vgc-incineroar", "moves": moves}]})
    assert not lineup.cards.use_team_sheet
    assert fixed_presets(lineup.cards, {"incineroar", "hatterene"}) == [{"species": "Incineroar", "moves": moves}]
    priors = load_replay_priors()
    assert not inferred_replies(priors, "opening", "incineroar", {"fakeout", "partingshot", "flareblitz", "protect"},
                                {"fakeout", "partingshot", "flareblitz", "knockoff"})
    assert inferred_replies(priors, "opening", "incineroar", set(), {"fakeout"}) == ["fakeout"]


def test_pokechamp_import_rejects_singles_low_rating_and_duplicate_replays():
    from scripts.build_pokechamp_priors import collect

    log = '\n'.join(("|gametype|doubles", "|switch|p1a: a|Tornadus, L50|100/100",
                     "|switch|p1b: b|Incineroar, L50|100/100", "|switch|p2a: c|Iron Hands, L50|100/100",
                     "|switch|p2b: d|Amoonguss, L50|100/100", "|turn|1", "|move|p1a: a|Tailwind|p1a: a",
                     "|move|p1b: b|Fake Out|p2a: c", "|faint|p2a: c", "|switch|p2a: e|Rillaboom, L50|100/100",
                     "|turn|2", "|switch|p1b: f|Gholdengo, L50|100/100"))
    battle = {"text": log, "battle_id": "one", "gamemode": "gen9vgc2024regg", "elo": "1600-1799"}
    rows = [battle, battle, dict(battle, battle_id="two", elo="1400-1599"),
            dict(battle, battle_id="three", text=log.replace("doubles", "singles"))]
    result = collect(rows, 1600)
    assert result["matches_by_format"] == {"gen9vgc2024regg": 1}
    assert result["action_kinds"] == {"opening": {"disruption": 1, "speed_control": 1}, "later": {"switch": 1}}


def test_human_practice_records_the_manual_pick_for_learning(tmp_path, monkeypatch):
    import json

    from examples import pokemon_human_practice

    monkeypatch.setenv("ALLSPARK_DECISION_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("ALLSPARK_HUMAN_SEAT", "1")
    write = pokemon_human_practice._write

    def respond(path, data):
        write(path, data)
        if path.name.startswith("request-"):
            write(path.with_name(path.name.replace("request-", "answer-", 1)), "2")

    monkeypatch.setattr(pokemon_human_practice, "_write", respond)
    state = _state({"action_id": "draft_pick:vgc-cresselia", "label": "Cresselia"},
                   {"action_id": "draft_pick:vgc-porygon2", "label": "Porygon2"})
    state.phase = "draft"
    context = DecisionContext("human-test", None, "pokemon_vgc_doubles_draft", "human", 0)
    player = pokemon_human_practice.create_agent()
    assert player(state, context).action.action_id == "draft_pick:vgc-porygon2"
    player.on_match_end("won", context, "completed")
    result = json.loads(next(tmp_path.glob("practice-result-*.json")).read_text(encoding="utf-8"))
    assert result["policy"] == "human-practice" and result["learning_summary"]["training_status"] == "eligible"
    assert result["decisions"][0]["decision_source"] == "human"


def test_human_controller_builds_two_numbered_battle_actions():
    from examples.pokemon_human_practice import _manual_request
    from examples.pokemon_llm_agent import numbered_doubles_choice

    state = _state(_doubles([_attack("thunderbolt", 90, "special", "electric"), _status("protect")], [PASS]))
    choice = numbered_doubles_choice(state.legal_actions[0], state, seat_position=0)
    display, build = _manual_request(state, choice)
    assert display["slots"][1]["options"] == ["Pass"]
    decision = build(["2", "1"])
    assert decision["slot_0"]["move_id"] == "protect" and decision["slot_1"] == PASS
    with pytest.raises(ValueError):
        build(["21", "1"])


def test_earthquake_filters_all_immune_but_keeps_a_forced_choice():
    from examples.pokemon_llm_agent import numbered_doubles_choice

    quake = {**_attack("earthquake", 100, "physical", "ground"), "targets": []}
    rock = _attack("rockslide", 75, "physical", "rock")
    for options in ([quake, rock], [quake]):
        template = _doubles(options, [_status("protect")])
        for slot, species in zip(template["input"]["action"]["slots"], ["landorustherian", "ironvaliant"]):
            slot["active"] = {"species": species}
        state = _state(template)
        state.raw["observation"] = {"turn": 7, "opponent_active_pokemon": [{"species": "thundurus"}]}
        audit = {}
        choice = numbered_doubles_choice(state.legal_actions[0], state, audit=audit)
        if len(options) > 1:
            assert choice.fallback()["slot_0"]["move_id"] == "rockslide"
            assert quake["move_id"] not in {o.get("move_id") for o in choice.prompt["slots"][0]["options"]}
        else:
            assert choice.fallback()["slot_0"]["move_id"] == "earthquake"
            assert audit["forced_ineffective_slots"] == [0]


def test_composition_scores_counter_availability_and_learns_from_it():
    from examples.llm.pokemon_guide import COUNTERS, CORES
    from examples.llm.pokemon_lineup import PracticeLineup

    comp = "COMP-04"
    core = CORES[comp]
    counter = next(iter(COUNTERS[comp] - core))
    records = [
        {"outcome": "won", "composition_pool": {"composition": comp, "band": "absent_from_pool"}}
        for _ in range(2)
    ]
    planner = PracticeLineup(None, records=records)
    planner.draft_pool_names = set(core)
    clear, info = planner._pool_value("indeedeef", core - {"indeedeef"}, set(core))
    assert info["band"] == "absent_from_pool" and info["outcome_samples"] == 2
    planner.draft_pool_names.add(counter)
    planner.seen_opponent.add(counter)
    contested, info = planner._pool_value("indeedeef", core - {"indeedeef"}, set(core))
    assert info["band"] == "opponent_has_counter" and contested < clear


def test_rain_preview_requires_and_brings_pelipper():
    from examples.llm.pokemon_guide import execution_comp
    from examples.llm.pokemon_lineup import PracticeLineup

    rain_without_setter = {"archaludon", "basculegion", "tornadus", "whimsicott"}
    assert execution_comp(rain_without_setter) is None
    assert execution_comp(rain_without_setter | {"pelipper"}) == "COMP-03"
    planner = PracticeLineup(None)
    result = planner.choose(["Archaludon", "Basculegion", "Tornadus", "Whimsicott", "Pelipper", "Incineroar"], {})
    assert "Pelipper" in result["bring"]
    assert planner.lead_reason["composition"] == "COMP-03"


def test_support_learning_credits_denials_and_protect_without_guessing():
    from examples.llm.pokemon_learning import train_battle_policy
    from examples.llm.pokemon_turn_outcomes import support_outcomes

    board = [[{"species": "incineroar"}, {"species": "amoonguss"}],
             [{"species": "tornadus"}, {"species": "milotic"}]]
    first = {"phase": "moving", "turn": 1, "comparison": {"observed_board": board},
             "action": {"slot_0": {"move_id": "fakeout", "target": 1},
                        "slot_1": {"move_id": "spore", "target": 2}},
             "move_predictions": {"slot_0": {"user": "incineroar", "move": "fakeout", "foe": "tornadus",
                                             "target_hp": 1, "safer_ko_moves": []}},
             "turn_outcomes": {"slot_0": {"damage": .1, "ko": False, "recoil": 0}}}
    second = {"phase": "moving", "turn": 2, "comparison": {"observed_board": board},
              "action": {"slot_0": {"move_id": "protect", "target": 0}}}
    protocol = ["|turn|1", "|move|p1a: Incineroar|Fake Out|p2a: Tornadus", "|cant|p2a: Tornadus|flinch",
                "|move|p1b: Amoonguss|Spore|p2b: Milotic", "|-status|p2b: Milotic|slp", "|cant|p2b: Milotic|slp",
                "|turn|2", "|move|p1a: Incineroar|Protect|p1a: Incineroar", "|cant|p2b: Milotic|slp",
                "|move|p2a: Tornadus|Hurricane|p1a: Incineroar", "|-activate|p1a: Incineroar|move: Protect",
                "|turn|3", "|switch|p2b: Rillaboom|Rillaboom, L50|100/100",
                "|cant|p2b: Rillaboom|slp"]
    samples = {row["move"]: row for row in support_outcomes([first, second], 0, protocol)}
    assert samples["fakeout"]["actions_denied"] == 1
    assert samples["spore"]["actions_denied"] == 2
    assert samples["protect"]["attacks_blocked"] == 1
    assert support_outcomes([first], 0, protocol[:2]) == []
    saved = {"outcome": "won", "decisions": [first, second], "support_outcomes": list(samples.values())}
    policy = train_battle_policy(None, records=[saved, saved])
    assert not policy.turn_adjustments
    assert policy.support_adjustments["fakeout", "tornadus"][0] > 0
    assert policy.support_adjustments["spore", "milotic"][0] > 0
    assert policy.support_adjustments["protect", None][0] > 0


def test_match_end_saves_and_prints_evidence_and_actual_score_changes(tmp_path, monkeypatch, capsys):
    import json
    from examples.llm.pokemon_learning import match_learning_report

    monkeypatch.setenv("ALLSPARK_DECISION_LOG_DIR", str(tmp_path))
    agent = smoke_agent.create_practice_agent()
    context = DecisionContext(session_id="summary", tournament_id=None, game_type="pokemon_vgc_doubles_draft",
                              agent_id="a", seat_position=0)
    agent.on_match_end("won", context, "completed")
    row = json.loads(next(tmp_path.glob("practice-result-*.json")).read_text(encoding="utf-8"))
    assert row["learning_summary"]["score_changes"] == []
    assert "Battle scores stayed the same" in capsys.readouterr().out

    previous = {**row, "match": "previous", "support_outcomes": [
        {"turn": 1, "move": "fakeout", "target": "tornadus", "actions_denied": 1},
    ]}
    record = {**previous, "match": "new"}
    report = match_learning_report(record, [previous, record])
    assert report["evidence"]["opposing_actions_denied"] == 1
    assert any(c["decision"] == ["fakeout", "tornadus"] and c["after"] > c["before"]
               for c in report["score_changes"])
    assert "Fake Out denied Tornadus" in report["summary"]
    assert match_learning_report(record, [previous], frozen=True)["score_changes"] == []
