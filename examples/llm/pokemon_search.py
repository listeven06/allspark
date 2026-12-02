"""Bounded adversarial lookahead for AltruAgent doubles.

The candidate/reply/value decomposition follows PokéChamp (Karten et al.,
ICML 2025). Transitions use Allspark's damage model and observable battle state.
"""

from itertools import product
from math import ceil, floor

from examples.llm.pokemon_learning import BOOST_STAT
from examples.llm.pokemon_lineup import DRAFT_DATA
from examples.llm.pokemon_matchups import (ALLY_SPREAD, FOE_SPREAD, RECOIL, WEATHER_SPEED, contact_hp_fraction,
                                          estimated_speed, grounded, move_facts, positive_priority, priority_blocked,
                                          speed_control_changes, stage_multiplier, status_blocked)
from examples.llm.pokemon_presets import preset_card, preset_move_names, species_id
from examples.llm.pokemon_projection import acts_first, combatant
from examples.llm.pokemon_replay_priors import replay_weight


PROTECT = {"protect", "detect"}
REDIRECT = {"followme", "ragepowder"}
PRIORITY = {"helpinghand": 5, "protect": 4, "detect": 4, "fakeout": 3, "wideguard": 3,
            "followme": 2, "ragepowder": 2, "extremespeed": 2, "suckerpunch": 1, "trickroom": -7}
DISABLE = {"spore", "sleeppowder", "hypnosis", "thunderwave", "willowisp"}
REPLAY_REPLIES = set(DRAFT_DATA["moves"]) | PROTECT | REDIRECT | DISABLE | {"wideguard", "tailwind", "trickroom"}
PASS = {"type": "pass"}
MAX_CANDIDATES = 10
CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
CONTACT_MOVES = frozenset(DRAFT_DATA["contact_moves"])
ENTRY_WEATHER = {"drizzle": "rain", "drought": "sun", "sandstream": "sandstorm", "snowwarning": "snow"}
ENTRY_TERRAIN = {"electricsurge": "electricterrain", "grassysurge": "grassyterrain",
                 "mistysurge": "mistyterrain", "psychicsurge": "psychicterrain"}
INTIMIDATE_IMMUNE = {"clearbody", "fullmetalbody", "hypercutter", "innerfocus", "oblivious", "owntempo",
                    "scrappy", "whitesmoke"}


def _identity(mon, field):
    return species_id(str(mon.get(field) or ""))


def _health(mon):
    hp = mon.get("current_hp_fraction")
    if not mon.get("species") or mon.get("fainted"):
        return 0.
    return hp if isinstance(hp, (int, float)) else 1.


def move_priority(action, mon, terrain, gravity):
    move = action.get("move_id")
    if type(action.get("priority")) is int and action["priority"] != 0:
        return action["priority"]
    if move in PRIORITY:
        return PRIORITY[move]
    return int(positive_priority(action, mon, terrain, gravity) or (
        action.get("category") == "status" and _identity(mon, "ability") == "prankster"
    ))


def _chance(action, weather=None):
    move = action.get("move_id")
    if move in {"thunder", "hurricane"}:
        if weather == "rain":
            return 1.
        if weather == "sun":
            return .5
    if move == "blizzard" and weather == "snow":
        return 1.
    accuracy = action.get("accuracy")
    if type(accuracy) not in (float, int) or accuracy <= 0:
        return 1.
    return min(1., accuracy / 100 if accuracy > 1 else accuracy)


def _move(name, mon):
    info = DRAFT_DATA["moves"].get(name)
    if not info:
        return {"type": "move", "move_id": name, "category": "status"}
    category = info["category"]
    stat = "def" if name == "bodypress" else "atk" if category == "physical" else "spa"
    stage = mon.get("stat_stages", {}).get(stat, 0) if name != "foulplay" else 0
    return {"type": "move", "move_id": name, "category": category, "move_type": info["type"],
            "base_power": info["power"], "damage_stat": stat, "attack_stage_multiplier": stage_multiplier(stage)}


def _spread(action):
    return action.get("move_id") in ALLY_SPREAD | FOE_SPREAD or action.get("target_type") in {
        "allAdjacent", "allAdjacentFoes",
    }


def _spread_on_field(action, attacker, terrain, gravity):
    return _spread(action) or (action.get("move_id") == "expandingforce"
                               and terrain == "psychicterrain" and grounded(attacker, gravity) is True)


def _damage(action, mon, targets, target, terrain, gravity, wide_guard=False, *, low_rolls=None, weather=None):
    facts = move_facts(action, target, None, targets, wide_guard, attacker=mon, terrain=terrain, gravity=gravity,
                       weather=weather)
    if facts.get("opponent_wide_guard"):
        return ()
    hits = []
    accuracy = _chance(action, weather)
    for entry in facts.get("foe_matchups", ()):
        lo, hi = entry.get("rough_damage_hp_fraction", (0., 0.))
        position = entry["position"] - 1
        hits.append((position, (lo + hi) * .5 * accuracy, entry.get("can_flinch")))
        if low_rolls is not None and accuracy >= .8:
            low_rolls[position] = lo
    return hits


def _max_hp(mon):
    return mon.get("max_hp") or (mon.get("stats") or {}).get("hp")


def _intimidate(board, source):
    def affect(index, reflecting=False):
        mon = board[index]
        ability = _identity(mon, "ability")
        if (not _health(mon) or ability in INTIMIDATE_IMMUNE or _identity(mon, "item") == "clearamulet"
                or mon.get("substitute")):
            return
        stages = mon["stat_stages"]
        attack = stages.get("atk", 0)
        if ability == "mirrorarmor":
            if not reflecting and attack > -6:
                affect(source, True)
        elif ability in {"contrary", "guarddog"}:
            stages["atk"] = min(6, attack + 1)
        elif attack > -6:
            stages["atk"] = max(-6, attack - (2 if ability == "simple" else 1))
            if ability == "defiant":
                stages["atk"] = min(6, stages["atk"] + 2)
            elif ability == "competitive":
                stages["spa"] = min(6, stages.get("spa", 0) + 2)

    for index in range(2 * (1 - source // 2), 2 * (1 - source // 2) + 2):
        affect(index)


def _switch_board(board, actions, speeds, room, weather, terrain):
    speeds = list(speeds)
    order = sorted((i for i, action in enumerate(actions) if action["type"] == "switch"),
                   key=lambda i: (speeds[i] or 0) * (1 if room else -1))
    original_weather = weather
    for i in order:
        action = actions[i]
        mon = action["combatant"]
        board[i] = {**mon, "stat_stages": {}}
        speeds[i] = action.get("speed_on_entry") or mon.get("speed_on_entry") or estimated_speed(
            mon, mon, DRAFT_DATA["base_speed"].get(_identity(mon, "species")), {}, False, original_weather,
        )
        ability = _identity(mon, "ability")
        weather = ENTRY_WEATHER.get(ability, weather)
        terrain = ENTRY_TERRAIN.get(ability, terrain)
        if ability == "intimidate":
            _intimidate(board, i)
    if weather != original_weather or order:
        if any(_health(mon) and _identity(mon, "ability") in {"cloudnine", "airlock"} for mon in board):
            weather = None
        for i, (mon, speed) in enumerate(zip(board, speeds)):
            if speed and (boost := WEATHER_SPEED.get(_identity(mon, "ability"))):
                if weather == boost and original_weather != boost:
                    speeds[i] *= 2
                elif original_weather == boost and weather != boost:
                    speeds[i] //= 2
    return board, speeds, weather, terrain


def _contact_loss(move, attacker, target):
    fraction = contact_hp_fraction(move, attacker, target)
    max_hp = _max_hp(attacker)
    if fraction and max_hp:
        # The item and ability trigger separately, with separate HP rounding.
        helmet = 1 / 6 if _identity(target, "item") == "rockyhelmet" else 0.
        return sum(max(1, floor(part * max_hp)) for part in (helmet, fraction - helmet) if part > .001) / max_hp
    return fraction


def _immune_target(action, attacker, foes, position, terrain, gravity):
    return any(hit["position"] == position and hit.get("type_multiplier") == 0
               for hit in move_facts(action, position, None, foes, False, attacker=attacker,
                                     terrain=terrain, gravity=gravity).get("foe_matchups", ()))


def _early_ko_target(options, allies, foes, speeds, room, terrain, gravity):
    """Find an exposed target a fast attack can reliably KO before a second attack."""
    if len(foes) < 2 or not all(foe and _health(foe) for foe in foes):
        return None
    if any(action.get("category") not in {"physical", "special"} for action in options):
        return None
    priorities = [move_priority(action, ally, terrain, gravity) for action, ally in zip(options, allies)]
    for i, j in ((0, 1), (1, 0)):
        first, second = options[i], options[j]
        target = second.get("target_position")
        if target not in (1, 2) or _spread(second):
            continue
        if first.get("target_position") != target and not _spread(first):
            continue
        if not acts_first(speeds[i], priorities[i], speeds[j], priorities[j], room):
            continue
        if _chance(first) < 1 or first.get("move_id") == "suckerpunch" or first.get("opponent_wide_guard"):
            continue
        ko_targets = {hit["position"] for hit in first.get("foe_matchups", ())
                      if "last_turn" not in hit and (hit.get("rough_damage_hp_fraction") or [0])[0]
                      >= _health(foes[hit["position"] - 1])}
        if ko_targets == {target}:
            return i, j, 3 - target
    return None


def retarget_immunity(options, allies, foes, speeds, room, terrain, gravity):
    early_ko = _early_ko_target(options, allies, foes, speeds, room, terrain, gravity)
    if early_ko:
        first, later, other = early_ko
        if _immune_target(options[later], allies[later], foes, other, terrain, gravity):
            return {"first_slot": first, "retargeted_slot": later, "immune_foe": foes[other - 1]["species"]}
    return None


def _targeted_switch_replies(actions, allies, enemies, reserves, lines, terrain, gravity, immunity_cache,
                             *, speeds=None, room=False):
    """Test immune pivots into attacked slots, including the destination after a KO."""
    early_ko = _early_ko_target(actions, allies, enemies, speeds, room, terrain, gravity) if speeds else None
    for i, foe in enumerate(enemies):
        if not _health(foe):
            continue
        attacks = [(action, ally) for action, ally in zip(actions, allies)
                   if action.get("target_position") == i + 1 and not _spread(action)
                   and action.get("category") in {"physical", "special"}]
        if early_ko and early_ko[2] == i + 1:
            later = early_ko[1]
            attacks.append((actions[later], allies[later]))
        if not attacks:
            continue
        candidates = []
        for reserve in reserves:
            if not _health(reserve):
                continue
            board = list(enemies)
            board[i] = reserve
            count = 0
            for action, ally in attacks:
                key = (id(action), i, reserve["species"])
                if key not in immunity_cache:
                    immunity_cache[key] = _immune_target(action, ally, board, i + 1, terrain, gravity)
                if immunity_cache[key]:
                    count += 1 + (_identity(ally, "item") in CHOICE_ITEMS)
            if count:
                candidates.append((count, bool(reserve.get("confirmed_brought")), reserve))
        if candidates:
            _, _, reserve = max(candidates, key=lambda row: row[:2])
            switch = {"type": "switch", "species": reserve["species"], "combatant": reserve}
            for partner in lines[1 - i][:2]:
                if partner["type"] != "switch":
                    yield (switch, partner) if i == 0 else (partner, switch)


def _switch_coverage_pair(ranked, primary, slots, allies, enemies, position, reserve, terrain, gravity, wide_guard, weather):
    """Find a pair that pressures the threatened slot whether it stays or switches."""
    targets = list(enemies)
    foe = targets[position]
    targets[position] = reserve
    hp = _health(foe)
    reserve_hp = _health(reserve)
    if not hp or not reserve_hp:
        return None
    cache = {}

    def damage_at(row, incoming):
        total = 0.
        board = targets if incoming else enemies
        for i, slot in enumerate(slots):
            index = row[f"slot_{i}"]
            key = i, index, incoming
            if key not in cache:
                action = slot["options"][index]
                target = action.get("target_position")
                if (_spread(action) or target == position + 1) and not (
                    incoming and action.get("move_id") == "suckerpunch"
                ):
                    cache[key] = sum(dmg for pos, dmg, _ in _damage(
                        action, allies[i], board, target, terrain, gravity, wide_guard, weather=weather,
                    ) if pos == position)
                else:
                    cache[key] = 0.
            total += cache[key]
        return total

    stay_damage = damage_at(primary, False)
    switch_damage = damage_at(primary, True)
    confirmed = reserve.get("confirmed_brought")
    pressure_threshold = min(.4, hp * .7) if confirmed else hp
    if stay_damage < pressure_threshold or switch_damage >= reserve_hp:
        return None

    def pressure(damage, health):
        return min(damage, health) + (1.25 if damage >= health else 0.)

    # Give the visible target more weight, especially when the switch-in is only drafted.
    stay_weight = .6 if confirmed else .75
    candidates = []
    for row in ranked:
        if row == primary:
            continue
        incoming = damage_at(row, True)
        if min(incoming, reserve_hp) - switch_damage < min(.15, reserve_hp):
            continue
        score = (stay_weight * pressure(damage_at(row, False), hp)
                 + (1 - stay_weight) * pressure(incoming, reserve_hp))
        candidates.append((score, row))
    return max(candidates, key=lambda entry: entry[0])[1] if candidates else None


def _opponent_options(foe, allies, moves, reserves, terrain, gravity, protect_success, last_move, priors=None,
                      phase="later", *, weather=None):
    if not _health(foe):
        return [PASS]
    by_target = {}
    spread = []
    status = []
    for move in sorted(moves):
        action = _move(move, foe)
        if move == "fakeout" and not foe.get("fresh_entry"):
            continue
        if action["category"] in {"physical", "special"}:
            targets = [0] if _spread_on_field(action, foe, terrain, gravity) else [
                i for i, ally in enumerate(allies, 1) if _health(ally)
            ]
            for target in targets:
                damage = sum(hit for _, hit, _ in _damage(action, foe, allies, target, terrain, gravity, weather=weather))
                # Retain tied targeted alternatives so coordinated double-targets remain possible.
                weight = damage + .12 * (move == "fakeout") + .02 * (move == last_move)
                if priors:
                    opponent = _identity(allies[target - 1], "species") if target else ""
                    weight += .12 * replay_weight(priors, phase, _identity(foe, "species"), move, opponent)
                candidate = (weight, {**action, "target_position": target})
                if not target:
                    spread.append(candidate)
                elif target not in by_target or weight > by_target[target][0]:
                    by_target[target] = candidate
        elif move in DISABLE:
            for i, ally in enumerate(allies, 1):
                if _health(ally) and not status_blocked(move, ally, allies, terrain, gravity, foe):
                    status.append({**action, "target_position": i})
        elif move in REDIRECT or move in {"wideguard", "tailwind", "trickroom"}:
            status.append(action)
    options = [row[1] for row in by_target.values()]
    if spread:
        options.append(max(spread, key=lambda row: row[0])[1])
    protection = sorted(moves & PROTECT)
    if protection:
        options.append({**_move(protection[0], foe), "consecutive_protection_success_at_most": protect_success})
    options.extend(status[:2])
    if reserves:
        # A drafted reserve may not have been brought. Compare one switch hypothesis per slot.
        incoming = [(_move(name, ally), ally) for ally in allies if _health(ally)
                    for name in map(species_id, preset_move_names(ally)) if name in DRAFT_DATA["moves"]]

        def danger(reserve):
            return max((sum(dmg for _, dmg, _ in _damage(attack, ally, [reserve], 1, terrain, gravity, weather=weather))
                        for attack, ally in incoming), default=0.)

        reserve = min(reserves, key=danger)
        options.append({"type": "switch", "species": reserve["species"], "combatant": reserve})
    return options or [PASS]


def _forecast(ours, theirs, our_actions, foe_actions, speeds, room, terrain, gravity, screens, foe_wide_guard,
              *, track_targets=False, early_kos=None, weather=None):
    actions = (*our_actions, *foe_actions)
    board = [{**mon, "stat_stages": dict(mon.get("stat_stages", {}))} for mon in (*ours, *theirs)]
    if any(action["type"] == "switch" for action in actions):
        board, speeds, weather, terrain = _switch_board(board, actions, speeds, room, weather, terrain)
    hp = [_health(mon) for mon in board]
    starting_hp = hp.copy()
    damage_before_action = [0., 0.]
    blocked = set()
    protected = {}
    redirect = {}
    helping = set()
    guarding = {1} if foe_wide_guard else set()
    field_speed = [False, False]
    applied_speed = set()
    side_screens = [set(screens), set()]
    field_room = room
    turns = [i for i, action in enumerate(actions) if action["type"] == "move" and hp[i] > 0]
    disabled = set()
    tempo = 0.
    target_failures = []
    while turns:
        def order(i):
            speed = (speeds[i] or 0) * (2 if field_speed[i // 2] else 1)
            return move_priority(actions[i], board[i], terrain, gravity), -speed if field_room else speed, i

        i = max(turns, key=order)
        turns.remove(i)
        if i in blocked or hp[i] <= 0:
            continue
        action, mon = actions[i], board[i]
        move = action.get("move_id")
        side = i // 2
        offset = 2 * (1 - side)
        sign = 1 if side == 0 else -1
        target = action.get("target_position")
        foe_indices = range(offset, offset + 2)
        targets = [{**board[j], "current_hp_fraction": hp[j], "fainted": hp[j] <= 0} for j in foe_indices]
        if move in PROTECT:
            protected[i] = action.get("consecutive_protection_success_at_most", 1.)
            continue
        if move in REDIRECT:
            redirect[side] = i
            continue
        if move == "wideguard":
            guarding.add(side)
            continue
        if move == "helpinghand":
            helping.add(i ^ 1)
            continue
        if move in {"reflect", "lightscreen", "auroraveil"}:
            if move not in side_screens[side]:
                side_screens[side].add(move)
                tempo += sign * .08
            continue
        if move in BOOST_STAT:
            stat = BOOST_STAT[move]
            stages = mon["stat_stages"]
            gain = 2 if move in {"swordsdance", "nastyplot", "irondefense"} else 1
            if stages.get(stat, 0) < 6:
                stages[stat] = min(6, stages.get(stat, 0) + gain)
                tempo += sign * .06
            continue
        if move in {"tailwind", "trickroom"}:
            our_order = [{"speed": (speeds[j] or 0) * (2 if field_speed[side] else 1)}
                         for j in range(side * 2, side * 2 + 2) if hp[j] > 0]
            foe_order = [{"speed": (speeds[j] or 0) * (2 if field_speed[1 - side] else 1)}
                         for j in foe_indices if hp[j] > 0]
            change = speed_control_changes(our_order, foe_order, field_room, move)
            tempo += sign * .08 * (change["gains"] - change["losses"])
            if move == "tailwind":
                field_speed[side] = True
            else:
                field_room = not field_room
            applied_speed.add((side, move))
            continue
        target_index = offset + target - 1 if target in (1, 2) else None
        original_target = target_index
        retargeted = False
        spread = _spread_on_field(action, mon, terrain, gravity)
        if target_index is not None and not spread:
            redirected = redirect.get(1 - side)
            ignores_powder = ("grass" in (mon.get("types") or ()) or _identity(mon, "ability") == "overcoat"
                              or _identity(mon, "item") == "safetygoggles")
            if redirected is not None and hp[redirected] > 0 and not (
                    actions[redirected].get("move_id") == "ragepowder" and ignores_powder
            ) and _identity(mon, "ability") not in {"stalwart", "propellertail"}:
                target_index = redirected
            elif hp[target_index] <= 0:
                target_index = next((j for j in foe_indices if hp[j] > 0), target_index)
                retargeted = target_index != original_target
            target = target_index - offset + 1
        if move in DISABLE:
            if (target_index is not None and hp[target_index] > 0 and protected.get(target_index, 0) < 1
                    and target_index not in disabled and not status_blocked(move, board[target_index], targets, terrain, gravity, mon)
                    and not priority_blocked({**action, "priority": move_priority(action, mon, terrain, gravity)},
                                             board[target_index], targets, terrain, gravity, mon)):
                disabled.add(target_index)
                sleep = move in {"spore", "sleeppowder", "hypnosis"}
                if sleep and _chance(action, weather) == 1 and target_index not in protected:
                    blocked.add(target_index)
                tempo += sign * (.22 if sleep else .12) * _chance(action, weather)
            continue
        if move == "suckerpunch" and (target_index not in turns or actions[target_index].get("category") not in {"physical", "special"}):
            continue
        if action.get("category") not in {"physical", "special"}:
            continue
        if (track_targets and side == 0 and target_index is not None and hp[target_index] > 0
                and not spread and (retargeted or actions[target_index]["type"] == "switch")
                and _immune_target(action, mon, targets, target, terrain, gravity)):
            cause = "retarget" if retargeted else "switch"
            target_failures.append((cause, i, board[target_index]["species"]))
            tempo -= .15 + (.15 if _identity(mon, "item") in CHOICE_ITEMS else 0)
        if target in (-1, -2):
            if move == "pollenpuff" and hp[i ^ 1] > 0:
                hp[i ^ 1] = min(1., hp[i ^ 1] + .5 * (1 - protected.get(i ^ 1, 0)))
            continue
        if (stat := action.get("damage_stat")) and move != "foulplay":
            # Re-evaluate the relevant stage after any preceding action, including Stamina and Body Press.
            action = {**action, "attack_stage_multiplier": stage_multiplier(mon["stat_stages"].get(stat, 0))}
        contact = move in CONTACT_MOVES or action.get("makes_contact")
        unshielded = contact and _identity(mon, "ability") == "unseenfist"
        screen = "reflect" if action["category"] == "physical" else "lightscreen"
        dealt_damage = False
        recoil_damage = 0.
        recoil = RECOIL.get(move, 0.)
        low_rolls = {} if early_kos is not None and side == 0 else None
        for position, damage, flinch in _damage(action, mon, targets, target, terrain, gravity,
                                               1 - side in guarding, low_rolls=low_rolls, weather=weather):
            if hp[i] <= 0:
                break
            j = offset + position
            exposed = 1 if unshielded else 1 - protected.get(j, 0)
            multiplier = exposed * (1.5 if i in helping else 1)
            if screen in side_screens[1 - side] or "auroraveil" in side_screens[1 - side]:
                multiplier *= 2 / 3
            damage *= multiplier
            landed = 3 if move == "surgingstrikes" else 1
            if contact and damage > 0 and hp[j] > 0:
                contact_cost = _contact_loss(move, mon, board[j]) * exposed * _chance(action, weather)
                landed = min(landed, ceil(hp[j] * landed / damage))
                if contact_cost > 0:
                    # A contact KO can end Surging Strikes before all three hits land.
                    landed = min(landed, max(1, ceil((hp[i] - 1e-12) / contact_cost)))
                    hp[i] = max(0., hp[i] - landed * contact_cost)
            landed_fraction = landed / 3 if move == "surgingstrikes" else 1
            damage *= landed_fraction
            actual = min(hp[j], damage)
            if recoil and actual > 0:
                recoil_damage += actual * (_max_hp(board[j]) or 0)
            hp[j] -= actual
            dealt_damage |= damage > 0
            if low_rolls is not None and j in turns:
                damage_before_action[position] += low_rolls.get(position, 0) * multiplier * landed_fraction
                if hp[j] == 0 and damage_before_action[position] >= starting_hp[j]:
                    early_kos.add(position)
            if damage > 0 and hp[j] > 0 and _identity(board[j], "ability") == "stamina":
                stages = board[j]["stat_stages"]
                stages["def"] = min(6, stages.get("def", 0) + landed)
            if flinch and damage > 0 and move == "fakeout":
                blocked.add(j)
        if (move in ALLY_SPREAD or action.get("target_type") == "allAdjacent") and hp[i ^ 1] > 0 and hp[i] > 0:
            j = i ^ 1
            ally = {**board[j], "current_hp_fraction": hp[j]}
            hits = _damage(action, mon, [ally, targets[0]], 1, terrain, gravity, weather=weather)
            damage = next((amount for pos, amount, _ in hits if pos == 0), 0.)
            hp[j] = max(0., hp[j] - damage * (1 - protected.get(j, 0)))
        if dealt_damage:
            if recoil and hp[i] > 0 and _identity(mon, "ability") not in {"rockhead", "magicguard"}:
                if recoil_damage > 0 and (max_hp := _max_hp(mon)):
                    hp[i] = max(0., hp[i] - max(1, floor(.5 + recoil_damage * recoil)) / max_hp)
                elif action.get("estimated_recoil_hp_fraction"):
                    hp[i] = max(0., hp[i] - action["estimated_recoil_hp_fraction"])
            for stat, drop in action.get("usual_self_drops", {}).items():
                stages = mon["stat_stages"]
                stages[stat] = max(-6, stages.get(stat, 0) + drop)

    for i, mon in enumerate(board):
        if hp[i] > 0:
            status = _identity(mon, "status") or _identity(mon, "status_condition")
            if status in {"brn", "burn"}:
                hp[i] = max(0., hp[i] - 1 / 16)
            elif status in {"psn", "poison", "tox", "toxic"}:
                hp[i] = max(0., hp[i] - (1 / 8 if status in {"psn", "poison"} else 1 / 16))
            if weather == "sandstorm" and _identity(mon, "ability") not in {
                "magicguard", "overcoat", "sandforce", "sandrush", "sandveil",
            } and _identity(mon, "item") != "safetygoggles":
                types = (mon.get("tera_type"),) if mon.get("is_terastallized") else mon.get("types") or ()
                if not {"rock", "ground", "steel"}.intersection(t.lower() for t in types if isinstance(t, str)):
                    hp[i] = max(0., hp[i] - 1 / 16)
            if terrain == "grassyterrain" and hp[i] > 0 and grounded(mon, gravity) is True:
                hp[i] = min(1., hp[i] + 1 / 16)
            if _identity(mon, "item") == "leftovers" and hp[i] > 0:
                hp[i] = min(1., hp[i] + 1 / 16)
    losses = [sum(starting_hp[i] - hp[i] + 1.25 * (starting_hp[i] > 0 and hp[i] <= 0) for i in slots)
              for slots in (range(2), range(2, 4))]
    if any(o.get("move_id") in PROTECT for o in our_actions) and all(
        o.get("move_id") in PROTECT or o["type"] == "pass" for o in our_actions
    ):
        # Blocking damage has limited value when the turn creates no attack, switch, or setup.
        tempo -= .22
    return losses[1] - losses[0] + tempo, hp, board, field_room, field_speed, applied_speed, target_failures, (weather, terrain, speeds)


def _next_turn_value(forecast, first_actions, cards, gravity, screens, own_reserves=()):
    _, hp, board, room, winds, _, _, (weather, terrain, speeds) = forecast
    if (not any(hp[:2]) or not any(hp[2:]) or any(_health(mon) > 0 and after <= 0 for mon, after in zip(board, hp))
            or any(a.get("move_id") in DISABLE | {"reflect", "lightscreen", "auroraveil"} for a in first_actions)):
        # Forced replacements and newly inflicted status require a fresh server observation.
        return None
    mons = [{**mon, "current_hp_fraction": hp[i], "fresh_entry": first_actions[i]["type"] == "switch"}
            for i, mon in enumerate(board)]
    future_speeds = [(s or 0) * (2 if winds[i // 2] else 1) for i, s in enumerate(speeds)]
    active_names = {_identity(mon, "species") for mon in mons[:2]}

    def options(side):
        offset = 2 * side
        foes = mons[2 - offset:4 - offset]
        choices = []
        for i in range(offset, offset + 2):
            if hp[i] <= 0:
                choices.append([PASS])
                continue
            mon, previous = mons[i], first_actions[i]
            known = set(map(species_id, preset_card(mon["species"], cards)["moves"]))
            if previous["type"] == "move" and _identity(mon, "item") in {"choiceband", "choicespecs", "choicescarf"}:
                known &= {previous.get("move_id")}
            protect_chance = 1. if previous.get("move_id") not in PROTECT else min(
                1 / 3, previous.get("consecutive_protection_success_at_most", 1.) / 3
            )
            options = _opponent_options(mon, foes, known, (), terrain, gravity, protect_chance,
                                        previous.get("move_id"), weather=weather)
            pressure = [(sum(min(amount, _health(foes[j])) for j, amount, _ in
                             _damage(action, mon, foes, action.get("target_position"), terrain, gravity, weather=weather)), action)
                        for action in options]
            pressure.sort(key=lambda row: row[0], reverse=True)
            candidate = [row[1] for row in pressure[:2]]
            if hp[i] < .45:
                cover = next((a for a in options if a.get("move_id") in PROTECT), None)
                if cover is not None and cover not in candidate:
                    candidate[-1] = cover
            if side == 0 and i < len(own_reserves):
                # Preserve a line where the setter survives, then the slower
                # partner enters on the following turn under the new room.
                pivot = next((action for action in own_reserves[i]
                              if _identity(action, "species") not in active_names), None)
                if pivot:
                    entry = pivot.get("speed_on_entry")
                    candidate.append({**pivot, "combatant": combatant(pivot, cards),
                                      "speed_on_entry": entry * (2 if winds[0] else 1) if entry else None})
            choices.append(candidate)
        return [pair for pair in product(*choices) if not (
            pair[0]["type"] == pair[1]["type"] == "switch" and pair[0]["species"] == pair[1]["species"]
        )]

    own, enemy = options(0), options(1)
    return max(min(_forecast(mons[:2], mons[2:], ours, theirs, future_speeds, room, terrain, gravity,
                             screens, False, weather=weather)[0] for theirs in enemy) for ours in own)


def _switch_evidence(forecasts, weights, early_kos, enemies):
    groups = {"stay": [], "confirmed_switch": [], "unconfirmed_switch": []}
    for (forecast, branch), weight, kos in zip(forecasts, weights, early_kos):
        switches = [reply for reply in branch if reply["type"] == "switch"]
        kind = ("stay" if not switches else "confirmed_switch" if all(
            a["combatant"].get("confirmed_brought") for a in switches
        ) else "unconfirmed_switch")
        groups[kind].append((forecast[0], weight, kos))
    evidence = {kind: {"worst": round(min(value for value, _, _ in replies), 3)}
                for kind, replies in groups.items() if replies}
    if staying := groups["stay"]:
        total = sum(weight for _, weight, _ in staying)
        evidence["stay"]["average"] = round(sum(value * weight for value, weight, _ in staying) / total, 3)
        evidence["stay"]["early_ko_support"] = {
            foe["species"]: round(sum(weight for _, weight, kos in staying if i in kos) / total, 3)
            for i, foe in enumerate(enemies) if any(i in kos for _, _, kos in staying)
        }
    return evidence


def _prefer_stay_in_ko(table):
    """Keep a strong KO line when its main downside requires an unconfirmed switch."""
    best = table[0]["switch_projection"]
    if "stay" not in best:
        return
    best_stay = best["stay"]
    for i, row in enumerate(table[1:], 1):
        projection = row["switch_projection"]
        stay = projection.get("stay")
        hypothetical = projection.get("unconfirmed_switch")
        if not stay or not hypothetical or hypothetical["worst"] >= stay["worst"] - .1:
            continue
        if stay["worst"] < best_stay["worst"] - .1 or stay["average"] < best_stay["average"] + .2:
            continue
        confirmed = projection.get("confirmed_switch")
        if confirmed and confirmed["worst"] < best.get("confirmed_switch", best_stay)["worst"] - .1:
            continue
        if row["worst"] < table[0]["worst"] - .65:
            continue
        gained = [name for name, support in stay["early_ko_support"].items()
                  if support >= .5 and support >= best_stay["early_ko_support"].get(name, 0.) + .25]
        if gained:
            row["preferred_stay_in_ko"] = gained
            table.insert(0, table.pop(i))
            return


def battle_search(slots, foes, ranked, cards, speeds, *, terrain=None, gravity=False, room=False, weather=None,
                  screens=(), wide_guard=False, foe_moves=None, foe_last=None, foe_protection=None, reserves=(),
                  replay_priors=None, phase="later", hypothetical_moves=None):
    """Compare a bounded set of legal pairs against coordinated foe replies."""
    if any(slot.get("force_switch") for slot in slots) or not ranked or not any(foes):
        return []
    allies = [(slot.get("active") or {}) for slot in slots]
    enemies = [(foes[i] or {}) if i < len(foes) else {} for i in range(2)]
    if not any(_health(mon) for mon in allies) or not any(_health(mon) for mon in enemies):
        return []
    reserves = [reserve for reserve in reserves if _health(reserve)]
    lines = []
    for i, mon in enumerate(enemies):
        name = _identity(mon, "species")
        known = (set(map(species_id, preset_card(name, cards)["moves"])) | (foe_moves or {}).get(name, set())
                 | set(map(species_id, preset_move_names(mon))) | set((hypothetical_moves or {}).get(name, ())))
        lines.append(_opponent_options(mon, allies, known, reserves, terrain, gravity,
                                       (foe_protection or {}).get(i, 1.), (foe_last or {}).get(i), replay_priors, phase,
                                       weather=weather))
    branches = [pair for pair in product(*lines) if not (pair[0]["type"] == pair[1]["type"] == "switch"
                and pair[0]["species"] == pair[1]["species"])]
    if not branches or all(a["type"] == "pass" for pair in branches for a in pair):
        return []

    def likelihood(branch):
        weight = 1.
        if replay_priors:
            for foe, action in zip(enemies, branch):
                move = action.get("move_id") or action["type"]
                target = action.get("target_position")
                rival = _identity(allies[target - 1], "species") if target in (1, 2) else ""
                weight *= replay_weight(replay_priors, phase, _identity(foe, "species"), move, rival)
        return weight

    reserve_setup = None
    for row in ranked:
        pair = [slots[i]["options"][row[f"slot_{i}"]] for i in range(2)]
        if any(action.get("speed_reserve_targets") for action in pair):
            if reserve_setup is None:
                reserve_setup = row
            if any(partner.get("species") in action.get("speed_reserve_targets", ())
                   for action, partner in (pair, pair[::-1])):
                reserve_setup = row
                break
    beam = list(ranked[:MAX_CANDIDATES - 3 - int(reserve_setup is not None)])
    if reserve_setup is not None and reserve_setup not in beam:
        beam.append(reserve_setup)
    for category in ("attack", "switch", "setup"):
        for row in ranked:
            actions = [slots[i]["options"][row[f"slot_{i}"]] for i in range(2)]
            kinds = {"switch" if a["type"] == "switch" else "attack" if a.get("category") in {"physical", "special"}
                     else "setup" if a.get("move_id") not in PROTECT and a["type"] == "move" else "wait" for a in actions}
            if category in kinds:
                if row not in beam:
                    beam.append(row)
                break
    immunity_cache = {}
    coverage_pairs = {}
    checked_positions = set()
    # Add only the first credible coverage line for each threatened enemy slot.
    for row in list(beam) if reserves else ():
        if len(checked_positions) == 2:
            break
        options = [slots[i]["options"][row[f"slot_{i}"]] for i in range(2)]
        switches = {}
        for reply in _targeted_switch_replies(options, allies, enemies, reserves, lines, terrain, gravity, immunity_cache):
            i = 0 if reply[0]["type"] == "switch" else 1
            switch = reply[i]
            switches.setdefault((i, switch["species"]), []).append(reply)
        for (i, name), replies in switches.items():
            if i in checked_positions:
                continue
            reserve = replies[0][i]["combatant"]
            coverage = _switch_coverage_pair(ranked, row, slots, allies, enemies, i, reserve, terrain, gravity,
                                             wide_guard, weather)
            if coverage is None:
                continue
            checked_positions.add(i)
            # Every candidate sees the same credible reply, even when its own move would hit the reserve.
            branches.extend(reply for reply in replies if reply not in branches)
            key = (coverage["slot_0"], coverage["slot_1"])
            coverage_pairs.setdefault(key, []).append({"foe_slot": i + 1, "switch_in": name,
                                                        "confirmed_brought": bool(reserve.get("confirmed_brought"))})
            if coverage not in beam:
                beam.append(coverage)

    table = []
    for row in beam:
        options = [slots[i]["options"][row[f"slot_{i}"]] for i in range(2)]
        our_actions = [{**action, "combatant": combatant(action, cards)} if action["type"] == "switch" else action
                       for action in options]
        tested_branches = list(branches)
        for reply in _targeted_switch_replies(options, allies, enemies, reserves, lines, terrain, gravity,
                                               immunity_cache, speeds=speeds, room=room):
            if reply not in tested_branches:
                tested_branches.append(reply)
        reply_weights = list(map(likelihood, tested_branches))
        weight_total = sum(reply_weights)
        forecasts = []
        early_kos = []
        for branch in tested_branches:
            kos = set()
            score = _forecast(allies, enemies, our_actions, branch, speeds, room, terrain, gravity, screens,
                              wide_guard, track_targets=True,
                              early_kos=kos if reserves and all(a["type"] != "switch" for a in branch) else None,
                              weather=weather)
            forecasts.append((score, branch))
            early_kos.append(kos)
        worst_paths = sorted(forecasts, key=lambda item: item[0][0])[:2]
        continuations = []
        for forecast, branch in worst_paths:
            steps = forecast[5]
            beneficiaries = {name for action in our_actions if (0, action.get("move_id")) in steps
                             for name in action.get("speed_reserve_targets", ())}
            own_reserves = [
                [action for action in slot["options"] if action["type"] == "switch" and action.get("species") in beneficiaries]
                for slot in slots
            ] if beneficiaries else ()
            future = _next_turn_value(forecast, (*our_actions, *branch), cards, gravity, screens, own_reserves)
            setup_delta = None
            if future is not None and any(side == 0 for side, _ in steps):
                score, hp, board, next_room, winds, _, _, field = forecast
                without = (score, hp, board, not next_room if (0, "trickroom") in steps else next_room,
                           [False if (0, "tailwind") in steps else winds[0], winds[1]], steps, [], field)
                baseline = _next_turn_value(without, (*our_actions, *branch), cards, gravity, screens, own_reserves)
                if baseline is not None:
                    setup_delta = future - baseline
            # Discount uncertainty on the second turn and keep it below the value of an immediate KO.
            continuation = max(-.65, min(.65, .4 * future)) if future is not None else 0.
            continuations.append((forecast[0] + continuation, forecast, branch, future, setup_delta))
        worst, forecast, reply, future, setup_delta = min(continuations, key=lambda item: item[0])
        average = sum(branch[0][0] * weight for branch, weight in zip(forecasts, reply_weights)) / weight_total
        risks = sorted({failure for forecast_row, _ in forecasts for failure in forecast_row[6]})
        coverage = coverage_pairs.get((row["slot_0"], row["slot_1"]))
        next_weather, next_terrain, _ = forecast[7]
        table.append({"slot_0": row["slot_0"], "slot_1": row["slot_1"], "worst": round(worst, 3), "average": round(average, 3),
                      **({"field_after_worst_reply": {"weather": next_weather, "terrain": next_terrain}}
                         if (next_weather, next_terrain) != (weather, terrain) else {}),
                      **({"switch_projection": _switch_evidence(forecasts, reply_weights, early_kos, enemies)}
                         if reserves else {}),
                      **({"immune_switch_coverage": coverage} if coverage else {}),
                      **({"target_immunity_risks": [{"cause": cause, "slot": slot, "foe": foe}
                                                   for cause, slot, foe in risks]} if risks else {}),
                      **({"next_turn_value": round(future, 3)} if future is not None else {}),
                      **({"next_turn_speed_setup_delta": round(setup_delta, 3)} if setup_delta is not None else {}),
                      "reply_count": len(forecasts), "worst_reply": [
                          {"switch": a["species"]} if a["type"] == "switch" else
                          {"move": a["move_id"], "target": a.get("target_position")} if a["type"] == "move" else {"pass": True}
                          for a in reply], "hp_after_worst_reply": [round(h, 2) for h in forecast[1]]})
    table.sort(key=lambda row: (row["worst"], row["average"]), reverse=True)
    if reserves:
        _prefer_stay_in_ko(table)
    return table
