"""Attribute observed damage and recoil to the selected single-target move."""
from collections import defaultdict


def _position(ident):
    return ident.partition(":")[0]


def _hp(condition):
    value = condition.split()[0] if condition.split() else ""
    if value == "0":
        return 0.
    try:
        current, maximum = map(float, value.split("/"))
        return current / maximum if maximum > 0 else None
    except ValueError:
        return None


def hp_band(hp):
    return "low" if hp <= .33 else "mid" if hp <= .67 else "high"


def attach_turn_outcomes(decisions, seat, terminal_events=()):
    if seat not in (0, 1):
        return
    events = {}
    turns = {}
    for decision in decisions:
        if decision.get("phase") != "moving":
            continue
        turn = decision.get("turn")
        if turn not in turns or any(a.get("type") == "move"
                                    for a in decision.get("action", {}).values() if isinstance(a, dict)):
            turns[turn] = decision
    # Replacement requests can repeat a turn. Keep the longest observed event sequence.
    streams = [d.get("comparison", {}).get("recent_events", ()) for d in decisions]
    for stream in [*streams, terminal_events]:
        grouped = defaultdict(list)
        turn = None
        for line in stream or ():
            if not isinstance(line, str):
                continue
            parts = line.split("|")
            if len(parts) < 3:
                continue
            if parts[1] == "turn":
                turn = int(parts[2]) if parts[2].isdigit() else None
            elif turn is not None:
                grouped[turn].append(parts)
        for turn, lines in grouped.items():
            if len(lines) > len(events.get(turn, ())):
                events[turn] = lines
    for turn, decision in turns.items():
        board = decision.get("comparison", {}).get("observed_board")
        if not board or len(board) != 2:
            continue
        own, foe = f"p{seat+1}", f"p{2-seat}"
        hp = {}
        for side, team in zip((own, foe), board):
            for letter, mon in zip("ab", team):
                if mon and isinstance(mon.get("hp"), (float, int)):
                    hp[side + letter] = mon["hp"]
        changed = set()
        outcomes = {}
        errors = set()
        active = None
        own_move = None
        for e in events.get(turn, ()):
            kind, pos = e[1], _position(e[2])
            if kind in {"switch", "drag", "replace"}:
                changed.add(pos)
                active = None
                hp.pop(pos, None)
            elif kind == "move":
                active = None
                own_move = pos if pos.startswith(own) else None
                if len(e) < 5 or pos not in (own+"a", own+"b") or pos in changed:
                    continue
                slot = "slot_" + str("ab".index(pos[-1]))
                expected = decision.get("move_predictions", {}).get(slot)
                if not expected:
                    continue
                target = foe + "ab"[expected["target"]-1]
                if (target in changed or target != _position(e[4]) or
                        "".join(c for c in e[3].lower() if c.isalnum()) != expected["move"]):
                    continue
                active = (pos, target, slot)
            elif kind in {"-activate", "-block"} and own_move and len(e) >= 4 and pos.startswith(foe):
                effect = e[3].lower()
                if effect == "move: protect":
                    errors.add("attack_blocked_by_protect")
                elif effect == "move: wide guard":
                    errors.add("attacked_into_wide_guard")
                elif effect in {"ability: armor tail", "move: psychic terrain", "ability: dazzling", "ability: queenly majesty"}:
                    errors.add("bad_priority_into_block")
            elif kind in {"-damage", "-heal", "-sethp"} and len(e) >= 4:
                before, after = hp.get(pos), _hp(e[3])
                if after is not None:
                    hp[pos] = after
                if active and kind == "-damage" and before is not None and after is not None:
                    actor, target, slot = active
                    sources = [s for s in e[4:] if s.startswith("[from]")]
                    if (pos == target and not sources) or (pos == actor and "[from] recoil" in [s.lower() for s in sources]):
                        record = outcomes.setdefault(slot, {"damage": 0., "recoil": 0., "ko": False})
                        field = "damage" if pos == target else "recoil"
                        record[field] += max(0., before - after)
                        if pos == target and after == 0:
                            record["ko"] = True
            elif active and kind in {"-miss", "-immune", "-fail"}:
                actor, target, slot = active
                if (kind == "-immune" and pos == target or kind == "-fail" and pos == actor
                        or kind == "-miss" and pos == actor and len(e) > 3 and _position(e[3]) == target):
                    outcomes.setdefault(slot, {"damage": 0., "recoil": 0., "ko": False})
                active = None
            elif kind in {"upkeep", "-weather", "-status", "cant"}:
                active = None
        if outcomes:
            decision["turn_outcomes"] = outcomes
            if any(o["recoil"] > 0 and decision["move_predictions"][slot]["safer_ko_moves"]
                   for slot, o in outcomes.items()):
                errors.add("recoil_with_estimated_recoil_free_ko")
        if errors:
            decision["error_tags"] = sorted(errors)
