"""Estimate one opposing reply per active foe using revealed damaging moves."""
from examples.llm.pokemon_learning import BOOST_STAT
from examples.llm.pokemon_lineup import DRAFT_DATA, card_types, species_id
from examples.llm.pokemon_matchups import _pressure, positive_priority, move_facts, stage_multiplier

NATURE_STATS = {
    "atk": ({"adamant", "brave", "lonely", "naughty"}, {"bold", "calm", "modest", "timid"}),
    "def": ({"bold", "impish", "lax", "relaxed"}, {"gentle", "hasty", "lonely", "mild"}),
    "spa": ({"modest", "mild", "quiet", "rash"}, {"adamant", "careful", "impish", "jolly"}),
    "spd": ({"calm", "careful", "gentle", "sassy"}, {"lax", "naive", "naughty", "rash"}),
}


def combatant(active, cards):
    if not active or not active.get("species"):
        return active or {}
    key = species_id(active["species"])
    card = cards.get(key, {})
    result = {**card, **active}
    result["types"] = active.get("types") or card_types(result)
    stats = {}
    level = result.get("level") or 50
    nature = str(card.get("nature") or "").lower()
    for stat, base in DRAFT_DATA["base_combat_stats"].get(key, {}).items():
        iv = (card.get("ivs") or {}).get(stat, 31)
        ev = (card.get("evs") or {}).get(stat, 0)
        value = (2 * base + iv + ev // 4) * level // 100
        if stat == "hp":
            stats[stat] = value + level + 10
        else:
            up, down = NATURE_STATS[stat]
            stats[stat] = (value + 5) * (110 if nature in up else 90 if nature in down else 100) // 100
    result["stats"] = {**stats, **(active.get("stats") or {})}
    return result


def acts_first(speed, priority, enemy_speed, enemy_priority, room):
    if priority != enemy_priority:
        return priority > enemy_priority
    return bool(speed and enemy_speed and (speed < enemy_speed if room else speed > enemy_speed))


def prepare_projection(slots, foes, evidence, cards, own_speeds, foe_speeds, screens, room, gravity, terrain, weather=None):
    # Damage ranges depend on the target on the field after switches. Cache them per target.
    replies = []
    for pos, foe in enumerate(foes, 1):
        if not foe or foe.get("fainted"):
            continue
        names = evidence.get(species_id(foe.get("species", "")), {}).get("attacks", {})
        for name in sorted({species_id(n) for n in names}):
            info = DRAFT_DATA["moves"].get(name)
            if not info or (name == "fakeout" and not foe.get("fresh_entry")):
                continue
            category = info["category"]
            stat = "def" if name == "bodypress" else "atk" if category == "physical" else "spa"
            power = info["power"]
            if name in {"eruption", "waterspout"}:
                power = max(1, int(power * (foe.get("current_hp_fraction") or 1)))
            attack = {"type": "move", "move_id": name, "move_type": info["type"], "category": category, "base_power": power,
                      "damage_stat": stat, "attack_stage_multiplier": stage_multiplier(foe.get("stat_stages", {}).get(stat, 0))}
            if name == "foulplay":
                attack["attack_stage_multiplier"] = 1
            damage = {}
            for i, slot in enumerate(slots):
                for target in [slot.get("active") or {}, *(o for o in slot["options"] if o["type"] == "switch")]:
                    key = (i, target.get("species"))
                    if key in damage or not target.get("species") or target.get("fainted"):
                        continue
                    defender = combatant(target, cards)
                    facts = move_facts(attack, 1, None, [defender], False, (), gravity=gravity, attacker=foe,
                                       terrain=terrain, weather=weather)
                    hits = facts.get("foe_matchups") or [{}]
                    rng = hits[0].get("rough_damage_hp_fraction")
                    if rng:
                        damage[key] = sum(rng) / 2
            replies.append((pos, name, category, info["spread"], damage))

    def evaluate(pair):
        targets = [o if o["type"] == "switch" else slots[i].get("active") or {} for i, o in enumerate(pair)]
        hp = [(t.get("current_hp_fraction", 1) or 0) if t.get("species") and not t.get("fainted") else 0
              for t in targets]
        threatened = [0., 0.]
        possible_early_hits = [[{0.}, {0.}] for _ in range(2)]
        spread_attackers = [i for i, option in enumerate(pair) if option.get("hits_partner")]
        chosen = {}
        sucker_punch_avoided = {}
        moves = [o.get("move_id") for o in pair]
        for pos, name, category, spread, damage in replies:
            enemy_priority = 3 if name == "fakeout" else 2 if name == "extremespeed" else int(positive_priority({"move_id": name}, foes[pos - 1], terrain, gravity))
            enemy_speed = foe_speeds[pos - 1]
            speed = [option.get("speed_on_entry") if option["type"] == "switch" else own_speeds[i]
                     for i, option in enumerate(pair)]
            for i, move in enumerate(moves):
                prankster = species_id(str(targets[i].get("ability") or "")) == "prankster"
                if move == "tailwind" and acts_first(speed[i], int(prankster), enemy_speed, enemy_priority, room):
                    speed = [s * 2 if s else None for s in speed]
            prevented = False
            total = 0.
            screen = "reflect" if category == "physical" else "lightscreen"
            screened = screen in screens or "auroraveil" in screens
            for i, o in enumerate(pair):
                priority = 3 if moves[i] == "fakeout" else 2 if moves[i] == "extremespeed" else int(bool(o.get("has_priority")))
                if moves[i] == screen and species_id(str(targets[i].get("ability") or "")) == "prankster":
                    priority = 1
                if not acts_first(speed[i], priority, enemy_speed, enemy_priority, room):
                    continue
                if moves[i] == screen:
                    screened = True
                for hit in o.get("foe_matchups", ()):
                    if hit.get("position") != pos or o.get("opponent_wide_guard"):
                        continue
                    if moves[i] == "fakeout" and o.get("fresh_entry") and hit.get("can_flinch"):
                        prevented = True
                    if o.get("accuracy") in (None, True, 1, 100):
                        total += (hit.get("rough_damage_hp_fraction") or [0])[0]
            enemy_hp = foes[pos - 1].get("current_hp_fraction")
            early_ko = bool(enemy_hp and total >= enemy_hp)
            prevented |= early_ko
            hit = [0., 0.]
            if not prevented:
                for i, target in enumerate(targets):
                    value = damage.get((i, target.get("species")), 0)
                    if name == "suckerpunch" and value:
                        action = pair[i]
                        attacking = action.get("category", "").lower() in {"physical", "special"}
                        own_priority = 3 if moves[i] == "fakeout" else 2 if moves[i] == "extremespeed" else int(bool(action.get("has_priority")))
                        if not attacking or acts_first(speed[i], own_priority, enemy_speed, enemy_priority, room):
                            sucker_punch_avoided.setdefault(pos, []).append(i)
                            value = 0
                    if spread and all(t.get("species") and not t.get("fainted") for t in targets):
                        value *= 0.75
                    if screened:
                        value *= 2 / 3
                    if moves[i] in {"protect", "detect"} and not (name in DRAFT_DATA["contact_moves"] and
                            species_id(str(foes[pos - 1].get("ability") or "")) == "unseenfist"):
                        value *= 1 - pair[i].get("consecutive_protection_success_at_most", 1)
                    hit[i] = value
                for i in spread_attackers:
                    if acts_first(enemy_speed, enemy_priority, speed[i], int(bool(pair[i].get("has_priority"))), room):
                        possible_early_hits[1 - i][pos - 1].add(hit[1 - i])
                if not spread:
                    preferred = max(range(2), key=lambda i: min(hit[i], hp[i]) + int(0 < hp[i] <= hit[i]))
                    hit[1 - preferred] = 0
            impact = sum(min(h, v) + int(0 < h <= v) for h, v in zip(hp, hit))
            if pos not in chosen or impact > chosen[pos][0]:
                chosen[pos] = (impact, name, hit, early_ko)
        kos = {pos for pos, row in chosen.items() if row[3]}
        for _, _, hit, _ in chosen.values():
            threatened = [a + b for a, b in zip(threatened, hit)]
        # Look for a surviving ally that could be chipped into its partner's KO range.
        before_friendly_spread = [
            max((first + second for first in left for second in right if first + second < health), default=0.)
            for (left, right), health in zip(possible_early_hits, hp)
        ]
        remaining = [round(max(0, h - v - o.get("estimated_recoil_hp_fraction", 0)), 3) for h, v, o in zip(hp, threatened, pair)]
        score = 110 * len(kos)
        followup_kos = set()
        # A new screen can also reduce a surviving foe's next attack.
        for pos, (_, name, hit, _) in chosen.items():
            category = DRAFT_DATA["moves"][name]["category"]
            if ("reflect" if category == "physical" else "lightscreen") in moves and pos not in kos:
                score += 65 * sum(min(h, v) for h, v in zip(remaining, hit))
        for i, own in enumerate(pair):
            pos = own.get("target_position")
            if moves[i] == "suckerpunch" and pos in chosen:
                reply = chosen[pos][1]
                priority = 3 if reply == "fakeout" else 2 if reply == "extremespeed" else int(
                    positive_priority({"move_id": reply}, foes[pos - 1], terrain, gravity))
                if acts_first(foe_speeds[pos - 1], priority, own_speeds[i], 1, room):
                    score -= _pressure(own)
        for i, incoming in enumerate(threatened):
            score -= 130 * min(hp[i], incoming) + 140 * int(0 < hp[i] <= incoming)
            if remaining[i] and moves[i] in BOOST_STAT and slots[i]["stat_stages"].get(BOOST_STAT[moves[i]], 0) < 2:
                if any(o.get("damage_stat") == BOOST_STAT[moves[i]] and o.get("foe_matchups") for o in slots[i]["options"]):
                    score += 35 * min(1, remaining[i])
                    stat = BOOST_STAT[moves[i]]
                    stage = slots[i]["stat_stages"].get(stat, 0)
                    gain = 2 if moves[i] in {"swordsdance", "nastyplot", "irondefense"} else 1
                    ratio = stage_multiplier(min(6, stage + gain)) / stage_multiplier(stage)
                    for attack in slots[i]["options"]:
                        if attack.get("damage_stat") != stat:
                            continue
                        for target in attack.get("foe_matchups", ()):
                            damage = target.get("rough_damage_hp_fraction")
                            health = target.get("hp_fraction")
                            if damage and health and damage[0] < health <= damage[0] * ratio:
                                if target["position"] not in kos:
                                    followup_kos.add(target["position"])
            if pair[i]["type"] == "switch" and remaining[i] > 0:
                drop = slots[i]["stat_stages"].get(slots[i]["main_attack_stat"], 0)
                score += 22 * min(3, max(0, -drop)) * min(1, remaining[i])
        score += 50 * len(followup_kos)
        return {"score": round(score, 1), "sucker_punch_avoided_slots": sucker_punch_avoided,
                "estimated_recoil_hp_fraction": [round(o.get("estimated_recoil_hp_fraction", 0), 4) for o in pair], "new_boosted_ko_targets": sorted(followup_kos), "estimated_remaining_hp": remaining, "early_ko_targets": sorted(kos),
                **({"damage_before_friendly_spread": before_friendly_spread} if any(before_friendly_spread) else {}),
                "opposing_replies": {p: row[1] for p, row in chosen.items()}}
    idle = evaluate(({"type": "pass"}, {"type": "pass"}))["score"]

    comparisons = {}

    def compare(pair):
        key = tuple(option["id"] for option in pair)
        if key not in comparisons:
            result = evaluate(pair)
            result["score"] = round(result["score"] - idle, 1)
            comparisons[key] = result
        return comparisons[key]
    return compare if any(row[-1] for row in replies) else None
