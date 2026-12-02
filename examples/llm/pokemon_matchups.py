"""Small, deterministic battle facts for the Pokémon prompt."""

from itertools import product

from examples.llm.pokemon_items import offensive_item_multiplier
from examples.llm.pokemon_learning import BOOST_STAT, battle_feature, risky_move_plan

# Attack type -> super-effective, resisted, and immune defending types.
TYPE_MATCHUPS = {
    "normal": ("", "rock steel", "ghost"),
    "fire": ("grass ice bug steel", "fire water rock dragon", ""),
    "water": ("fire ground rock", "water grass dragon", ""),
    "electric": ("water flying", "electric grass dragon", "ground"),
    "grass": ("water ground rock", "fire grass poison flying bug dragon steel", ""),
    "ice": ("grass ground flying dragon", "fire water ice steel", ""),
    "fighting": ("normal ice rock dark steel", "poison flying psychic bug fairy", "ghost"),
    "poison": ("grass fairy", "poison ground rock ghost", "steel"),
    "ground": ("fire electric poison rock steel", "grass bug", "flying"),
    "flying": ("grass fighting bug", "electric rock steel", ""),
    "psychic": ("fighting poison", "psychic steel", "dark"),
    "bug": ("grass psychic dark", "fire fighting poison flying ghost steel fairy", ""),
    "rock": ("fire ice flying bug", "fighting ground steel", ""),
    "ghost": ("psychic ghost", "dark", "normal"),
    "dragon": ("dragon", "steel", "fairy"),
    "dark": ("psychic ghost", "fighting dark fairy", ""),
    "steel": ("ice rock fairy", "fire water electric steel", ""),
    "fairy": ("fighting dragon dark", "fire poison steel", ""),
}
RECOIL = {**dict.fromkeys(("woodhammer", "flareblitz", "wavecrash", "bravebird", "doubleedge", "volttackle"), 1 / 3),
          "headsmash": 0.5, "wildcharge": 0.25, "takedown": 0.25}
WEATHER_SPEED = {"swiftswim": "rain", "chlorophyll": "sun", "sandrush": "sandstorm", "slushrush": "snow"}
PUNCH_MOVES = {"bulletpunch", "drainpunch", "firepunch", "icepunch", "thunderpunch", "machpunch",
               "surgingstrikes", "focuspunch", "poweruppunch", "shadowpunch"}

ALLY_SPREAD = {
    "earthquake", "discharge", "surf", "bulldoze", "sludgewave", "explosion",
    "selfdestruct", "petalblizzard", "boomburst", "lavaplume", "brutalswing",
    "mistyexplosion", "paraboliccharge",
}
FOE_SPREAD = {
    "rockslide", "heatwave", "dazzlinggleam", "makeitrain", "icywind", "electroweb",
    "snarl", "hypervoice", "muddywater", "waterspout", "eruption", "blizzard", "bleakwindstorm",
}
SPECIAL_TYPE_RULES = {"freezedry", "flyingpress", "thousandarrows"}
TERRAINS = {"grassyterrain", "psychicterrain", "electricterrain", "mistyterrain"}
PHYSICAL_DEFENSE_SPECIAL_MOVES = {"psyshock", "psystrike", "secretsword"}
POSITIVE_PRIORITY = {
    "fakeout", "extremespeed", "aquajet", "bulletpunch", "iceshard", "machpunch",
    "quickattack", "shadowsneak", "suckerpunch", "vacuumwave", "accelerock", "watershuriken",
}
EXPOSURE_MOVES = {
    "glaiverush": "Incoming attacks cannot miss and deal double damage until the user acts again.",
    "gigaimpact": "The user must recharge on its next turn.",
    "hyperbeam": "The user must recharge on its next turn.",
    "rockwrecker": "The user must recharge on its next turn.",
}
SLEEP_MOVES = {"spore", "sleeppowder", "hypnosis", "yawn"}
STATUS_MOVES = SLEEP_MOVES | {"thunderwave", "willowisp", "toxic", "stunspore"}


def _id(name):
    return "".join(char for char in name.lower() if char.isalnum())


def recent_immunities(protocol_log, current_turn):
    """Return move/species pairs explicitly marked immune on the last turn."""
    if not isinstance(protocol_log, list) or type(current_turn) is not int or current_turn < 2:
        return set()
    move = None
    turn = None
    seen = set()
    for line in protocol_log:
        if not isinstance(line, str):
            continue
        parts = line.split("|")
        event = parts[1] if len(parts) > 1 else ""
        if event == "turn" and len(parts) > 2 and parts[2].isdigit():
            turn = int(parts[2])
            move = None
        if event in {"switch", "drag", "-enditem", "-endability", "-ability", "-terastallize"} and len(parts) > 2:
            species = _id(parts[2].partition(":")[2])
            seen = {pair for pair in seen if pair[1] != species}
        elif turn == current_turn - 1 and event == "move" and len(parts) > 3:
            move = _id(parts[3])
        elif turn == current_turn - 1 and event == "-immune" and move and len(parts) > 2:
            species = _id(parts[2].partition(":")[2])
            if species:
                seen.add((move, species))
    return seen if turn == current_turn else set()


def type_multiplier(move_type, pokemon, *, gravity=False):
    """Return the chart multiplier for known current types, excluding abilities."""
    types = pokemon.get("types")
    if pokemon.get("is_terastallized"):
        types = [pokemon.get("tera_type")]
    if move_type not in TYPE_MATCHUPS or not isinstance(types, (list, tuple)) or not types:
        return None
    strong, weak, immune = (group.split() for group in TYPE_MATCHUPS[move_type])
    value = 1
    if any(not isinstance(element, str) for element in types):
        return None
    for element in {element.lower() for element in types}:
        if element not in TYPE_MATCHUPS:
            return None
        if element in immune and not (gravity and move_type == "ground" and element == "flying"):
            value = 0
        elif element in strong:
            value *= 2
        elif element in weak:
            value *= 0.5
    return value


def stab_multiplier(move_type, attacker):
    """Return the same-type damage modifier supported by the revealed typing."""
    if move_type not in TYPE_MATCHUPS:
        return 1
    tera = attacker.get("is_terastallized")
    tera_type = str(attacker.get("tera_type") or "").lower() if tera else None
    types = attacker.get("types")
    if tera:
        # A terastallized observation may show only its new defensive type.
        types = attacker.get("original_types") or attacker.get("base_types")
    matches_original = isinstance(types, (list, tuple)) and any(
        isinstance(element, str) and element.lower() == move_type for element in types
    )
    adaptability = _id(str(attacker.get("ability") or "")) == "adaptability"
    if move_type == tera_type:
        if matches_original:
            return 2.25 if adaptability else 2
        return 2 if adaptability else 1.5
    if matches_original:
        return 2 if adaptability and not tera else 1.5
    return 1


def ally_hit_multiplier(move, move_type, ally, *, gravity=False, attacker=None):
    """Estimate a spread move's type matchup with its ally."""
    ability = _id(str(ally.get("ability") or ""))
    item = _id(str(ally.get("item") or ""))
    attacker_ability = _id(str((attacker or {}).get("ability") or ""))
    grounded = gravity or item == "ironball" or ally.get("grounded") is True
    if move_type == "ground" and not grounded and item == "airballoon":
        return 0
    if attacker_ability not in {"moldbreaker", "teravolt", "turboblaze"}:
        if ability == "levitate" and move_type == "ground" and not grounded:
            return 0
        if ability == "soundproof" and move == "boomburst":
            return 0
        if ability in {"voltabsorb", "motordrive", "lightningrod"} and move_type == "electric":
            return 0
        if ability in {"waterabsorb", "stormdrain", "dryskin"} and move_type == "water":
            return 0
        if ability == "flashfire" and move_type == "fire":
            return 0
    return type_multiplier(move_type, ally, gravity=grounded)


def grounded(pokemon, gravity=False):
    item = _id(str(pokemon.get("item") or ""))
    ability = _id(str(pokemon.get("ability") or ""))
    if gravity or item == "ironball":
        return True
    if type(pokemon.get("grounded")) is bool:
        return pokemon["grounded"]
    types = [pokemon.get("tera_type")] if pokemon.get("is_terastallized") else pokemon.get("types")
    if item == "airballoon" or ability == "levitate":
        return False
    if isinstance(types, (list, tuple)) and types and all(isinstance(t, str) for t in types):
        return "flying" not in {t.lower() for t in types}
    return None


def positive_priority(option, attacker, terrain, gravity=False):
    priority = option.get("priority")
    if option.get("move_id") == "grassyglide":
        return terrain == "grassyterrain" and grounded(attacker, gravity) is True
    if (str(option.get("move_type") or "").lower() == "flying"
            and _id(str(attacker.get("ability") or "")) == "galewings"
            and attacker.get("current_hp_fraction") == 1):
        return True
    return priority > 0 if type(priority) is int else option.get("move_id") in POSITIVE_PRIORITY


def priority_blocked(option, target, foes, terrain, gravity, attacker=None):
    if not positive_priority(option, attacker or {}, terrain, gravity):
        return False
    abilities = {"armortail", "queenlymajesty", "dazzling"}
    return (terrain == "psychicterrain" and grounded(target, gravity) is True) or any(
        isinstance(foe, dict) and not foe.get("fainted")
        and _id(str(foe.get("ability") or "")) in abilities for foe in foes
    )


def _shown_speed(pokemon):
    stats = pokemon.get("stats")
    speed = pokemon.get("speed")
    if not isinstance(speed, (float, int)) and isinstance(stats, dict):
        speed = stats.get("spe")
    return speed if isinstance(speed, (float, int)) and speed > 0 else None


def status_blocked(move, target, foes, terrain, gravity, attacker):
    """Reject a known failed status attempt using revealed facts."""
    sleep = move in SLEEP_MOVES
    ability = _id(str(target.get("ability") or ""))
    item = _id(str(target.get("item") or ""))
    status = _id(str(target.get("status") or target.get("status_condition") or ""))
    types = [target.get("tera_type")] if target.get("is_terastallized") else target.get("types")
    if isinstance(types, str):
        types = [types]
    types = {_id(element) for element in types or () if isinstance(element, str)}
    if move in {"taunt", "encore"}:
        return (target.get("fainted") or item == "mentalherb" or ability in {"goodasgold", "magicbounce"}
                or (move == "taunt" and ability in {"oblivious", "aromaveil"})
                or any(isinstance(foe, dict) and not foe.get("fainted")
                       and _id(str(foe.get("ability") or "")) == "aromaveil" for foe in foes)
                or (_id(str(attacker.get("ability") or "")) == "prankster" and (
                    "dark" in types or priority_blocked({"priority": 1}, target, foes, terrain, gravity, attacker))))
    if target.get("fainted") or status not in {"", "none", "healthy", "nostatus"}:
        return True
    if grounded(target, gravity) is True and (terrain == "mistyterrain" or (terrain == "electricterrain" and sleep)):
        return True
    if move in {"spore", "sleeppowder", "stunspore"} and ("grass" in types or item == "safetygoggles"):
        return True
    if move == "thunderwave" and types & {"ground", "electric"}:
        return True
    if move == "stunspore" and "electric" in types:
        return True
    if move == "willowisp" and "fire" in types:
        return True
    if move == "toxic" and types & {"poison", "steel"} and _id(str(attacker.get("ability") or "")) != "corrosion":
        return True
    attacker_ability = _id(str(attacker.get("ability") or ""))
    if attacker_ability == "prankster" and (
        "dark" in types or priority_blocked({"priority": 1}, target, foes, terrain, gravity, attacker)
    ):
        return True
    if attacker_ability not in {"moldbreaker", "teravolt", "turboblaze"}:
        if ability in {"goodasgold", "magicbounce", "purifyingsalt", "comatose"}:
            return True
        if ability == "overcoat" and move in {"spore", "sleeppowder", "stunspore"}:
            return True
        if sleep and (ability in {"insomnia", "vitalspirit"} or any(
            isinstance(foe, dict) and not foe.get("fainted")
            and _id(str(foe.get("ability") or "")) == "sweetveil" for foe in foes
        )):
            return True
    return False


def status_target_facts(target, attacker, attack_category):
    own_speed = _shown_speed(attacker)
    foe_speed = _shown_speed(target)
    return {
        "hp_fraction": target.get("current_hp_fraction"),
        "shown_faster": own_speed is not None and foe_speed is not None and foe_speed > own_speed,
        "attack_category": attack_category,
    }


def contact_hp_fraction(move, attacker, defender):
    ability = _id(str(attacker.get("ability") or ""))
    item = _id(str(attacker.get("item") or ""))
    if (ability in {"magicguard", "longreach"} or item == "protectivepads"
            or (item == "punchingglove" and move in PUNCH_MOVES)):
        return 0.
    return ((1 / 6 if _id(str(defender.get("item") or "")) == "rockyhelmet" else 0.)
            + (1 / 8 if _id(str(defender.get("ability") or "")) in {"roughskin", "ironbarbs"} else 0.))


def move_facts(option, target_id, partner, foes, wide_guard, immunities=(), *, gravity=False, attacker=None,
               terrain=None, weather=None):
    """Describe visible matchup facts without estimating unobserved stats."""
    move = option.get("move_id")
    move_type = str(option.get("move_type") or "").lower()
    if option.get("type") != "move" or str(option.get("category") or "").lower() not in {"physical", "special"}:
        return {}
    hits_ally = move in ALLY_SPREAD or option.get("target_type") == "allAdjacent"
    spread = hits_ally or move in FOE_SPREAD or option.get("target_type") == "allAdjacentFoes" or (
        move == "expandingforce" and terrain == "psychicterrain" and grounded(attacker or {}, gravity) is True
    )
    attacker = attacker or {}
    if move == "hypervoice" and _id(str(attacker.get("ability") or "")) == "pixilate":
        move_type = "fairy"
        option = {**option, "base_power": option.get("base_power", 90) * 1.2}
    item = _id(str(attacker.get("item") or ""))
    item_multiplier = offensive_item_multiplier(item, move_type, option.get("damage_stat"))
    facts = {"item_damage_multiplier": item_multiplier} if item_multiplier != 1 else {}
    if move in {"eruption", "waterspout"} and isinstance(attacker.get("current_hp_fraction"), (int, float)):
        power = max(1, int(150 * attacker["current_hp_fraction"]))
        option = {**option, "base_power": power}
        facts["base_power"] = power
    if move == "surgingstrikes":
        option = {**option, "base_power": 112.5, "attack_stage_multiplier": max(1, option.get("attack_stage_multiplier", 1))}
        facts["base_power"] = 112.5
    stab = stab_multiplier(move_type, attacker or {})
    if stab != 1:
        facts["stab_multiplier"] = stab
    weather_power = 1.
    if weather in {"rain", "sun"} and move_type in {"fire", "water"}:
        weather_power = 1.5 if (weather, move_type) in {("rain", "water"), ("sun", "fire")} else .5
        facts["weather_damage_multiplier"] = weather_power
    if hits_ally:
        facts["hits_partner"] = True
        if partner and not partner.get("fainted"):
            multiplier = ally_hit_multiplier(move, move_type, partner, gravity=gravity, attacker=attacker)
            if multiplier is not None:
                facts["partner_type_multiplier"] = multiplier
        facts["friendly_fire"] = "Check the ally on the field after switches, or pair with reliable Protect."
    if spread and wide_guard:
        facts["opponent_wide_guard"] = "Currently shown. Normally blocks this move against foes."
    if move_type not in TYPE_MATCHUPS or move in SPECIAL_TYPE_RULES:
        return facts

    targets = enumerate(foes, 1) if spread else (
        [(target_id, foes[target_id - 1])] if target_id in (1, 2) and len(foes) >= target_id else []
    )
    matchups = []
    for position, target in targets:
        if not isinstance(target, dict) or target.get("fainted"):
            continue
        matchup = {
            "position": position,
            "species": target.get("species"),
            "hp_fraction": target.get("current_hp_fraction"),
            "has_protect": any(_id(m) == "protect" for m in target.get("moves", ()) if isinstance(m, str)),
            "type_multiplier": ally_hit_multiplier(move, move_type, target, gravity=gravity, attacker=attacker),
        }
        target_grounded = grounded(target, gravity) is True
        user_grounded = grounded(attacker or {}, gravity) is True
        terrain_multiplier = 1
        if user_grounded and (terrain, move_type) in {
            ("grassyterrain", "grass"), ("electricterrain", "electric"), ("psychicterrain", "psychic"),
        }:
            terrain_multiplier = 1.3
        if user_grounded and terrain == "psychicterrain" and move == "expandingforce":
            terrain_multiplier *= 1.5
        if target_grounded and (
            (terrain == "grassyterrain" and move in {"earthquake", "bulldoze", "magnitude"})
            or (terrain == "mistyterrain" and move_type == "dragon")
        ):
            terrain_multiplier *= 0.5
        if terrain_multiplier != 1:
            matchup["terrain_multiplier"] = terrain_multiplier
        if positive_priority(option, attacker or {}, terrain, gravity):
            own_speed = _shown_speed(attacker or {})
            foe_speed = _shown_speed(target)
            if own_speed is not None and foe_speed is not None and foe_speed != own_speed:
                matchup["priority_bypasses_shown_speed"] = foe_speed > own_speed
        if priority_blocked(option, target, foes, terrain, gravity, attacker):
            matchup["type_multiplier"] = 0
            matchup["blocked_priority"] = True
        if move == "fakeout":
            matchup["can_flinch"] = (
                _id(str(target.get("ability") or "")) not in {"innerfocus", "shielddust"}
                and _id(str(target.get("item") or "")) != "covertcloak"
                and bool(matchup.get("type_multiplier"))
            )
        defense_stat = "def" if option["category"].lower() == "physical" or move in PHYSICAL_DEFENSE_SPECIAL_MOVES else "spd"
        target_stages = target.get("stat_stages", {})
        stage = target_stages.get(defense_stat, 0)
        if move == "surgingstrikes":
            stage = min(0, stage)
        if stage:
            matchup["defense_stage_multiplier"] = stage_multiplier(stage)
        types = (target.get("tera_type"),) if target.get("is_terastallized") else target.get("types") or ()
        if ((weather, defense_stat) == ("sandstorm", "spd") and any(_id(t) == "rock" for t in types if isinstance(t, str))
                or (weather, defense_stat) == ("snow", "def") and any(_id(t) == "ice" for t in types if isinstance(t, str))):
            matchup["weather_defense_multiplier"] = 1.5
        if move == "foulplay":
            matchup["borrowed_attack_multiplier"] = stage_multiplier(target_stages.get("atk", 0))
        if defense_stat == "def" and _id(str(target.get("ability") or "")) == "stamina":
            matchup["raises_foe_defense"] = True
        if defense_stat == "spd" and target_stages.get("def", 0) >= 2:
            matchup["boosted_defense_threat"] = True
        if not (gravity and move_type == "ground") and (move, _id(target.get("species") or "")) in immunities:
            matchup.pop("type_multiplier")
            matchup["last_turn"] = "Immune to this move. Prefer another move or target."
        damage_option = {**option, "stab_multiplier": stab, "move_type": move_type,
                         "item_damage_multiplier": item_multiplier, "weather_damage_multiplier": weather_power}
        spread_damage = spread and sum(isinstance(foe, dict) and not foe.get("fainted") for foe in foes) > 1
        hp_range = estimated_damage_range(damage_option, matchup, attacker or {}, target, spread=spread_damage)
        if hp_range is not None:
            matchup["rough_damage_hp_fraction"] = hp_range
            health = matchup.get("hp_fraction")
            if health and hp_range[0] >= health:
                matchup["ko_estimate"] = "KO on every modeled damage roll if the move hits"
            elif health and hp_range[1] >= health:
                matchup["ko_estimate"] = "KO on some modeled damage rolls if the move hits"
            elif health and 2 * hp_range[0] >= health:
                matchup["ko_estimate"] = "Two hits reach current HP before recovery"
            if health and hp_range[1] < health:
                matchup["survives_with_at_least_hp_fraction"] = round(health - hp_range[1], 3)
            hp = matchup.get("hp_fraction")
            if move in RECOIL and _id(str((attacker or {}).get("ability") or "")) not in {"rockhead", "magicguard"}:
                attacker_hp = attacker.get("max_hp") or (attacker.get("stats") or {}).get("hp")
                target_hp = target.get("max_hp") or (target.get("stats") or {}).get("hp")
                if attacker_hp and target_hp and hp is not None and hp_range[1] > 0:
                    dealt = min(hp, sum(hp_range) / 2) * target_hp
                    facts["estimated_recoil_hp_fraction"] = max(1, round(dealt * RECOIL[move])) / attacker_hp
            if option.get("attack_stage_multiplier", 1) < 1 and type(hp) in (int, float) and hp_range[1] < hp:
                unlowered = estimated_damage_range({**damage_option, "attack_stage_multiplier": 1}, matchup,
                                                   attacker or {}, target, spread=spread_damage)
                if unlowered is not None and unlowered[0] >= hp:
                    matchup["drop_costs_ko"] = True
        matchups.append({key: value for key, value in matchup.items() if value is not None})
    if matchups:
        facts["foe_matchups"] = matchups
        if move == "grassyglide" and any(t.get("ko_estimate", "").startswith("KO on every") for t in matchups):
            facts["finisher"] = "Estimated KO without recoil"
    return facts


def stage_multiplier(stage):
    return (2 + max(0, stage)) / (2 - min(0, stage))


def estimated_damage_range(option, target, attacker, defender, *, spread=False):
    """Rough HP fraction range when the server reveals both combat stats."""
    move = option.get("move_id")
    if move in {"ruination", "superfang", "naturesmadness", "seismictoss", "nightshade"}:
        return None
    if move in SPECIAL_TYPE_RULES or "last_turn" in target:
        return None
    attacker_stats = attacker.get("stats")
    defender_stats = defender.get("stats")
    attack_stat = option.get("damage_stat")
    defense_stat = "def" if option.get("category", "").lower() == "physical" or move in PHYSICAL_DEFENSE_SPECIAL_MOVES else "spd"
    attack_source = defender_stats if move == "foulplay" else attacker_stats
    if not isinstance(attack_source, dict) or not isinstance(defender_stats, dict):
        return None
    attack = attack_source.get("atk" if move == "foulplay" else attack_stat)
    defense = defender_stats.get(defense_stat)
    max_hp = defender.get("max_hp") or defender_stats.get("hp")
    power = option.get("base_power")
    level = attacker.get("level", 50)
    effectiveness = target.get("type_multiplier")
    values = (attack, defense, max_hp, power, level)
    if not all(type(value) in (int, float) and value > 0 for value in values):
        return None
    if effectiveness is None:
        return None
    attack *= option.get("attack_stage_multiplier", 1) * target.get("borrowed_attack_multiplier", 1)
    defense *= target.get("defense_stage_multiplier", 1) * target.get("weather_defense_multiplier", 1)
    item = _id(str(defender.get("item") or ""))
    if (item == "assaultvest" and defense_stat == "spd") or (item == "eviolite" and _id(str(defender.get("species") or "")) == "porygon2"):
        defense *= 1.5
    damage = ((2 * level / 5 + 2) * power * attack / defense / 50 + 2)
    damage *= effectiveness * option.get("stab_multiplier", 1) * target.get("terrain_multiplier", 1)
    if spread:
        damage *= 0.75
    damage *= option.get("item_damage_multiplier", 1) * option.get("weather_damage_multiplier", 1)
    if item == "chopleberry" and option.get("move_type") == "fighting" and effectiveness > 1:
        damage *= .5
    if item == "focussash" and defender.get("current_hp_fraction") == 1 and move not in {"surgingstrikes", "iciclespear", "scaleshot"}:
        damage = min(damage, max_hp - 1)
    return [round(0.85 * damage / max_hp, 3), round(damage / max_hp, 3)]


def _pressure(option):
    power = option.get("base_power")
    matchups = option.get("foe_matchups", ())
    if not isinstance(power, (float, int)) or power <= 0 or not matchups:
        return 0
    if option.get("opponent_wide_guard"):
        return 0
    accuracy = option.get("accuracy")
    hit_chance = 1
    if type(accuracy) in (float, int):
        if 0 <= accuracy <= 1:
            hit_chance = accuracy
        elif 1 < accuracy <= 100:
            hit_chance = accuracy / 100
    spread_factor = 0.75 if len(matchups) > 1 else 1
    score = power * option.get("item_damage_multiplier", 1) * option.get("weather_damage_multiplier", 1) * hit_chance * spread_factor * option.get("stab_multiplier", 1) * option.get("attack_stage_multiplier", 1) * sum(
        target.get("type_multiplier", 0) * target.get("terrain_multiplier", 1)
        * target.get("borrowed_attack_multiplier", 1)
        * (0.85 if target.get("raises_foe_defense") and (target.get("hp_fraction") or 1) >= 0.4 else 1)
        * (1.25 if target.get("boosted_defense_threat") else 1)
        / (target.get("defense_stage_multiplier", 1) * target.get("weather_defense_multiplier", 1)) for target in matchups
    )
    if option.get("usual_self_drops") and option.get("attack_stage_multiplier", 1) < 1:
        score *= 0.85
    if any(target.get("drop_costs_ko") for target in matchups):
        score *= 0.75
    return score


def _scored_options(slot):
    scored = [(option, _pressure(option)) for option in slot["options"]]
    reliable = {}
    for option, score in scored:
        hits = option.get("foe_matchups") or []
        if len(hits) != 1 or option.get("opponent_wide_guard") or option.get("move_id") == "suckerpunch":
            continue
        hit = hits[0]
        hp = hit.get("hp_fraction")
        if hp and (hit.get("rough_damage_hp_fraction") or [0])[0] >= hp:
            reliable[option["id"]] = hit["position"]
    adjusted = []
    for option, score in scored:
        recoil = option.get("estimated_recoil_hp_fraction", 0)
        if recoil:
            if option["id"] in reliable:
                # Extra power has no benefit when a reliable recoil-free move already finishes this target.
                for other, other_score in scored:
                    if (reliable.get(other["id"]) == reliable[option["id"]]
                            and not other.get("estimated_recoil_hp_fraction")
                            and other.get("accuracy") in (None, True, 1, 100)
                            and not other.get("risk_after_move") and not other.get("usual_self_drops")
                            and (not option.get("has_priority") or other.get("has_priority"))):
                        score = min(score, other_score)
            score -= 130 * recoil
            if recoil >= ((slot.get("active") or {}).get("current_hp_fraction") or 1):
                score -= 70
        adjusted.append((option, score))
    return adjusted


def friendly_fire_cost(option, ally_action, ally, attacker, gravity, terrain=None):
    if not option.get("hits_partner"):
        return 0
    if ally_action.get("move_id") in {"protect", "detect", "kingsshield", "spikyshield",
                                     "banefulbunker", "obstruct", "silktrap", "burningbulwark"}:
        if "consecutive_protection_success_at_most" not in ally_action:
            return 0
    if ally_action["type"] == "switch":
        ally = ally_action
        multiplier = ally_hit_multiplier(option["move_id"], str(option.get("move_type") or "").lower(),
                                         ally_action, gravity=gravity, attacker=attacker)
    elif not ally or ally.get("fainted"):
        return 0
    else:
        multiplier = option.get("partner_type_multiplier")
    power = option.get("base_power")
    power = power if isinstance(power, (int, float)) and power > 0 else 80
    if terrain == "grassyterrain" and option.get("move_id") in {"earthquake", "bulldoze", "magnitude"}:
        if grounded(ally, gravity) is True:
            power *= 0.5
    # Unknown coverage is treated like a neutral hit, never like an immunity.
    return power * option.get("stab_multiplier", 1) * (1 if multiplier is None else multiplier) * 1.5


def _support_value(option, ally_score):
    if ally_score <= 0:
        return 0
    move = option.get("move_id")
    if move == "helpinghand":
        return 0.5 * ally_score
    if move == "fakeout" and any(target.get("can_flinch") and target.get("type_multiplier")
                                for target in option.get("foe_matchups", ())):
        bonus = 0.25 * ally_score + 20
        if option.get("fresh_entry"):
            bonus += 20
        if option.get("fake_out_spread_threat"):
            bonus += 75
        return bonus
    return 0


def estimated_speed(active, card, base_speed, stages, tailwind, weather=None):
    return speed_estimate(active, card, base_speed, stages, tailwind, weather).get("speed")


def speed_estimate(active, card, base_speed, stages, tailwind, weather=None):
    if not active or active.get("fainted"):
        return {}
    speed = _shown_speed(active)
    source = "live_stat"
    bounds = ()
    if speed is None:
        live_base = active.get("base_stats") or card.get("base_stats")
        if isinstance(live_base, dict) and live_base.get("spe"):
            base_speed = live_base["spe"]
        if type(base_speed) is not int or base_speed <= 0:
            return {}
        level = active.get("level") or card.get("level") or 50
        ivs, evs = (active.get(key) if isinstance(active.get(key), dict) else card.get(key) for key in ("ivs", "evs"))
        iv = ivs.get("spe", 31) if isinstance(ivs, dict) else None
        ev = evs.get("spe", 0) if isinstance(evs, dict) else None
        nature = str(active.get("nature") or card.get("nature") or "").lower()
        nature_mod = (110 if nature in {"jolly", "timid", "hasty", "naive"}
                      else 90 if nature in {"brave", "quiet", "relaxed", "sassy"} else 100)

        def stat(speed_iv, speed_ev, modifier):
            return (((2 * base_speed + speed_iv + speed_ev // 4) * level // 100) + 5) * modifier // 100

        speed = stat(iv if iv is not None else 31, ev if ev is not None else 0, nature_mod)
        source = "verified_build"
        if iv is None or ev is None or not nature:
            source = "base_speed_estimate"
            bounds = (
                stat(iv if iv is not None else 0, ev if ev is not None else 0, nature_mod if nature else 90),
                stat(iv if iv is not None else 31, ev if ev is not None else 252, nature_mod if nature else 110),
            )
    ability = _id(str(active.get("ability", card.get("ability")) or ""))
    doubled = bool(weather and WEATHER_SPEED.get(ability) == weather)
    scarf = _id(str(active.get("item", card.get("item")) or "")) == "choicescarf"
    paralyzed = _id(str(active.get("status") or "")) in {"par", "paralyzed"}

    def modified(value):
        value = int(value * stage_multiplier(stages.get("spe", 0)))
        if doubled:
            value *= 2
        if active.get("speed_boosted_by_paradox"):
            value = int(value * 1.5)
        if paralyzed:
            value //= 2
        if scarf:
            value = int(value * 1.5)
        return max(1, value * (2 if tailwind else 1))

    return {"speed": modified(speed), "source": source,
            **({"range_with_known_modifiers": [modified(value) for value in bounds]} if bounds else {})}


def speed_control_value(allies, foes, trick_room, move):
    changes = speed_control_changes([{"speed": speed} for speed in allies], [{"speed": speed} for speed in foes],
                                    trick_room, move)
    return min(135, 65 * max(0, changes["gains"] - changes["losses"]))


def speed_control_changes(allies, foes, trick_room, move):
    """Count same-priority matchups that improve or worsen under this setup."""
    changes = {"gains": 0, "losses": 0, "uncertain_pairs": 0, "compared_pairs": 0}
    after_room = not trick_room if move == "trickroom" else trick_room
    boost = 2 if move == "tailwind" else 1

    def order(own, enemy, room):
        return ((own > enemy) - (own < enemy)) * (-1 if room else 1)

    for own in allies:
        for enemy in foes:
            our_speed, foe_speed = own.get("speed"), enemy.get("speed")
            if not our_speed or not foe_speed:
                continue
            changes["compared_pairs"] += 1
            before = order(our_speed, foe_speed, trick_room)
            after = order(our_speed * boost, foe_speed, after_room)
            changes["gains"] += int(after > before)
            changes["losses"] += int(after < before)
            our_min, our_max = own.get("range_with_known_modifiers", (our_speed, our_speed))
            foe_min, foe_max = enemy.get("range_with_known_modifiers", (foe_speed, foe_speed))
            if our_min != our_max or foe_min != foe_max:
                overlaps = (our_min <= foe_max and foe_min <= our_max
                            or our_min * boost <= foe_max and foe_min <= our_max * boost)
                changes["uncertain_pairs"] += int(overlaps)
    return changes


def _setup_value(option, own, partner, threats):
    move = option.get("move_id")
    foes = own.get("visible_foes", 0)
    if not foes:
        return 0
    health = (own.get("active") or {}).get("current_hp_fraction")
    category = {"lightscreen": "special", "reflect": "physical"}.get(move)
    if category:
        count = threats.count(category)
        item = _id(str((own.get("active") or {}).get("item") or ""))
        return (75 + 45 * (count - 1)) * (1.2 if item == "lightclay" else 1) + option.get("composition_setup", 0) if count else 0
    if move in {"tailwind", "trickroom"}:
        bonus = option.get("composition_setup", 0)
        if partner["type"] == "switch" and partner.get("species") in option.get("speed_reserve_targets", ()):
            bonus += 28
        if move == "trickroom" and bonus:
            covered = partner.get("move_id") in {"followme", "ragepowder"}
            covered |= risky_move_plan({"risk_after_move": True}, partner) == "risky_attack_with_cover"
            if not covered and own.get("incoming_type_pressure", 0) > 2:
                bonus = 0
        return option.get("speed_control_value", 0) + bonus
    stat = BOOST_STAT.get(move)
    if not stat or not any(o.get("damage_stat") == stat and _pressure(o) > 0 for o in own["options"]):
        return 0
    if own.get("stat_stages", {}).get(stat, 0) >= 2 or (health is not None and health <= 0.4):
        return 0
    covered = risky_move_plan({"risk_after_move": True}, partner) == "risky_attack_with_cover"
    pressure = own.get("incoming_type_pressure", 0)
    if pressure > 2 and not covered:
        return 0
    return (120 if covered else 65) * (0.55 if foes == 1 else 1)


def _priority_value(option, attack_score):
    if attack_score <= 0 or not option.get("has_priority"):
        return 0
    for target in option.get("foe_matchups", ()):
        hp = target.get("hp_fraction")
        if type(hp) in (float, int) and 0 < hp <= 0.25 and target.get("type_multiplier", 0) > 0:
            if target.get("priority_bypasses_shown_speed") is not False:
                return min(65, attack_score)
    return 0


def _status_value(option, partner_action, partner_score):
    target = option.get("status_target")
    if target is None:
        return 0
    move = option.get("move_id")
    health = target.get("hp_fraction")
    focus = any(
        foe.get("position") == option.get("target_position") and foe.get("type_multiplier", 0) > 0
        for foe in partner_action.get("foe_matchups", ())
    )
    if move in SLEEP_MOVES:
        score = 75 if move != "yawn" else 40
        if target.get("shown_faster") and move != "yawn":
            score *= 0.85
    elif move in {"thunderwave", "stunspore"}:
        score = 50 if target.get("shown_faster") else 28
    elif move == "willowisp" and target.get("attack_category") == "physical":
        score = 55
    else:
        score = 0
    if partner_score > 0 and not focus:
        score *= 1.35
    if isinstance(health, (int, float)) and 0 < health <= 0.25:
        score *= 0.4
    accuracy = option.get("accuracy")
    if type(accuracy) not in (int, float):
        accuracy = {"hypnosis": 60, "sleeppowder": 75, "stunspore": 75,
                    "thunderwave": 90, "willowisp": 85}.get(move, 100)
    return score * (accuracy / 100 if accuracy > 1 else accuracy)


def incoming_type_pressure(active, foes, gravity=False):
    """Approximate pressure from opposing STAB, excluding unknown coverage."""
    pressure = 0
    for foe in foes:
        if not isinstance(foe, dict) or foe.get("fainted"):
            continue
        types = [foe.get("tera_type")] if foe.get("is_terastallized") else foe.get("types")
        if not isinstance(types, (list, tuple)):
            continue
        pressure += max((
            ally_hit_multiplier("", element.lower(), active, gravity=gravity, attacker=foe) or 0
            for element in types if isinstance(element, str)
        ), default=0)
    return pressure


def _defensive_value(option, own, ally, ally_score):
    move = option.get("move_id")
    own_pressure = own.get("incoming_type_pressure", 0)
    ally_pressure = ally.get("incoming_type_pressure", 0)
    if ally_score > 0 and move in {"protect", "detect"} and "consecutive_protection_success_at_most" not in option:
        return 55 * max(0, own_pressure - 2) + (65 if own.get("glaive_rush_exposed") else 0)
    if ally_score > 0 and move == "followme":
        # Prefer redirection if the support can take the likely hits better.
        return 45 * max(0, ally_pressure - max(2, own_pressure))
    if option["type"] == "switch":
        if own.get("unproductive_encore"):
            return 125
        incoming = option.get("incoming_foe_type_matchups", ())
        known_foes = {row["foe"] for row in incoming if row.get("foe") and row["into_active"] is not None}
        if not known_foes or len(known_foes) < own.get("visible_foes", 0):
            return 0
        if any(row["into_reserve"] > 1 for row in incoming):
            return 0
        current_hp = option.get("current_hp_fraction")
        if isinstance(current_hp, (float, int)) and current_hp < 0.35:
            return 0
        recovery = option.get("regenerator_on_switch", 0)
        intimidate = option.get("intimidate_entry", {})
        cycle = 0
        if ally_score > 0 and recovery >= 0.2 and not intimidate.get("drop_punishers"):
            better_entry = any(row["into_reserve"] < row["into_active"] for row in incoming
                               if row["into_active"] is not None)
            if better_entry or intimidate.get("physical_targets"):
                cycle = 80 * recovery + 18 * len(intimidate.get("physical_targets", ()))
        stages = own.get("stat_stages", {})
        main_stat = own.get("main_attack_stat")
        reset_value = -min(0, stages.get(main_stat, 0))
        reset_value += 0.5 * sum(-min(0, stages.get(stat, 0)) for stat in ("def", "spd", "spe"))
        reset_value -= max(0, stages.get(main_stat, 0))
        improves_matchup = any(
            row.get("into_active") is not None and row["into_active"] > row["into_reserve"] for row in incoming
        )
        lost_ko = own.get("drop_costs_ko") and reset_value >= 1
        exposed = own.get("glaive_rush_exposed")
        if (reset_value >= 2 or lost_ko or exposed) and (ally_score > 0 or improves_matchup):
            return cycle + 45 * max(0, reset_value) + 20 * improves_matchup + (25 if lost_ko else 0) + (55 if exposed else 0)
        return cycle
    return 0


def risky_move_cost(option, partner, own):
    plan = risky_move_plan(option, partner)
    if plan is None:
        return 0
    visible = own.get("visible_foes", 0)
    if not visible:
        return 0
    move = option.get("move_id")
    pressure = own.get("incoming_type_pressure", 0)
    cost = (45 if move in EXPOSURE_MOVES else 20) * max(1, min(2, pressure))
    if any(
        len(damage := target.get("rough_damage_hp_fraction", ())) == 2
        and type(hp := target.get("hp_fraction")) in (float, int) and damage[0] >= hp
        for target in option.get("foe_matchups", ())
    ):
        cost *= 0.7 if visible > 1 else 0.35
    if plan == "risky_attack_with_cover":
        # One denied action does not remove the other foe or next-turn risk.
        cost *= 0.35 if move == "glaiverush" else 0.65
    return cost


def ranked_attack_pairs(slots, *, gravity=False, terrain=None, threats=(), learned=None, all_pairs=False,
                        projection=None, recovery_gap=0):
    """Shortlist immediate offensive pressure without constraining model choices."""
    scored_slots = [_scored_options(slot) for slot in slots]
    ranked = []
    for (first, first_score), (second, second_score) in product(*scored_slots):
        if first["type"] == second["type"] == "switch" and first["species"] == second["species"]:
            continue
        if "status_target" in first and "status_target" in second and first["target_position"] == second["target_position"]:
            continue
        if first.get("move_id") == second.get("move_id") and first.get("move_id") in {
            "tailwind", "trickroom", "reflect", "lightscreen", "auroraveil"
        }:
            continue
        score = first_score + second_score
        score -= sum(option.get("contact_risk", 0) + option.get("choice_lock_risk", 0) for option in (first, second))
        setup_scores = (_setup_value(first, slots[0], second, threats), _setup_value(second, slots[1], first, threats))
        reply = projection((first, second)) if projection else None
        if reply:
            setup_scores = tuple(value * 0.35 if option.get("move_id") in {"reflect", "lightscreen"} else value
                                 for option, value in zip((first, second), setup_scores))
            score += reply["score"]
        score += sum(setup_scores)
        score += sum(o.get("disruption_value", 0) + o.get("composition_positioning", 0) for o in (first, second))
        for setup, cover in ((first, second), (second, first)):
            if setup.get("move_id") == "trickroom" and setup.get("composition_setup") and cover.get("move_id") == "protect":
                score += 24
        score += _priority_value(first, first_score) + _priority_value(second, second_score)
        score += _status_value(first, second, second_score) + _status_value(second, first, first_score)
        score += _support_value(first, second_score)
        score += _support_value(second, first_score)
        for option, own, ally, ally_score in ((first, slots[0], slots[1], second_score),
                                               (second, slots[1], slots[0], first_score)):
            defense = _defensive_value(option, own, ally, ally_score)
            if reply and option.get("regenerator_on_switch") and reply["estimated_remaining_hp"][own["slot"]] < 0.25:
                defense = min(0, defense)
            score += defense
            # Support memory should break close decisions with an actual defensive payoff.
            if option.get("move_id") not in {"protect", "detect"} or defense > 0 or (reply and reply["score"] > 0):
                score += option.get("support_adjustment", 0)
        score -= risky_move_cost(first, second, slots[0]) + risky_move_cost(second, first, slots[1])
        score -= friendly_fire_cost(first, second, slots[1].get("active"), slots[0].get("active"), gravity, terrain)
        # A full turn of protection buys the opponent recovery and gives up our attacks.
        waiting = recovery_gap > 0 and all(o["type"] == "pass" or o.get("move_id") in {"protect", "detect", "endure"}
                                           for o in (first, second))
        if waiting:
            score -= 100 + 320 * recovery_gap
        score -= friendly_fire_cost(second, first, slots[0].get("active"), slots[1].get("active"), gravity, terrain)
        if score > 0 or all_pairs:
            if score > 0:
                score += sum(o.get("matchup_adjustment", 0) + o.get("turn_adjustment", 0) for o in (first, second))
            if learned and score > 0:
                score += sum(learned.get(feature, 0) for option, slot in zip((first, second), slots)
                             if (feature := battle_feature(option, slot)))
                score += sum(learned.get(plan, 0) for option, partner in ((first, second), (second, first))
                             if (plan := risky_move_plan(option, partner)))
            ranked.append((score, first["id"], second["id"], setup_scores, reply, waiting))
    ranked.sort(key=lambda pair: -pair[0])
    return [
        {"slot_0": first_id, "slot_1": second_id, "pressure": round(score, 1), "setup_points": setup_scores,
         **({"opponent_free_recovery": round(recovery_gap, 4)} if waiting else {}),
         **({"projection": reply} if reply else {})}
        for score, first_id, second_id, setup_scores, reply, waiting in (ranked if all_pairs else ranked[:4])
    ]
