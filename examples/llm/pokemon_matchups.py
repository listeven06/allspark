"""Small, deterministic battle facts for the Pokémon prompt."""

from itertools import product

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
ALLY_SPREAD = {"earthquake", "discharge", "surf", "bulldoze", "sludgewave", "explosion", "selfdestruct", "petalblizzard"}
FOE_SPREAD = {
    "rockslide", "heatwave", "dazzlinggleam", "makeitrain", "icywind", "electroweb",
    "snarl", "hypervoice", "muddywater", "waterspout", "eruption", "blizzard",
}
SPECIAL_TYPE_RULES = {"freezedry", "flyingpress", "thousandarrows"}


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


def move_facts(option, target_id, partner, foes, wide_guard, immunities=(), *, gravity=False):
    """Describe visible matchup facts without estimating unobserved stats."""
    move = option.get("move_id")
    move_type = str(option.get("move_type") or "").lower()
    if option.get("type") != "move" or str(option.get("category") or "").lower() not in {"physical", "special"}:
        return {}
    spread = move in ALLY_SPREAD or move in FOE_SPREAD
    facts = {}
    if move in ALLY_SPREAD and partner and not partner.get("fainted"):
        facts["friendly_fire"] = (
            "Can hit your partner if it stays in. Check its immunity or Protect."
        )
        if move_type == "ground" and not gravity and str(partner.get("ability") or "").lower() == "levitate":
            facts["friendly_fire"] += " Its revealed Levitate normally grants Ground immunity."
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
            "type_multiplier": type_multiplier(move_type, target, gravity=gravity),
        }
        defense_stat = "def" if option["category"].lower() == "physical" else "spd"
        stage = target.get("stat_stages", {}).get(defense_stat, 0)
        if stage:
            matchup["defense_stage_multiplier"] = (2 + max(0, stage)) / (2 - min(0, stage))
        if not (gravity and move_type == "ground") and (move, _id(target.get("species") or "")) in immunities:
            matchup.pop("type_multiplier")
            matchup["last_turn"] = "Immune to this move. Prefer another move or target."
        matchups.append({key: value for key, value in matchup.items() if value is not None})
    if matchups:
        facts["foe_matchups"] = matchups
    return facts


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
    score = power * hit_chance * spread_factor * option.get("attack_stage_multiplier", 1) * sum(
        target.get("type_multiplier", 0) / target.get("defense_stage_multiplier", 1) for target in matchups
    )
    if option.get("usual_self_drops") and option.get("attack_stage_multiplier", 1) < 1:
        score *= 0.85
    return score


def ranked_attack_pairs(slots):
    """Shortlist immediate offensive pressure without constraining model choices."""
    scored_slots = [
        [(option, _pressure(option)) for option in slot["options"]]
        for slot in slots
    ]
    ranked = []
    for (first, first_score), (second, second_score) in product(*scored_slots):
        if first["type"] == second["type"] == "switch" and first["species"] == second["species"]:
            continue
        score = first_score + second_score
        if score > 0:
            ranked.append((score, first["id"], second["id"]))
    ranked.sort(key=lambda pair: -pair[0])
    return [
        {"slot_0": first_id, "slot_1": second_id, "pressure": round(score, 1)}
        for score, first_id, second_id in ranked[:4]
    ]
