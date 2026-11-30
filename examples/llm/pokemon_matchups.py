"""Small, deterministic battle facts for the Pokémon prompt."""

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


def _type_multiplier(move_type, pokemon):
    types = pokemon.get("types")
    if pokemon.get("is_terastallized") or not types or isinstance(types, str):
        return None
    strong, weak, immune = (group.split() for group in TYPE_MATCHUPS[move_type])
    value = 1
    for element in {element.lower() for element in types}:
        if element not in TYPE_MATCHUPS:
            return None
        if element in immune:
            value = 0
        elif element in strong:
            value *= 2
        elif element in weak:
            value *= 0.5
    return value


def move_facts(option, target_id, partner, foes, wide_guard):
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
        if move_type == "ground" and str(partner.get("ability") or "").lower() == "levitate":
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
            "type_multiplier": _type_multiplier(move_type, target),
        }
        matchups.append({key: value for key, value in matchup.items() if value is not None})
    if matchups:
        facts["foe_matchups"] = matchups
    return facts
