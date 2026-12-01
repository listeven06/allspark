"""Battle effects of held items seen in the draft pool."""

ITEM_EFFECTS = {
    "aguavberry": "At one-quarter HP or less, heals one-third max HP and may confuse a holder that dislikes bitter flavors.",
    "airballoon": "Grants Ground immunity while intact. A damaging hit bursts it.",
    "assaultvest": "Raises Special Defense by 50% and prevents selecting status moves.",
    "blackglasses": "Boosts Dark attacks by 20%.",
    "blacksludge": "Heals Poison types by 1/16 max HP per turn and damages other holders by 1/8.",
    "boosterenergy": "Activates Protosynthesis or Quark Drive when their field condition is absent.",
    "charcoal": "Boosts Fire attacks by 20%.",
    "chestoberry": "Cures sleep once.",
    "choicescarf": "Raises Speed by 50% and locks the holder into its selected move until it switches.",
    "choicespecs": "Raises Special Attack by 50% and locks the holder into its selected move until it switches.",
    "chopleberry": "Halves the first super-effective Fighting hit.",
    "covertcloak": "Blocks additional effects of damaging moves, including Fake Out flinches.",
    "damprock": "Extends rain set by the holder from five turns to eight.",
    "electricseed": "Raises Defense one stage when Electric Terrain activates it.",
    "eviolite": "Raises both defenses by 50% on Pokémon that can evolve.",
    "flameorb": "Burns the holder at the end of the turn, which can activate Guts.",
    "focussash": "Lets a full-HP holder survive one otherwise lethal hit at 1 HP.",
    "leftovers": "Restores 1/16 max HP at the end of each turn.",
    "lifeorb": "Boosts damage by 30% and usually costs 1/10 max HP after a damaging attack.",
    "lightclay": "Extends Reflect, Light Screen and Aurora Veil from five turns to eight.",
    "loadeddice": "Standard two-to-five-hit moves strike four or five times.",
    "lumberry": "Cures a major status condition or confusion once.",
    "mentalherb": "Cures disabling effects such as Taunt and Encore once.",
    "mysticwater": "Boosts Water attacks by 20%.",
    "rockyhelmet": "Costs an attacker 1/6 of its max HP each time it makes contact.",
    "safetygoggles": "Blocks powder moves and Rage Powder redirection, and prevents sandstorm damage.",
    "sharpbeak": "Boosts Flying attacks by 20%.",
    "sitrusberry": "Restores one-quarter max HP when the holder reaches half HP or below.",
    "wikiberry": "At one-quarter HP or less, heals one-third max HP and may confuse a holder that dislikes dry flavors.",
}

TYPE_BOOST_ITEMS = {"blackglasses": "dark", "charcoal": "fire", "mysticwater": "water", "sharpbeak": "flying"}


def offensive_item_multiplier(item, element, stat):
    if TYPE_BOOST_ITEMS.get(item) == element:
        return 1.2
    if item == "lifeorb":
        return 1.3
    if item == "choicespecs" and stat == "spa":
        return 1.5
    return 1
