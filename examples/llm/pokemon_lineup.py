"""Select practice leads from revealed sets and previous opponent openings."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import log1p
from pathlib import Path

from examples.llm.pokemon_guide import COMP_IDS, CORES, COUNTERS, FLEX, REQUIRED_MEMBERS, DENIAL_CORES, TRICK_ROOM_COMPS, can_field_comp, counter_situation, execution_comp, scripted_leads, viable_comps
from examples.llm.pokemon_guide import RAIN_PAYOFFS, TIER_POINTS, draft_tier
from examples.llm.pokemon_presets import LivePresetCards, TRICK_ROOM_ATTACKERS, fits_speed_plan, preset_card, preset_move_names, species_id, speed_plan, speed_setup, trick_room_setters
from examples.llm.pokemon_replay_priors import replay_leads
from examples.llm.pokemon_turn_outcomes import support_outcomes
from examples.llm.pokemon_learning import completed_records, match_learning_report
from examples.llm.pokemon_matchups import ally_hit_multiplier
from examples.llm.pokemon_items import offensive_item_multiplier


DRAFT_DATA = json.loads(Path(__file__).with_name("pokemon_draft_data.json").read_text(encoding="utf-8"))

SUPPORT_MOVES = {
    "fakeout", "followme", "ragepowder", "helpinghand", "tailwind", "trickroom",
    "spore", "thunderwave", "willowisp", "reflect", "lightscreen", "auroraveil",
    "taunt", "encore", "quash", "wideguard", "quickguard", "coaching",
    "snarl", "icywind", "electroweb", "strugglebug",
}
DEFENSIVE_MOVES = {"protect", "detect", "recover", "rest", "substitute"}
SUPPORT_ABILITIES = {"prankster", "intimidate", "psychicsurge", "friendguard", "telepathy"}
DEFENSE_BYPASS = {"haze", "clearsmog", "sacredsword", "taunt"}
STAMINA_COUNTERS = {"earthpower", "aurasphere", "focusblast"}
PSYSPAM_PAIR = {"hatterene", "indeedeef"}
PSYSPAM_LEAD_COUNTERS = {"incineroar", "kingambit", "gholdengo", "tyranitar", "tinglu", "rillaboom"}
PRACTICE_POLICY = "guarded-v2"
OUTCOME_POINTS = {"won": 1, "lost": 0, "drew": 0.5}


def fixed_presets(cards, species):
    fields = ("species", "level", "types", "nature", "evs", "ivs", "item", "ability", "moves", "tera_type")
    return [{key: card[key] for key in fields if key in card and card[key] is not None}
            for name in sorted(species) if (card := preset_card(name, cards)).get("species")]


def draft_rosters(observation, seat=None, agent_id=None):
    """Return public own and opposing cards, resolving GameAPI agent-ID keys."""
    if not isinstance(observation, dict):
        return [], [], "unavailable"
    own, opponent = observation.get("your_roster"), observation.get("opponent_roster")
    if isinstance(opponent, list):
        return own if isinstance(own, list) else [], opponent, "explicit_rosters"
    rosters = observation.get("rosters")
    current = observation.get("current_seat")
    if isinstance(rosters, dict):
        # During an actionable draft view, current_seat is our game agent ID.
        for key in (agent_id, current):
            if isinstance(key, str) and key in rosters:
                ours = rosters[key]
                theirs = [card for owner, cards in rosters.items() if owner != key and isinstance(cards, list)
                          for card in cards]
                return ours if isinstance(ours, list) else [], theirs, "agent_id_rosters"
        if seat in (0, 1):
            for our_key, their_key in ((f"p{seat + 1}", f"p{2 - seat}"), (str(seat), str(1 - seat))):
                if their_key in rosters and isinstance(rosters[their_key], list):
                    ours = rosters.get(our_key, [])
                    return ours if isinstance(ours, list) else [], rosters[their_key], "seat_rosters"
    picks = observation.get("picks")
    identity = current if isinstance(current, str) else agent_id
    if isinstance(identity, str) and isinstance(picks, list):
        known = [pick for pick in picks if isinstance(pick, dict) and isinstance(pick.get("seat_id"), str)]
        return ([pick for pick in known if pick["seat_id"] == identity],
                [pick for pick in known if pick["seat_id"] != identity], "public_picks")
    return own if isinstance(own, list) else [], [], "unavailable"


def card_types(card):
    species = species_id(str(card.get("species") or ""))
    return card.get("types") or DRAFT_DATA["species"].get(species, [])


def draft_attacks(card):
    return [(move, info) for move in card.get("moves", ())
            if isinstance(move, str) and (info := DRAFT_DATA["moves"].get(species_id(move)))
            ]


def draft_counter(card, threat):
    from examples.llm.pokemon_projection import combatant
    from examples.llm.pokemon_matchups import move_facts

    target = combatant({**threat, "types": card_types(threat), "current_hp_fraction": 1}, {})
    attacker = combatant(card, {})
    types = card_types(card)
    ability = species_id(str(threat.get("ability") or ""))
    best = (0, "", 0)
    for move, attack in draft_attacks(card):
        element = "fairy" if species_id(move) == "hypervoice" and species_id(str(card.get("ability") or "")) == "pixilate" else attack["type"]
        factor = ally_hit_multiplier(species_id(move), element, target, attacker=card)
        if factor is None:
            continue
        score = attack["power"] * factor * (1.5 if element in types else 1)
        if species_id(move) == "surgingstrikes":
            score *= 4.5
        score *= offensive_item_multiplier(species_id(str(card.get("item") or "")), element,
                                          "spa" if attack["category"] == "special" else "atk")
        category = attack["category"]
        stat = "def" if species_id(move) == "bodypress" else "spa" if category == "special" else "atk"
        power = attack["power"] * (4.5 if species_id(move) == "surgingstrikes" else 1)
        move_option = {"type": "move", "move_id": species_id(move), "move_type": attack["type"],
                       "base_power": power, "category": category, "damage_stat": stat}
        facts = move_facts(move_option, 1, None, [target], False, attacker=attacker)
        damage = next(iter(facts.get("foe_matchups", ())), {}).get("rough_damage_hp_fraction")
        if damage:
            score = 180 * min(damage[0], 1.5)
        if ability == "stamina" and (
            attack["category"] == "physical" or species_id(move) in {"psyshock", "psystrike", "secretsword"}
        ):
            score *= 0.65
        if score > best[0]:
            best = score, move, factor
    incoming = max((
        (ally_hit_multiplier(species_id(move), attack["type"], {**card, "types": types}, attacker=threat) or 0)
        * (1.2 if attack["spread"] else 1)
        for move, attack in draft_attacks(threat)
    ), default=1)
    return best[0] / max(1, incoming), best[1], best[2]


def card_role(card):
    """Classify the revealed set from its moves and offensive investment."""
    moves = {species_id(move) for move in card.get("moves", ()) if isinstance(move, str)}
    ability = species_id(str(card.get("ability", "")))
    utility = len(moves & SUPPORT_MOVES) + int(ability in SUPPORT_ABILITIES)
    attacks = len(moves - SUPPORT_MOVES - DEFENSIVE_MOVES)
    evs = card.get("evs") or {}
    atk = evs.get("atk", 0) if isinstance(evs, dict) else 0
    spa = evs.get("spa", 0) if isinstance(evs, dict) else 0
    attacker = attacks >= 2 or bool(attacks and max(atk, spa) >= 100)
    investment = "physical" if atk > spa else "special" if spa > atk else None
    return attacker, attacks, utility, investment


def _load_observations(directory, prefix, size):
    openings = Counter()
    if directory is None:
        return openings
    paths = sorted(directory.glob(f"{prefix}-*.json"), key=lambda path: path.name, reverse=True)[:200]
    for path in paths:
        try:
            leads = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(leads, list) and len(leads) == size and all(isinstance(item, str) for item in leads):
            openings[tuple(sorted(map(species_id, leads)))] += 1
    return openings


class PracticeLineup:
    def __init__(self, directory, *, memory_directory=None, learn_opening_pick=False, records=None,
                 guard_psyspam_leads=True, guard_opening_pressure=True, replay_priors=None):
        self.cards = LivePresetCards()
        self.directory = Path(directory) if directory else None
        memory = Path(memory_directory) if memory_directory is not None else self.directory
        self.openings = _load_observations(memory, "openings", 2)
        self.defense_threats = _load_observations(memory, "defense-threat", 1)
        self.recorded = False
        self.recorded_threats = set()
        self.drafted = set()
        self.draft_reason = ""
        self.draft_visibility = {}
        self.draft_composition = None
        self.draft_rankings = []
        self.draft_pool_names = set()
        self.pool_results = defaultdict(list)
        self.opposing_leads = []
        self.seen_opponent = set()
        self.results = {}
        self.learn_opening_pick = learn_opening_pick
        self.guard_psyspam_leads = guard_psyspam_leads
        self.guard_opening_pressure = guard_opening_pressure
        self.replay_priors = replay_priors or {}
        self.drafted_results = defaultdict(list)
        self.first_pick_results = defaultdict(list)
        self.lead_matchups = defaultdict(list)
        self.lead_reason = {}
        historical_openings = Counter()
        for row in completed_records(memory) if records is None else records:
            outcome = OUTCOME_POINTS[row["outcome"]]
            theirs = tuple(sorted(map(species_id, row.get("opponent_leads") or ())))
            ours = tuple(sorted(map(species_id, row.get("our_leads") or ())))
            if len(theirs) == len(ours) == 2:
                historical_openings[theirs] += 1
                self.results.setdefault((theirs, ours), []).append(outcome)
                for ally in set(ours):
                    for foe in set(theirs):
                        self.lead_matchups[ally, foe].append(outcome)
            evidence = row.get("composition_pool") or {}
            if evidence.get("composition") and evidence.get("band"):
                self.pool_results[evidence["composition"], evidence["band"]].append(outcome)
            if self.learn_opening_pick:
                self._observe_draft_result(row["decisions"], outcome)
        # Each completed result may also have a standalone opening trace.
        self.openings |= historical_openings

    def _observe_draft_result(self, decisions, outcome):
        picks = [row for row in decisions if row["phase"] == "draft" and isinstance(row.get("action"), str)
                 and row["action"].startswith("draft_pick:")]
        for action in {row["action"] for row in picks}:
            self.drafted_results[action].append(outcome)
        if picks:
            first = picks[0]
            visibility = first.get("draft_visibility") or {}
            if visibility.get("pick_number") == 1 or (
                visibility.get("pick_number") is None
                and visibility.get("source") in {"agent_id_rosters", "explicit_rosters", "public_picks", "seat_rosters"}
                and visibility.get("opponent_revealed") == []
            ):
                self.first_pick_results[first["action"]].append(outcome)

    def _remember_card(self, card):
        if not isinstance(card, dict) or not isinstance(card.get("species"), str):
            return
        self.cards.check(card)
        key = species_id(card["species"])
        previous = self.cards.get(key, {})
        merged = {**previous, **{key: value for key, value in card.items() if value is not None}}
        # Roster summaries may show only some moves or return move objects.
        old_moves, new_moves = preset_move_names(previous), preset_move_names(card)
        moves = new_moves if len(new_moves) == 4 else old_moves if len(old_moves) == 4 else old_moves + new_moves
        merged["moves"] = list({species_id(move): move for move in moves}.values())
        self.cards[key] = merged

    def observe(self, observation):
        if not isinstance(observation, dict):
            return
        rosters = observation.get("rosters")
        groups = [observation.get(key) for key in ("available_cards", "your_roster", "opponent_roster")]
        if isinstance(rosters, dict):
            groups.extend(rosters.values())
        for cards in groups:
            for card in cards if isinstance(cards, list) else ():
                self._remember_card(card)

    def _opponent_ids(self, observation, seat, agent_id=None):
        _, opponent, _ = draft_rosters(observation, seat, agent_id)
        return self._roster_ids(opponent)

    @staticmethod
    def _roster_ids(roster):
        return {
            species_id(name)
            for entry in roster if isinstance((name := entry.get("species") if isinstance(entry, dict) else entry), str)
        }

    def _defense_threat(self, opponent_ids):
        return any(
            species_id(str(self.cards.get(name, {}).get("ability", ""))) == "stamina"
            or self.defense_threats.get((name,), 0) >= 1
            for name in opponent_ids
        )

    def _likely_threats(self, opponent_ids):
        predicted = max(
            (pair for pair in self.openings if set(pair) <= opponent_ids),
            key=self.openings.get, default=(),
        )
        if predicted is None:
            predicted = next(iter(replay_leads(self.replay_priors, opponent_ids, limit=1)), None)
        return sorted(opponent_ids, key=lambda name: (
            -int(name in predicted),
            -self.defense_threats.get((name,), 0),
            -sum(move["spread"] for _, move in draft_attacks(self.cards.get(name, {}))),
            name,
        ))[:3]

    def _counter_value(self, card):
        moves = {species_id(move) for move in card.get("moves", ()) if isinstance(move, str)}
        attacker, _, _, investment = card_role(card)
        return 4 * bool(moves & STAMINA_COUNTERS) + 2 * bool(moves & DEFENSE_BYPASS) + int(
            attacker and investment == "special"
        )

    def _pool_value(self, candidate, drafted, remaining, *, composition=None):
        plans = []
        buildable = drafted | remaining
        for comp, core in CORES.items():
            if ((composition and comp != composition) or candidate not in core or len(core & buildable) < 3
                    or not can_field_comp(comp, buildable, self.cards)):
                continue
            evidence = counter_situation(comp, self.draft_pool_names, drafted | {candidate}, self.seen_opponent)
            band = evidence["band"]
            samples = self.pool_results[comp, band]
            adjustment = 36 * (sum(samples) - .5 * len(samples)) / (len(samples) + 6) if len(samples) >= 2 else 0
            bonus = {"absent_from_pool": 22, "all_denied": 18, "one_available": 8,
                     "contested": 0, "opponent_has_counter": -14}[band]
            fit = len(core & (drafted | {candidate}))
            plans.append((bonus + adjustment + 5 * (fit - 1), {"composition": comp, **evidence,
                                                               "outcome_samples": len(samples)}))
        return max(plans, key=lambda plan: plan[0], default=(0, {}))

    def _opening_pick(self, actions, cards):
        pool = list(cards.values())
        remaining = self._roster_ids(pool)

        def score(action):
            card = cards.get(action.action_id, {})
            if not card:
                return float("-inf"), 0, 0, 0, {}
            matchups = [draft_counter(card, other)[0] for other in pool if other is not card]
            coverage = sum(min(value, 240) for value in matchups) / len(matchups) if matchups else 0
            _, attacks, utility, _ = card_role(card)
            # Most old samples were drafted later. Give known first picks more weight.
            all_picks = self.drafted_results[action.action_id]
            first_picks = self.first_pick_results[action.action_id]
            baseline = (sum(all_picks) + 4) / (len(all_picks) + 8) if len(all_picks) >= 4 else 0.5
            learned = (sum(first_picks) + 4 * baseline) / (len(first_picks) + 4) if len(first_picks) >= 2 else baseline
            bonus, opportunity = self._pool_value(species_id(card["species"]), set(), remaining)
            tier_points = TIER_POINTS.get(draft_tier(card), 0)
            return coverage + 7 * attacks + 9 * utility + 65 * (learned - 0.5) + bonus + tier_points, len(all_picks), len(first_picks), learned, opportunity

        ranked = sorted(((action, score(action)) for action in actions), key=lambda entry: -entry[1][0])
        self.draft_rankings = [{"action_id": pick.action_id, "score": round(metrics[0], 1),
                                "prior_drafts": metrics[1], "confirmed_first_picks": metrics[2], "counter_availability": metrics[4],
                                "preset_tier": draft_tier(cards[pick.action_id])}
                               for pick, metrics in ranked[:6] if pick.action_id in cards]
        action, metrics = ranked[0]
        _, samples, first_samples, learned, opportunity = metrics
        self.draft_visibility["counter_availability"] = opportunity
        self.draft_reason = "Best opening score across the available pool for preset tier, coverage, and support."
        if samples >= 4 or first_samples >= 2:
            self.draft_reason += (f" Adjusted result score {learned:.0%} from {samples} recorded drafts, "
                                  f"including {first_samples} confirmed first picks.")
        else:
            self.draft_reason += " Limited outcome data for this card."
        if opportunity.get("band") in {"absent_from_pool", "all_denied", "one_available"}:
            self.draft_reason += f" {opportunity['composition']} has few available counters."
        self.draft_visibility["opening_pick"] = True
        return action

    def _counter_denials(self, roster, foe_cards, cards, comp, mode):
        """Score available counters against the four we could already field."""
        if len(roster) < 4:
            return [], {}
        ready = [card for card in roster if not mode or fits_speed_plan(card["species"], card["moves"], mode)]
        core = CORES.get(comp, ())
        fours = (four for four in combinations(ready, 4)
                 if any(card_role(card)[0] for card in four)
                 and (not comp or can_field_comp(comp, self._roster_ids(four), self.cards, speed_mode=mode)))
        four = max(fours, key=lambda squad: (len(self._roster_ids(squad) & set(core)),
                                            sum(card_role(card)[0] for card in squad)), default=())
        if not four:
            return [], {}
        busy_items = {species_id(str(card.get("item") or "")) for card in foe_cards} - {""}
        listed = COUNTERS.get(comp, ())

        def threat(card):
            hits = []
            for ours in four:
                value, move, factor = draft_counter(card, ours)
                if value >= 135 or (value >= 95 and factor >= 2):
                    hits.append((value, ours["species"], move))
            hits.sort(reverse=True)
            if hits:
                value, species, move = hits[0]
                return value + 15 * (len(hits) - 1), species, move
            if species_id(card["species"]) in listed:
                return 75, None, None
            return 0, None, None

        owned_pressure = max((threat(card)[0] for card in foe_cards), default=0)
        available = [(name, threat(card)) for name, card in cards.items()
                     if species_id(str(card.get("item") or "")) not in busy_items]
        denials = {}
        for name, (value, target, move) in available:
            if not value:
                continue
            alternatives = [other for other, (score, _, _) in available if other != name and score >= value * .75]
            already_countered = owned_pressure >= value * .75
            bonus = (26 + min(50, value / 5) + (18 if not alternatives else 0)) * (.6 if already_countered else 1)
            denials[name] = {
                "points": round(bonus, 1), "threatens": target, "example_move": move,
                "listed_composition_counter": name in listed, "comparable_counters_open": len(alternatives),
                "opponent_already_has_comparable_counter": already_countered,
            }
        return [card["species"] for card in four], denials

    def _deferrable_roles(self, drafted, candidates, opponents, comp, denials):
        """Find composition roles with backups and evidence of low urgency."""
        if not comp or len(drafted) >= 5:
            return {}
        from examples.llm.pokemon_hybrids import ROLES, capabilities

        busy_items = {species_id(str(card.get("item") or "")) for card in opponents} - {""}
        opposing_roles = set().union(*(capabilities(card) for card in opponents))
        opposing_comp = execution_comp(self._roster_ids(opponents), self.cards)
        opposing_fit = CORES.get(opposing_comp, set()) | FLEX.get(opposing_comp, set())
        candidate_roles = {name: capabilities(card) for name, card in candidates.items()}
        fit = CORES[comp] | FLEX[comp]
        defer = {}
        for name in sorted(fit & (candidates.keys() - REQUIRED_MEMBERS.get(comp, set()))):
            role = ROLES.get(name)
            if not role or role not in candidate_roles[name] or name in denials:
                continue
            item = species_id(str(candidates[name].get("item") or ""))
            backups = [candidates[other]["species"] for other in sorted(candidates.keys() - {name})
                       if role in candidate_roles[other]
                       and (not item or item != species_id(str(candidates[other].get("item") or "")))]
            if not backups:
                continue
            blocked = item in busy_items
            if blocked or (role in opposing_roles and name not in opposing_fit):
                defer[name] = {"role": role, "backups": backups[:3],
                               "opponent_pick_risk": "item_clause" if blocked else "role_already_covered"}
        return defer

    def choose_draft(self, actions, observation, seat, agent_id=None):
        ours, theirs, source = draft_rosters(observation, seat, agent_id)
        known_opponents = self._roster_ids(theirs)
        self.seen_opponent.update(known_opponents)
        for entry in ours + theirs:
            self._remember_card(entry)
        self.draft_visibility = {
            "source": source,
            "opponent_revealed": [self.cards.get(name, {}).get("species", name) for name in sorted(known_opponents)],
            "pick_number": observation.get("pick_number") if isinstance(observation, dict) else None,
        }
        if not isinstance(observation, dict):
            self.draft_reason = "The draft observation supplied only the legal pick list."
            return actions[0]
        legal_cards = {
            f"draft_pick:{card['card_id']}": card for card in observation.get("available_cards") or ()
            if isinstance(card, dict) and "card_id" in card
        }
        drafted = self._roster_ids(ours) if source != "unavailable" else self.drafted
        candidate_ids = self._roster_ids([legal_cards[a.action_id] for a in actions if a.action_id in legal_cards])
        mode = speed_plan([entry.get("species") if isinstance(entry, dict) else entry for entry in ours
                           if isinstance(entry, str) or isinstance(entry, dict) and isinstance(entry.get("species"), str)],
                          self.cards)
        self.draft_visibility["speed_plan"] = mode
        if source != "unavailable" and len(drafted) >= 2:
            viable = viable_comps(drafted, candidate_ids, self.cards, speed_mode=mode, limit=None)
            if self.draft_composition not in viable:
                self.draft_composition = viable[0] if viable else None
        comp = self.draft_composition
        self.draft_visibility["composition"] = comp
        self.draft_visibility["viable_compositions"] = [comp] if comp else []
        self.draft_visibility["trick_room_setters"] = {
            "drafted": trick_room_setters(sorted(drafted), self.cards),
            "available": trick_room_setters(sorted(candidate_ids), self.cards),
        }
        self.draft_rankings = []
        self.draft_pool_names.update(self._roster_ids(list(legal_cards.values()) + ours + theirs))
        roster = [preset_card(name, self.cards) for name in sorted(drafted)]
        roster = [card for card in roster if card.get("species")]
        foe_cards = [preset_card(name, self.cards) for name in sorted(known_opponents)]
        foe_cards = [card for card in foe_cards if card.get("species")]
        open_cards = {}
        for card in legal_cards.values():
            if isinstance(card.get("species"), str):
                preset = preset_card(card["species"], self.cards)
                open_cards[species_id(card["species"])] = {
                    **preset, **card, "moves": preset_move_names(card) or preset["moves"],
                }
        opponent_can_pick = len(known_opponents) < 6 and observation.get("picks_remaining") != 1
        rain_points = {}
        verified_payoffs = {species_id(card["species"]) for card in (*roster, *foe_cards, *open_cards.values())
                            if species_id(card["species"]) in RAIN_PAYOFFS and any(
                                info["type"] == "water" and info["category"] in {"physical", "special"}
                                for _, info in draft_attacks(card))}
        our_rain = any(species_id(card["species"]) == "pelipper" and
                       species_id(str(card.get("ability") or "")) == "drizzle" for card in roster)
        opposing_rain = any(species_id(card["species"]) == "pelipper" and
                            species_id(str(card.get("ability") or "")) == "drizzle" for card in foe_cards)
        if our_rain and not drafted & verified_payoffs and comp in {None, "COMP-03"}:
            for name in verified_payoffs & candidate_ids:
                rain_points[name] = (26, "gives our Pelipper a verified Rain attacker")
        if opposing_rain:
            for name in {"ironbundle", "rillaboom", "thundurus"} & candidate_ids:
                rain_points[name] = (12, "answers opposing Rain")
            if opponent_can_pick and not known_opponents & verified_payoffs:
                for name in verified_payoffs & candidate_ids:
                    rain_points[name] = (22, "takes a Rain attacker away from opposing Pelipper")
        if (opponent_can_pick and known_opponents & verified_payoffs and "pelipper" in open_cards
                and species_id(str(open_cards["pelipper"].get("ability") or "")) == "drizzle"):
            rain_points["pelipper"] = (22, "denies the Drizzle setter to the opponent's Rain attacker")
        if rain_points:
            self.draft_visibility["rain_draft_evidence"] = {name: reason for name, (_, reason) in rain_points.items()}
        brought, denials = self._counter_denials(roster, foe_cards, open_cards, comp, mode) if opponent_can_pick else ([], {})
        candidates = {name: open_cards[name] for name in candidate_ids if name in open_cards}
        defer = self._deferrable_roles(drafted, candidates, foe_cards, comp, denials)
        if brought:
            self.draft_visibility["denial_bring_four"] = brought
        if defer:
            self.draft_visibility["deferrable_roles"] = {candidates[name]["species"]: evidence for name, evidence in defer.items()}
        urshifu = next((action for action in actions
                        if (card := legal_cards.get(action.action_id))
                        and species_id(str(card.get("ability") or "")) == "unseenfist"
                        and (not comp or species_id(card["species"]) in CORES[comp] | FLEX[comp])), None)
        urgent_denial = any(denials[name]["points"] >= 75 for name in denials.keys() & candidate_ids)
        if urshifu is not None and not urgent_denial:
            name = species_id(legal_cards[urshifu.action_id]["species"])
            self.drafted.add(name)
            self.draft_reason = "Prioritize Urshifu for strong contact attacks that bypass Protect."
            if name in rain_points:
                self.draft_reason += f" This pick {rain_points[name][1]}."
            self.draft_rankings = [{"action_id": urshifu.action_id, "reason": self.draft_reason,
                                    "preset_tier": draft_tier(legal_cards[urshifu.action_id])}]
            return urshifu
        first_pick = observation.get("pick_number") == 1 or (
            observation.get("pick_number") is None and source != "unavailable" and not ours and not known_opponents
        )
        if self.learn_opening_pick and first_pick and legal_cards:
            action = self._opening_pick(actions, legal_cards)
            card = legal_cards.get(action.action_id, {})
            if isinstance(card.get("species"), str):
                self.drafted.add(species_id(card["species"]))
            return action
        threats = [self.cards[name] for name in self._likely_threats(self.seen_opponent) if name in self.cards]
        self.draft_visibility["evaluated_threats"] = [entry["species"] for entry in threats]
        defense_threat = self._defense_threat(self.seen_opponent)
        own_abilities = {species_id(str(own.get("ability") or "")) for own in roster}
        existing_counters = {t["species"]: max((draft_counter(owned, t)[0] for owned in roster), default=0)
                             for t in threats}

        def evaluate(card):
            best, target_name, move, factor = 0, "", "", 0
            for threat in threats:
                value, attack, effectiveness = draft_counter(card, threat)
                existing = existing_counters[threat["species"]]
                value = max(0, value - existing * 0.45)
                if value > best:
                    best, target_name, move, factor = value, threat["species"], attack, effectiveness
            attacker, attacks, utility, role = card_role(card)
            same_role = sum(card_role(owned)[3] == role for owned in roster) if role else 0
            score = best + 6 * attacks + 4 * utility - 8 * same_role
            name = species_id(card.get("species", ""))
            bonus, opportunity = self._pool_value(name, drafted, candidate_ids, composition=comp)
            score += bonus
            synergy = []
            if rain_evidence := rain_points.get(name):
                points, reason = rain_evidence
                score += points
                synergy.append(reason)
            tier = draft_tier(card)
            score += TIER_POINTS.get(tier, 0)
            ability = species_id(str(open_cards.get(name, card).get("ability") or ""))
            partner_ability = {"intimidate": "regenerator", "regenerator": "intimidate"}.get(ability)
            if partner_ability and partner_ability in own_abilities and tier != "C":
                score += 14
                synergy.append("pairs Regenerator recovery with Intimidate entry pressure")
            if denial := denials.get(name):
                score += denial["points"]
                if denial["threatens"]:
                    synergy.append(f"denies {denial['example_move']} pressure into {denial['threatens']} on our bring-four")
                else:
                    synergy.append("denies a listed counter to our bring-four")
            if delay := defer.get(name):
                score -= 22 if delay["opponent_pick_risk"] == "item_clause" else 12
                synergy.append("this role has verified alternatives and lower draft urgency")
            if name in REQUIRED_MEMBERS.get(comp, ()):
                score += 55
                synergy.append("adds a required member of the committed composition")
            elif name in CORES.get(comp, ()):
                score += 36
                synergy.append("adds a core member of the committed composition")
            elif name in FLEX.get(comp, ()) or comp in COMP_IDS.get(name, ()):
                score += 16
                synergy.append("supports the committed composition")
            for core, answers in DENIAL_CORES:
                if core & known_opponents:
                    if name in core - known_opponents:
                        score += 22
                        synergy.append("denies a revealed opposing core")
                    if name in answers:
                        score += 12
                        synergy.append("answers an opposing core")
            for own in roster:
                own_name = species_id(own["species"])
                own_role = card_role(own)[3]
                if (name == "tinglu" and own_role == "special" or own_name == "tinglu" and role == "special"
                        or name == "wochien" and own_role == "physical" or own_name == "wochien" and role == "physical"):
                    score -= 20
                    synergy.append("Ruin ability weakens allied offense")
            if defense_threat:
                score += 12 * self._counter_value(card)
            if target_name:
                reason = f"{move} has {factor:g}× type effectiveness into revealed {target_name}."
            elif defense_threat and self._counter_value(card):
                reason = "Adds special pressure or a way to handle opposing Defense boosts."
            else:
                reason = ("Adds an attacker to the roster." if attacker else
                          "Adds support or coverage from the remaining legal cards.")
                if not known_opponents:
                    reason += " No opposing picks are visible yet."
                elif threats:
                    reason += " No strong direct counter was identified for the evaluated threats."
            if opportunity.get("band") in {"absent_from_pool", "all_denied", "one_available"}:
                synergy.append(f"{opportunity['composition']} has few available counters")
            if synergy:
                reason += " " + "; ".join(dict.fromkeys(synergy)).capitalize() + "."
            return score, reason, opportunity, denials.get(name), defer.get(name), tier

        scored = [(action, *evaluate(legal_cards.get(action.action_id, {}))) for action in actions]
        scored.sort(key=lambda entry: -entry[1])
        self.draft_rankings = [{"action_id": pick.action_id, "score": round(score, 1), "reason": reason,
                                "counter_availability": opportunity, **({"denial": denial} if denial else {}),
                                **({"can_defer": delay} if delay else {}), "preset_tier": tier}
                               for pick, score, reason, opportunity, denial, delay, tier in scored[:6]]
        action, _, self.draft_reason, opportunity, _, _, _ = scored[0]
        self.draft_visibility["counter_availability"] = opportunity
        card = legal_cards.get(action.action_id)
        if card and isinstance(card.get("species"), str):
            self.drafted.add(species_id(card["species"]))
        return action

    def _opening_pressure(self, leads, threats, terrain=None):
        from examples.llm.pokemon_matchups import move_facts
        from examples.llm.pokemon_projection import combatant

        allies = [combatant({**preset_card(name, self.cards), "species": name, "current_hp_fraction": 1}, self.cards)
                  for name in leads]
        pressure = [[], [], []]  # Both allies, plus spread damage into the first ally.
        for name in sorted(threats):
            card = preset_card(name, self.cards)
            foe = combatant(card, self.cards)
            strongest = [0., 0., 0.]
            for move, info in draft_attacks(card):
                move_id = species_id(move)
                category = info["category"]
                stat = "def" if move_id == "bodypress" else "atk" if category == "physical" else "spa"
                attack = {"type": "move", "move_id": move_id, "move_type": info["type"], "category": category,
                          "base_power": info["power"], "damage_stat": stat}
                for pos in (1, 2):
                    hits = move_facts(attack, pos, None, allies, False, attacker=foe,
                                     terrain=terrain).get("foe_matchups", ())
                    hit = next((hit for hit in hits if hit["position"] == pos), {})
                    damage = hit.get("rough_damage_hp_fraction", (0, 0))[1]
                    strongest[pos - 1] = max(strongest[pos - 1], damage)
                    if pos == 1 and info["spread"]:
                        strongest[2] = max(strongest[2], damage)
            for group, damage in zip(pressure, strongest):
                group.append(damage)
        return tuple(sum(sorted(group, reverse=True)[:2]) for group in pressure)

    def _opposing_openings(self, opponents, roster):
        """Weight all revealed pairs with match history, live roles and matchup pressure."""
        cards = {name: preset_card(name, self.cards) for name in opponents}
        our_cards = [preset_card(name, self.cards) for name in roster]
        roles = {name: card_role(card) for name, card in cards.items()}
        moves = {name: set(map(species_id, card["moves"])) for name, card in cards.items()}
        attack_types = {name: {info["type"] for _, info in draft_attacks(card)
                               if info["category"] in {"physical", "special"}} for name, card in cards.items()}
        abilities = {name: species_id(str(card.get("ability") or "")) for name, card in cards.items()}
        matchup = {}
        for name, card in cards.items():
            coverage = sorted((draft_counter(card, foe)[0] for foe in our_cards if foe.get("species")), reverse=True)[:2]
            matchup[name] = sum(min(180, score) for score in coverage) / max(1, len(coverage))
        replay_counts = self.replay_priors.get("leads", {})
        pairs = []
        for first, second in combinations(sorted(opponents), 2):
            pair = (first, second)
            weight = 0.8 + 0.38 * log1p(self.openings[pair]) + 0.14 * log1p(replay_counts.get("/".join(pair), 0))
            weight += 0.28 * (roles[first][0] + roles[second][0]) + (matchup[first] + matchup[second]) / 600
            for actor, partner in ((first, second), (second, first)):
                if roles[partner][0] and moves[actor] & {"fakeout", "followme", "ragepowder", "tailwind"}:
                    weight += 0.20
                if (abilities[actor] == "drizzle" and "water" in attack_types[partner]
                        or abilities[actor] == "drought" and "fire" in attack_types[partner]):
                    weight += 0.30
                if ("trickroom" in moves[actor] and
                        (partner in TRICK_ROOM_ATTACKERS or moves[partner] & {"followme", "ragepowder", "fakeout"})):
                    weight += 0.30
            if {"tailwind", "trickroom"} <= moves[first] | moves[second]:
                weight *= 0.7
            pairs.append((pair, weight))
        total = sum(weight for _, weight in pairs)
        return sorted(((pair, weight / total) for pair, weight in pairs), key=lambda row: (-row[1], row[0]))

    def _psyspam_lead_risk(self, threats):
        setter, redirector, spread = self._opening_pressure(("hatterene", "indeedeef"), threats, "psychicterrain")
        follow_me = any(species_id(move) == "followme" for move in self.cards.get("indeedeef", {}).get("moves", ()))
        unsafe_setup = spread >= 1 or setter >= 1 and (redirector >= 1 or not follow_me)
        return {"counters": sorted(threats & PSYSPAM_LEAD_COUNTERS), "unsafe_setup": unsafe_setup,
                "hatterene_damage_upper": round(setter, 2), "indeedee_damage_upper": round(redirector, 2)}

    def choose_preview(self, roster, observation, seat=None, agent_id=None, *, preferred_speed=None):
        from examples.llm.pokemon_hybrids import select_hybrid

        opponent = self._opponent_ids(observation, seat, agent_id) or self.seen_opponent
        preferred_speed = preferred_speed or speed_plan(roster, self.cards)
        presets = {species_id(name): preset_card(name, self.cards) for name in roster}
        speeds = {name: speed_setup(presets[name]["moves"]) for name in presets}
        sun_torkoal = species_id(presets.get("torkoal", {}).get("ability") or "") == "drought"
        fours = list(combinations(roster, 4))
        speed_fours = defaultdict(list)
        comp_fours = defaultdict(lambda: defaultdict(list))
        for four in fours:
            names = set(map(species_id, four))
            moves = set.union(set(), *(speeds[name] for name in names))
            for mode in ("tailwind", "trickroom") if moves else (None,):
                if mode is not None and (mode not in moves or any(speeds[name] and mode not in speeds[name] for name in names)):
                    continue
                blocked = names & TRICK_ROOM_ATTACKERS if mode == "tailwind" else set()
                if not blocked:
                    speed_fours[mode].append(four)
                for comp in CORES:
                    sun_setter = comp == "COMP-06" and blocked == {"torkoal"} and sun_torkoal
                    if (not blocked or sun_setter) and can_field_comp(comp, names, self.cards, speed_mode=mode):
                        comp_fours[comp][mode].append(four)

        committed = self.draft_composition
        hybrid = select_hybrid(roster, opponent, self.cards, committed)
        if hybrid and (committed not in comp_fours or (
            hybrid["composition"] == committed
            and any(set(four) == set(hybrid["bring"]) for four in comp_fours[committed].get(hybrid["speed_plan"], ()))
        )):
            mode = hybrid["speed_plan"] or "balanced"
            comp = hybrid["composition"]
            decision = {"type": "select_lineup", "bring": hybrid["bring"], "leads": hybrid["leads"]}
            self.lead_reason = {"composition": comp, "hybrid": hybrid["id"],
                                "reason": f"Use {hybrid['id']} mode {hybrid['mode']}."}
            return decision, [tuple(hybrid["bring"])], mode, comp, hybrid

        roster_ids = set(map(species_id, roster))
        inferred = [key for key, modes in comp_fours.items()
                    if preferred_speed in modes or preferred_speed not in speed_fours]
        comp = committed if committed in comp_fours else max(
            inferred, key=lambda key: (len(roster_ids & CORES[key]), len(roster_ids & FLEX[key])), default=None,
        )
        options = comp_fours[comp] if comp else speed_fours
        mode = preferred_speed if preferred_speed in options or not options else max(options, key=lambda key: len(options[key]))
        # A restricted roster can make a mixed four unavoidable. Keep a legal fallback and one speed plan.
        permitted = options.get(mode) or fours
        eligible = [name for name in roster if any(name in four for four in permitted)]
        decision = self.choose(eligible, observation, seat, agent_id, speed_mode=mode, composition=comp,
                               bring_options=permitted)
        if comp:
            self.lead_reason["reason"] += f" Keep a complete bring-four for {comp}."
        return decision, permitted, mode, comp, None

    def choose(self, roster, observation, seat=None, agent_id=None, *, lead_pool=None, speed_mode=None,
               composition=None, bring_options=None):
        opponent_ids = self._opponent_ids(observation, seat, agent_id) or self.seen_opponent
        scenarios = self._opposing_openings(opponent_ids, roster) if self.guard_opening_pressure else []
        predicted = max(
            (pair for pair in self.openings if set(pair) <= opponent_ids),
            key=self.openings.get, default=None,
        )
        forecast_source = "allspark_history" if predicted else "unknown"
        if predicted is None:
            predicted = next(iter(replay_leads(self.replay_priors, opponent_ids, limit=1)), None)
            if predicted:
                forecast_source = "pokechamp_vgc_replays"
        threats = predicted or opponent_ids
        team = {species_id(name) for name in roster}
        comp = composition or execution_comp(team, self.cards, speed_mode=speed_mode)
        scripts = list(scripted_leads(comp))
        required = REQUIRED_MEMBERS.get(comp, set())
        risk = self._psyspam_lead_risk(set(threats)) if self.guard_psyspam_leads and comp == "COMP-04" and threats else {}
        avoid_psyspam = risk and (risk["counters"] or risk["unsafe_setup"])
        expected_intimidate = any(
            species_id(str(self.cards.get(name, {}).get("ability", ""))) == "intimidate" for name in threats
        )

        def roles(name):
            card = self.cards.get(species_id(name), {})
            attacker, attacks, utility, investment = card_role(card)
            preference = (investment == "special") - (investment == "physical") if expected_intimidate and attacker else 0
            return attacker, attacks, utility, preference

        def score(pair):
            names = {species_id(name) for name in pair}
            if len(required - names) > 2 or (avoid_psyspam and names == PSYSPAM_PAIR):
                return (False, False, False, 0, 0, 0, 0)
            first, second = map(roles, pair)
            record = self.results.get((predicted, tuple(sorted(map(species_id, pair)))), ())
            # Require repeat evidence and shrink small samples toward an even matchup.
            partial = [self.lead_matchups.get((species_id(ally), foe), ()) for ally in pair for foe in threats]
            estimates = [(sum(v) + 5) / (len(v) + 10) for v in partial if len(v) >= 4]
            prior = sum(estimates) / len(estimates) if estimates else 0.5
            learned = (sum(record) + 4 * prior) / (len(record) + 4) if len(record) >= 2 else prior
            danger = sum(max((draft_counter(self.cards[foe], self.cards[ally])[0]
                              for foe in threats if foe in self.cards), default=0)
                         for ally in names if ally in self.cards)
            scripted = names in scripts and danger < 390
            return max(
                (scripted or main[0], scripted, bool(support[2]), learned, main[3], main[1] + support[2], main[1])
                for main, support in ((first, second), (second, first))
            )

        allowed_fours = [set(four) for four in bring_options] if bring_options is not None else None
        pairs = [pair for pair in combinations(lead_pool if lead_pool is not None else roster, 2)
                 if allowed_fours is None or any(set(pair) <= four for four in allowed_fours)]
        scores = {pair: score(pair) for pair in pairs}
        initial = max(pairs, key=scores.__getitem__)
        leads = list(initial)
        lead_pressure = {}
        if scenarios and all(species_id(name) in self.cards for name in initial):
            def pressure(pair, *, outgoing=False):
                names = tuple(map(species_id, pair))
                terrain = "psychicterrain" if any(
                    species_id(str(preset_card(name, self.cards).get("ability") or "")) == "psychicsurge"
                    for name in names
                ) else None
                return [(self._opening_pressure(foes, names, terrain)[:2] if outgoing
                         else self._opening_pressure(names, foes, terrain)[:2], weight)
                        for foes, weight in scenarios]

            def survival(pair):
                estimates = pressure(pair)
                damage = tuple(sum(min(hits[i], 1.5) * weight for hits, weight in estimates) for i in range(2))
                return damage, sum(weight for hits, weight in estimates if max(hits) >= 1), sum(
                    max(hits) >= 1 for hits, _ in estimates
                )

            def threat(pair):
                return sum(min(max(hits), 1.25) * weight for hits, weight in pressure(pair, outgoing=True))

            original_damage, original_risk, original_ko_risks = survival(initial)
            chosen_damage, chosen_risk, chosen_ko_risks = original_damage, original_risk, original_ko_risks
            if original_risk >= .2:
                minimum_risk_gain = .35 if scores[initial][1] else .25
                original_threat = None
                moves = {name: speed_setup(preset_card(name, self.cards)["moves"]) for name in roster}
                opening_sets_speed = speed_mode and any(speed_mode in moves[name] for name in initial)
                for pair in sorted(pairs, key=scores.__getitem__, reverse=True):
                    if (pair == initial or not scores[pair][0] or not all(species_id(name) in self.cards for name in pair)
                            or (moves[pair[0]] & moves[pair[1]] and not scores[pair][1])
                            or (opening_sets_speed and not any(speed_mode in moves[name] for name in pair))):
                        continue
                    damage, risk_share, ko_risks = survival(pair)
                    risk_gain = original_risk - risk_share
                    damage_gain = max(original_damage) - max(damage)
                    # KO risk can saturate when each pair faces a possible double target.
                    if not ((risk_gain >= minimum_risk_gain and damage_gain >= .15)
                            or (risk_gain >= 0 and damage_gain >= .30 and not scores[initial][1])):
                        continue
                    if original_threat is None:
                        original_threat = threat(initial)
                    if threat(pair) < .95 * original_threat and not scores[pair][1]:
                        continue
                    leads = list(pair)
                    chosen_damage, chosen_risk, chosen_ko_risks = damage, risk_share, ko_risks
                    break
            lead_pressure = {"opposing_openers": [pair for pair, _ in scenarios[:3]],
                             "forecast_weights": [round(weight, 3) for _, weight in scenarios[:3]],
                             "scenarios_tested": len(scenarios), "original_leads": list(initial),
                             "original_average_damage_upper": [round(x, 2) for x in original_damage],
                             "chosen_average_damage_upper": [round(x, 2) for x in chosen_damage],
                             "original_ko_risk_openers": original_ko_risks, "chosen_ko_risk_openers": chosen_ko_risks,
                             "original_ko_risk_share": round(original_risk, 3),
                             "chosen_ko_risk_share": round(chosen_risk, 3),
                             "changed_leads": leads != list(initial)}

        lead_score = scores[tuple(leads)]
        self.lead_reason = {"predicted_opposing_leads": list(predicted or ()), "prediction_source": forecast_source,
                            "historical_score": round(lead_score[3], 3),
                            "composition": comp, "scripted_leads": lead_score[1],
                            "exact_samples": len(self.results.get((predicted, tuple(sorted(map(species_id, leads)))), ()))}
        historical_pairs = []
        for pair in pairs:
            exact = self.results.get((predicted, tuple(sorted(map(species_id, pair)))), ())
            if exact:
                historical_pairs.append({"leads": list(pair), "samples": len(exact),
                                         "average_result": round(sum(exact) / len(exact), 3)})
        self.lead_reason["historical_lead_options"] = sorted(historical_pairs, key=lambda row: -row["samples"])[:4]
        reserves = [name for name in roster if name not in leads]
        def reserve_score(name):
            card = self.cards.get(species_id(name), {})
            counter = max((draft_counter(card, self.cards[n])[0] for n in threats if n in self.cards), default=0)
            utility = {species_id(move) for move in card.get("moves", ())} & {
                "protect", "partingshot", "uturn", "tailwind", "trickroom",
            }
            ability = species_id(str(card.get("ability", "")))
            field_flip = ability in {"grassysurge", "psychicsurge", "drizzle", "drought", "sandstream"}
            defense = self._counter_value(card) if self._defense_threat(opponent_ids) else 0
            core_value = 36 if species_id(name) in CORES.get(comp, ()) else 0
            flex_value = 12 if species_id(name) in FLEX.get(comp, ()) else 0
            return counter + 8 * len(utility) + 15 * field_flip + 12 * defense + core_value + flex_value

        setters = set(trick_room_setters(roster, self.cards)) if comp in TRICK_ROOM_COMPS else set()
        needs_setter = bool(setters) and not setters.intersection(leads)
        reserve_ranks = {name: (species_id(name) in required, needs_setter and name in setters, reserve_score(name))
                         for name in reserves}
        reserves.sort(key=reserve_ranks.__getitem__, reverse=True)
        if allowed_fours is not None:
            lead_set = set(leads)
            backs = ([name for name in reserves if name in four] for four in allowed_fours if lead_set <= four)
            reserves = max(backs, key=lambda back: tuple(map(reserve_ranks.__getitem__, back)))
        bring = leads + reserves[:2]
        comp = composition or execution_comp({species_id(name) for name in bring}, self.cards, speed_mode=speed_mode)
        self.lead_reason["composition"] = comp
        self.lead_reason["trick_room_setters"] = trick_room_setters(bring, self.cards)
        self.lead_reason["required_reserves"] = [name for name in reserves[:2] if species_id(name) in required]
        self.lead_reason["reason"] = (
            f"Use the {comp} scripted leads." if comp and self.lead_reason["scripted_leads"]
            else "Lead with the best available pressure and support pair."
        )
        if risk:
            self.lead_reason["psyspam_lead_risk"] = {**risk, "avoid_default_pair": bool(avoid_psyspam)}
        if lead_pressure:
            self.lead_reason["opening_pressure"] = lead_pressure
            if lead_pressure["changed_leads"]:
                self.lead_reason["reason"] += " Preserve opening pressure with a lead that better survives likely double targets."
        if avoid_psyspam:
            if risk["counters"]:
                self.lead_reason["reason"] += f" Avoid the default Psyspam lead into {', '.join(risk['counters'])}."
            else:
                self.lead_reason["reason"] += " Avoid the default Psyspam lead because incoming damage can stop Trick Room."
        if predicted:
            self.lead_reason["reason"] += f" Expected leads: {' and '.join(predicted)}."
        if self.lead_reason["required_reserves"]:
            self.lead_reason["reason"] += f" Keep {' and '.join(self.lead_reason['required_reserves'])} in back to enable the plan."
        return {"type": "select_lineup", "bring": bring, "leads": leads}

    def record_defense_threats(self, foes, match_name):
        if self.directory is None:
            return
        for foe in foes:
            if not isinstance(foe, dict) or not isinstance(foe.get("species"), str):
                continue
            species = species_id(foe["species"])
            if species in self.recorded_threats or foe.get("stat_stages", {}).get("def", 0) < 2:
                continue
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / f"defense-threat-{match_name}-{species}.json"
                path.write_text(json.dumps([species]), encoding="utf-8")
            except OSError:
                continue
            self.recorded_threats.add(species)

    def record_opening(self, observation, match_name):
        if self.directory is None or self.recorded or not isinstance(observation, dict) or observation.get("turn") != 1:
            return
        foes = observation.get("opponent_active_pokemon")
        if not isinstance(foes, list) or len(foes) != 2:
            return
        leads = [foe.get("species") for foe in foes if isinstance(foe, dict)]
        if len(leads) != 2 or not all(isinstance(lead, str) and lead for lead in leads):
            return
        self.opposing_leads = leads
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / f"openings-{match_name}.json").write_text(json.dumps(leads), encoding="utf-8")
        except OSError:
            return
        self.recorded = True

    def record_result(self, outcome, context, decisions, termination_reason, *, policy=PRACTICE_POLICY,
                      terminal_events=(), frozen=False, composition=None):
        if self.directory is None or outcome not in OUTCOME_POINTS:
            return
        lineup = next((row["action"] for row in decisions if row["phase"] == "team_preview"), {})
        match = sha256(context.session_id.encode()).hexdigest()[:20]
        comp = composition or execution_comp({species_id(n) for n in lineup.get("bring", ())}, self.cards)
        composition_pool = ({"composition": comp, **counter_situation(
            comp, self.draft_pool_names, self.drafted, self.seen_opponent)}
            if comp and self.draft_pool_names else {})
        row = {
            "composition_pool": composition_pool, "match": match, "seat": context.seat_position, "policy": policy,
            "support_outcomes": support_outcomes(decisions, context.seat_position, terminal_events),
            "outcome": outcome, "termination_reason": termination_reason, "our_leads": lineup.get("leads", []),
            "opponent_leads": self.opposing_leads, "decisions": decisions,
        }
        previous = completed_records(self.directory, include_experiments=True) if not frozen else ()
        row["learning_summary"] = match_learning_report(row, previous, frozen=frozen)
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"practice-result-{match}-{context.seat_position}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
        return row["learning_summary"]
