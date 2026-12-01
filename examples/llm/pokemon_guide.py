"""Index the supplied VGC strategy guide by preset and composition ID."""
import csv
from pathlib import Path
import re
from collections import Counter


def guide_id(name):
    return "".join(c for c in name.lower() if c.isalnum())


with Path(__file__).with_name("vgc_48_roster_battle_draft_guide-v2.csv").open(encoding="utf-8-sig", newline="") as source:
    GUIDE = {guide_id(row["Pokemon"]): row for row in csv.DictReader(source)}

COMP_IDS = {name: set(re.findall(r"COMP-\d+", row["Recommended_Comp_IDs"])) for name, row in GUIDE.items()}
FIELDS = {
    "battle": ("Main_Job", "Strong_Against", "Weak_Against_Forces_Out"),
    "draft": ("Archetype_Role", "Draft_Priority_And_Synergy", "Recommended_Comp_IDs"),
    "preview": ("Archetype_Role", "Main_Job", "Ideal_Partners"),
}
DENIAL_CORES = [
    ({"pelipper", "archaludon"}, {"ironbundle", "thundurus"}),
    ({"indeedeef", "hatterene"}, {"rillaboom", "gholdengo"}),
    ({"chienpao", "dragonite"}, {"incineroar", "ironhands", "sableye"}),
    ({"kingambit", "tyranitar"}, {"urshifurapidstrike", "greattusk", "ironhands", "sneasler"}),
]


def viable_comps(owned, remaining):
    support = Counter(comp for name in owned for comp in COMP_IDS.get(name, ()))
    available = Counter(comp for name in remaining for comp in COMP_IDS.get(name, ()))
    ranked = sorted(support, key=lambda comp: (-support[comp], -available[comp], comp))
    return [comp for comp in ranked if available[comp]][:2]


def guide_context(names, phase):
    return {GUIDE[name]["Pokemon"]: {key: GUIDE[name][key][:420] for key in FIELDS[phase]}
            for name in sorted(set(names)) if name in GUIDE}



def composition_context(ids, names):
    return [{"id": comp, "relevant_members": [GUIDE[name]["Pokemon"] for name in sorted(names)
                                              if comp in COMP_IDS.get(name, ())]} for comp in ids]
