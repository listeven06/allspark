"""Summarize high-rated Gen 9 VGC replays as compact Allspark opponent priors."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from examples.llm.pokemon_replay_priors import action_kind
from examples.llm.pokemon_presets import species_id


DATASET = "milkkarten/pokechamp"
REVISION = "b5820ff5d0c8d5e5cec692d55f756b6e5a66a203"
POSITION = re.compile(r"^p[12][ab](?::|$)")


def phase_for(turn):
    return "opening" if turn == 1 else "later"


def replay_events(log):
    if "|gametype|doubles" not in log:
        return [], []
    turn = 0
    occupants = {}
    leads = []
    moves = []
    for line in log.splitlines():
        event = line.split("|")
        if len(event) < 3:
            continue
        if event[1] == "turn" and event[2].isdigit():
            turn = int(event[2])
            if turn == 1:
                leads.extend(tuple(sorted(occupants.get(side + slot, "") for slot in "ab")) for side in ("p1", "p2"))
        elif len(event) >= 4 and POSITION.match(event[2]):
            position = event[2][:3]
            if event[1] in {"switch", "drag", "replace"}:
                incoming = species_id(event[3].split(",", 1)[0])
                if event[1] == "switch" and turn and position in occupants and not any(part.startswith("[from]") for part in event[4:]):
                    moves.append((phase_for(turn), occupants[position], "switch", ""))
                occupants[position] = incoming
            elif turn and event[1] == "move" and position in occupants and not any(part.startswith("[from]") for part in event[4:]):
                target = event[4][:3] if len(event) >= 5 and POSITION.match(event[4]) else ""
                enemy = occupants.get(target, "") if target[:2] != position[:2] and not any(
                    part.startswith("[spread]") for part in event[5:]
                ) else ""
                moves.append((phase_for(turn), occupants[position], species_id(event[3]), enemy))
            elif event[1] == "faint":
                occupants.pop(position, None)
        elif len(event) == 3 and event[1] == "faint" and POSITION.match(event[2]):
            occupants.pop(event[2][:3], None)
    return [pair for pair in leads if all(pair)], moves


def collect(rows, minimum_rating, formats=()):
    allowed = set(formats)
    seen = set()
    counts = Counter()
    leads = Counter()
    moves = defaultdict(Counter)
    targets = defaultdict(Counter)
    actions = defaultdict(Counter)
    for row in rows:
        mode = row.get("gamemode") or ""
        elo = re.match(r"\d+", str(row.get("elo") or ""))
        identity = row.get("battle_id")
        if (not identity or identity in seen or not mode.startswith("gen9vgc") or (allowed and mode not in allowed)
                or not elo or int(elo[0]) < minimum_rating):
            continue
        log = row.get("text") or ""
        pairs, decisions = replay_events(log)
        if not pairs or not decisions:
            continue
        seen.add(identity)
        counts[mode] += 1
        leads.update(pairs)
        for phase, species, move, target in decisions:
            moves[phase, species][move] += 1
            actions[phase][action_kind(move)] += 1
            if target:
                targets[phase, species, move][target] += 1
    return {
        "source": DATASET, "revision": REVISION, "split": "train", "min_elo_band": minimum_rating,
        "matches_by_format": dict(sorted(counts.items())),
        "leads": {"/".join(pair): n for pair, n in sorted(leads.items()) if n >= 2},
        "moves": {"/".join(key): dict(v.most_common(10)) for key, v in sorted(moves.items()) if sum(v.values()) >= 8},
        "targets": {"/".join(key): dict(v.most_common(6)) for key, v in sorted(targets.items()) if sum(v.values()) >= 5},
        "action_kinds": {phase: dict(sorted(v.items())) for phase, v in sorted(actions.items())},
    }


def read_rows(paths):
    for path in paths:
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq

            for batch in pq.ParquetFile(path).iter_batches(columns=["battle_id", "gamemode", "elo", "text"], batch_size=512):
                yield from batch.to_pylist()
        else:
            with path.open(encoding="utf-8") as source:
                yield from map(json.loads, source)


def write_summary(path, summary):
    lines = []
    for key, value in summary.items():
        label = json.dumps(key)
        if isinstance(value, dict) and any(isinstance(row, dict) for row in value.values()):
            nested = ",\n".join(f"    {json.dumps(name)}: {json.dumps(row, ensure_ascii=True)}" for name, row in value.items())
            lines.append(f"  {label}: {{\n{nested}\n  }}")
        else:
            lines.append(f"  {label}: {json.dumps(value, ensure_ascii=True)}")
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="PokéChamp train shards or extracted JSONL rows")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-elo", type=int, default=1600)
    parser.add_argument("--format", action="append", default=[])
    args = parser.parse_args()
    result = collect(read_rows(args.inputs), args.min_elo, args.format)
    if not result["matches_by_format"]:
        parser.error("No eligible replays found. Check the shard, format, and Elo threshold.")
    result["train_shards"] = [f"data/{path.name}" for path in args.inputs if path.name.startswith("train-")]
    write_summary(args.output, result)


if __name__ == "__main__":
    main()
