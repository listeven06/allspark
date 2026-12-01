# PokéChamp methods in Allspark

Allspark adapts the candidate generation, opponent modeling, and minimax evaluation described by Seth Karten, Andy Luu Nguyen, and Chi Jin. The authors evaluated their paper's main results in Pokémon Showdown Gen 9 OU. The upstream repository also includes a VGC doubles player built around `poke_env` and Showdown's battle state. [Paper](https://proceedings.mlr.press/v267/karten25a.html) · [Upstream source reviewed](https://github.com/sethkarten/pokechamp/tree/f5c359e166625bc1d2955aeaf9c90188b1243550)

## What runs in Allspark

- AltruAgent supplies legal pairs of slot actions. The search compares a bounded set drawn from the current ranking, with room for attacks, switches, and setup. Gemini can choose any pair allowed by the original validation.
- The opponent model uses the 48 fixed presets, observed moves, current health, field conditions, and known drafted reserves. A drafted reserve is a possible reply until it is revealed in battle. The search treats coordinated attacks, Protect, and switches as possible replies before ranking each candidate.
- The evaluator uses estimated damage and move order to project turn outcomes. It checks the worst immediate replies and, where a continuation can be estimated, compares a smaller set of next-turn actions. KOs, HP, and tempo contribute to the comparison.
- Gemini receives the verified lineup plan, recent opposing moves, and a compact table of the search results in the same battle request. It chooses the final legal actions. The deterministic fallback can use the search ranking. Forecasts and explanations go to the local match traces.

The search is an approximation. It uses expected damage and a restricted set of replies, and it defers another turn of evaluation when a forced replacement or a newly inflicted status makes the position uncertain. Allspark uses its own fixed preset and match history in place of Showdown ladder usage data. Showdown's server, clients, ladder scripts, dataset, and model adapters are separate upstream tools. The published win rates do not measure performance in AltruAgent's format. [Upstream implementation and benchmarks](https://github.com/sethkarten/pokechamp/tree/f5c359e166625bc1d2955aeaf9c90188b1243550)

## Evaluate without API calls

Run a full local decision trace through both deterministic rankings. `DECISION` is the one-based line number of a battle decision in that JSONL trace.

```sh
python -m examples.pokemon_replay TRACE DECISION --lookahead
```

For a frozen Testing A/B, point `ALLSPARK_BASELINE_MEMORY` and `ALLSPARK_TRAINED_MEMORY` to the same checkpoint and `ALLSPARK_DECISION_LOG_DIR` to a separate results directory. Set `ALLSPARK_COMPARE_BATTLE_SEARCH=1` and `ALLSPARK_LEARN_OPENING_PICK=1`. Clear any other `ALLSPARK_COMPARE_*` mode. Start the listener below and set both seats to **Mine (self-hosted)**. The listener alternates seats and both policies read the same checkpoint for each match.

```sh
python -m agent --match --agent examples.pokemon_benchmark_agent:create_learning_benchmark
```
