# PokéChamp methods in Allspark

Allspark adapts the candidate generation, opponent modeling, and minimax evaluation described by Seth Karten, Andy Luu Nguyen, and Chi Jin. The authors evaluated their paper's main results in Pokémon Showdown Gen 9 OU. The upstream repository also includes a VGC doubles player built around `poke_env` and Showdown's battle state. [Paper](https://proceedings.mlr.press/v267/karten25a.html) · [Upstream source reviewed](https://github.com/sethkarten/pokechamp/tree/f5c359e166625bc1d2955aeaf9c90188b1243550)

## What runs in Allspark

- AltruAgent supplies legal pairs of slot actions. The search compares a bounded set drawn from the current ranking, with room for attacks, switches, and setup. Gemini can choose any pair allowed by the original validation.
- The opponent model uses the 48 fixed presets, observed moves, current health, field conditions, and known drafted reserves. A drafted reserve is a possible reply until it is revealed in battle. The search treats coordinated attacks, Protect, and switches as possible replies before ranking each candidate.
- The evaluator uses estimated damage and move order to project turn outcomes. It checks the worst immediate replies and, where a continuation can be estimated, compares a smaller set of next-turn actions. KOs, HP, and tempo contribute to the comparison.
- Gemini receives the verified lineup plan, recent opposing moves, and a compact table of the search results in the same battle request. It chooses the final legal actions. The deterministic fallback can use the search ranking. Forecasts and explanations go to the local match traces.

The search is an approximation. It uses expected damage and a restricted set of replies, and it defers another turn of evaluation when a forced replacement or a newly inflicted status makes the position uncertain. Showdown's server, ladder scripts, and model adapters are separate upstream tools. The published win rates do not measure performance in AltruAgent's format. [Upstream implementation and benchmarks](https://github.com/sethkarten/pokechamp/tree/f5c359e166625bc1d2955aeaf9c90188b1243550)

## Replay data and a changed roster

Allspark includes aggregate tendencies from 514 rated Gen 9 VGC Regulation G replays from the PokéChamp training split, including four best-of-three games. The Elo bands start at 1600. These are Showdown games with team selection and variable sets. Use their opening pairs, move frequencies, and target tendencies to inform opposing reply forecasts. Continue using Allspark matches for draft outcomes and live game decisions. [Dataset revision](https://huggingface.co/datasets/milkkarten/pokechamp/tree/b5820ff5d0c8d5e5cec692d55f756b6e5a66a203)

Once the server reveals a complete card that contradicts the saved team sheet, Allspark stops using the saved sheet to fill in unconfirmed presets for that match. Live cards and server options govern legality. Where an opposing set is incomplete, the agent can consider up to two replay-based moves with known mechanics as unconfirmed replies. It uses general doubles tendencies if the replay sample lacks evidence for that species. No raw replays or usernames are needed at runtime.

To rebuild the aggregate, use the `train_shards` listed in `examples/llm/pokemon_vgc_replay_priors.json` from the pinned dataset revision. Install PyArrow for Parquet input and pass the local files to the importer. The importer also accepts JSONL rows with `battle_id`, `gamemode`, `elo`, and `text`.

```sh
python -m scripts.build_pokechamp_priors --min-elo 1600 --output examples/llm/pokemon_vgc_replay_priors.json TRAIN_SHARD ...
```

## Evaluate without API calls

Run a full local decision trace through both deterministic rankings. `DECISION` is the one-based line number of a battle decision in that JSONL trace.

```sh
python -m examples.pokemon_replay TRACE DECISION --lookahead
```

For a frozen Testing A/B, point `ALLSPARK_BASELINE_MEMORY` and `ALLSPARK_TRAINED_MEMORY` to the same checkpoint and `ALLSPARK_DECISION_LOG_DIR` to a separate results directory. Set `ALLSPARK_COMPARE_BATTLE_SEARCH=1` and `ALLSPARK_LEARN_OPENING_PICK=1`. Clear any other `ALLSPARK_COMPARE_*` mode. Start the listener below and set both seats to **Mine (self-hosted)**. The listener alternates seats and both policies read the same checkpoint for each match.

```sh
python -m agent --match --agent examples.pokemon_benchmark_agent:create_learning_benchmark
```

Use `ALLSPARK_COMPARE_REPLAY_PRIORS=1` in place of `ALLSPARK_COMPARE_BATTLE_SEARCH=1` to compare the same battle search with and without the external data.

## Evaluate both versions with Gemini

Set `OPENAI_MODEL` to the Gemini model for both seats. Point `ALLSPARK_BASELINE_MEMORY` to one frozen checkpoint and `ALLSPARK_DECISION_LOG_DIR` to a separate directory. Use the Gemini benchmark listener below with both Testing seats set to **Mine (self-hosted)**. It alternates which seat gets the PokéChamp search and replay data. Both seats use the same model and checkpoint and save labeled, frozen results. Compare decision timeouts and fallbacks along with wins.

```sh
python -m agent --match --agent examples.pokemon_benchmark_agent:create_gemini_pokechamp_benchmark
```

## Play against the agent yourself

From the repository, start the following Testing listener in one terminal. Start the controller in a second terminal from the same directory. Select **Mine (self-hosted)** for both seats. You play seat 1 by default. Set `ALLSPARK_HUMAN_SEAT=2` in the listener terminal to play seat 2. Use one match at a time when entering moves by hand.

```sh
python -m agent --match --agent examples.pokemon_human_practice
```

```sh
python -m examples.pokemon_human_practice
```

Enter a number for draft picks, four numbers with your leads first at team preview, and one option number per slot each battle turn. The controller uses the existing Testing timer and falls back to a legal bot decision if input expires. Both seats use the local match log directory, and the next practice or Gemini match can learn from completed decisions and outcomes. The opponent uses the deterministic battle search and replay priors. This workflow makes zero model API calls and runs only in Testing.
