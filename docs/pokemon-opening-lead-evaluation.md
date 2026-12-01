# Pokémon opening lead evaluation

The December 1, 2026 evaluation favored the previous Psyspam guard over the broader opening-pressure rule. The broader rule should stay off for game day until a narrower version wins a controlled comparison. Commit `6210fe6` enables the broader rule by default, so the game-day configuration still needs to be updated.

## What we tested

Both agents were deterministic smoke agents with the same frozen history of 393 seat records across 197 matches. Both used the existing Psyspam guard. The candidate also considered up to three likely opposing lead pairs and could replace its preferred lead to reduce the estimated risk of a turn-one KO. The candidate played 25 games from each seat. Each game supplied one result per policy, and neither policy learned from the evaluation games.

The table covers the first 50 completed Pokémon games in the benchmark order. The listener picked up one extra game, which the baseline also won. A separate Werewolf assignment was outside the benchmark and did not enter the results. The benchmark made zero Gemini API calls.

| Metric | Opening-pressure candidate | Previous Psyspam guard |
| --- | ---: | ---: |
| Wins out of 50 | 17 | 33 |
| Turn-one KOs conceded | 15 | 11 |
| Wins when the candidate changed its lead | 10 of 26 | 16 of 26 |
| Wins when the candidate kept its original lead | 7 of 24 | 17 of 24 |
| Turn-one KOs conceded when the candidate changed its lead | 4 | 5 |

## What the logs showed

- The actual opposing lead appeared on the candidate's shortlist in 12 of the 26 games where it changed its lead. In game 1, it replaced Chien-Pao + Dragonite with Chi-Yu + Archaludon. The opponent brought Iron Treads + Tornadus, a pair outside the shortlist. Chi-Yu fainted on turn one.
- When the rule changed the lead, the candidate conceded one fewer turn-one KO than the baseline across those games, yet lost 16 of 26. Opening survival by itself was a weak proxy for a good lead. The 7–17 split in games where the candidate kept its lead also shows why the full win gap cannot be assigned to the replacement rule.
- The preceding Psyspam-only test finished 23–27 in its first 50 games. Replaying the same draft positions confirmed that the guard changed two leads, with one win and one loss. The old policy led Hatterene + Indeedee-F three times in that batch and lost all three, so the original matchup concern is still worth investigating.

## Where to resume

Test incoming damage as a tiebreaker between leads that already threaten the opposing roster or have a credible setup plan. Evaluate the same drafted rosters with seats swapped. Track the opponent's actual lead, which lead changes the rule caused, turn-one KOs conceded, and match wins. Keep the frozen history and battle policy identical across the variants.
