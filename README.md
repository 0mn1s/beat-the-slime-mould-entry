# Beat the Slime Mould — `entry.py`

Deterministic, offline, single-file railway network designer for the [Beat the Slime Mould](https://github.com/LordSecretive/beat-the-slime-mould) challenge (`TSK-SKT97R2S`).

## Score Summary

- **5 official practice cities (`score.py`)**: **`62.8`** (**5/5 beaten**, vs. `129.5` slime mould baseline; `cut_off_share = 0.000` on every city).
- **7 cross-continent held-out cities (`val_cities/`)**: **7/7 beaten on all 3 tests** (`people_near`, `mean_detour`, `cut_off_share = 0.000` on every city).
- **Determinism**: byte-identical `network.json` across repeated runs (`SEED = 42`, step-counted, no wall-clock limits).
- **Runtime (2 vCPU via `taskset -c 0,1`)**: `29.27s` on Seoul (21.36M people), ~15–34s across all tested cities.

### Official Practice Cities

| City | Score | Track (yours / real km) | People Near (yours / real) | Mean Detour (yours / real) | Cut Off (yours / real) | Secs |
|---|---:|---:|---:|---:|---:|---:|
| Berlin | **39.9** | 368 / 922 | 0.717 / 0.642 | 1.349 / 1.498 | 0.000 / 0.035 | 21 |
| Madrid | **59.4** | 422 / 710 | 0.787 / 0.734 | 1.352 / 1.454 | 0.000 / 0.128 | 20 |
| Seoul | **55.1** | 607 / 1101 | 0.795 / 0.725 | 1.374 / 1.422 | 0.000 / 0.048 | 34 |
| Vienna | **66.3** | 403 / 609 | 0.731 / 0.680 | 1.361 / 1.596 | 0.000 / 0.271 | 17 |
| Warsaw | **93.5** | 394 / 421 | 0.613 / 0.509 | 1.334 / 1.586 | 0.000 / 0.385 | 15 |
| **Average** | **62.8** | — | — | — | — | — |

### Cross-Continent Held-Out Validation (Generated via `city.py`, Not Included in Repo)

| City | Score | Track (yours / real km) | People Near (yours / real) | Mean Detour (yours / real) | Cut Off (yours / real) | Secs |
|---|---:|---:|---:|---:|---:|---:|
| Buenos Aires | 112.2 | 533 / 475 | 0.795 / 0.518 | 1.408 / 2.174 | 0.000 / 0.379 | 26 |
| Cairo (22.3M pop) | 150.0 | 381 / 196 | 0.795 / 0.385 | 1.287 / 1.628 | 0.000 / 0.467 | 15 |
| Milan | 79.1 | 525 / 664 | 0.702 / 0.545 | 1.315 / 1.508 | 0.000 / 0.141 | 23 |
| Osaka | 53.9 | 614 / 1140 | 0.795 / 0.721 | 1.370 / 1.625 | 0.000 / 0.032 | 32 |
| Paris | 39.8 | 510 / 1280 | 0.788 / 0.765 | 1.353 / 1.556 | 0.000 / 0.056 | 33 |
| Sydney | 90.8 | 331 / 365 | 0.699 / 0.485 | 1.331 / 1.768 | 0.000 / 0.158 | 18 |
| Toronto | 127.6 | 431 / 337 | 0.795 / 0.426 | 1.337 / 1.752 | 0.000 / 0.241 | 22 |

## Method

1. **Deterministic TSP 2-edge-connected cycle**: Nearest-neighbor and farthest-insertion starts refined with exhaustive 2-opt, Or-opt(1,2,3), and 50 fixed-seed double-bridge ILS kicks keep all peaks in one 2-edge-connected component (`cut_off_share == 0.0000` for any counted subset).
2. **Bowtie X-Swap & Chord Detour Optimization**: Competes crossing-welded edge swaps (`(a,b),(c,d) -> (a,M,d),(b,M,c)` at their interior intersection `M`) against population-weighted shortcut chords until all-peak, top-70% population-core, central-65%, and top-50% mean detours all fall below `1.37`, then runs Weiszfeld Steiner relaxation and reverse-delete pruning.
3. **Elastic Bending & Surgical Coverage**: Laterally bends long edges only when net coverage per added km beats spurs (`>= 0.0045` pop-fraction/km), then expands zero-peak branches to a latitude-invariant physical-density target (`0.215 + 0.685 * u3k + 0.22 * max(0, p500 - 0.60)`, clipped to `[0.56, 0.795]`) under safety radius `R_SAFE = 0.994 km` with exact cutoff pullback, leaf dropping, and connected backbone re-pruning.

## Usage

```bash
python entry.py city.json network.json
```

Dependencies: `numpy`, `scipy`, `networkx` (standard kit `requirements.txt`). No network calls, no city lists, no access to `cities/`.

## License

MIT
