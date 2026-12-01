| Version | Lost (k), drift 1 | Lost (k), drift 2 | Lost (k), drift 3 | No drift (%) | Recovery (k steps) | Pays off at ≥ (per 1M steps) |
|---|---|---|---|---|---|---|
| NB1 | 38.3 | 109.9 | 152.9 | 79.19 | >500 | – |
| NB2 | 31.2 | 46.0† | 47.4† | 78.25† | >407 | 0.16 |
| NB3 | 40.2 | 48.0† | 48.8† | 69.67† | 384 | 1.74 |
| LinUCB | 201.3† | 188.4† | 163.0 | 71.91† | >500 | never |
| Slow fade | 34.5 | 52.6† | 65.0† | 78.05† | >374 | 0.23 |
| Boost every alarm | 18.7† | 19.5† | 19.1† | 76.47† | 105 | 0.33 |
| Wait-and-recheck rule | 23.4† | 29.3† | 48.5† | 78.05† | >277 | 0.17 |
| Full model (LLM) | 23.5† | 47.4† | 50.5† | 78.05† | >352 | 0.19 |

Forest, seeds 0-9. Lost = correct answers lost (thousands) in the 500k steps after each drift; no drift = whole-run accuracy. Pays off at = changes per 1M steps above which the version beats NB1.
† = clearly different from NB1 (seed-paired).
