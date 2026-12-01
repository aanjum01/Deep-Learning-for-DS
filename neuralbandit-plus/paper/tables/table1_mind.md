| Version | Lost, shift 1 | Lost, shift 2 | Lost, shift 3 | Normal week (%) | Recovery (k steps) | Pays off at ≥ (per 1M steps) |
|---|---|---|---|---|---|---|
| NB1 | 3,443 | 5,544 | 6,180 | 45.97 | 56 | – |
| NB2 | 3,129 | 6,017 | 6,515 | 45.62† | 60 | never |
| NB3 | 3,186 | 14,238† | 13,894† | 43.57† | 108 | never |
| LinUCB | -2,546† | 24,288† | 29,487† | 44.72† | 157 | never |
| Slow fade | 2,552† | 3,171† | 3,794† | 45.97 | 23 | 0.05 |
| Boost every alarm | 1,932† | 3,195† | 1,884† | 45.74† | 16 | 0.85 |
| Wait-and-recheck rule | 2,424† | 2,467† | 3,180† | 45.87† | 17 | 0.42 |
| Full model (LLM) | 2,087† | 2,760† | 2,965† | 45.88† | 19 | 0.38 |

MIND, seeds 0-9. Lost = clicks lost in the 500k steps after each shift; normal week = real-week click rate. Pays off at = changes per 1M steps above which the version beats NB1.
† = clearly different from NB1 (seed-paired).
