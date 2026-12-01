# Draft captions (figures and tables), Nov 24

Terms used here are defined once in the Setup section (OUTLINE §3). Versions:
- **NB1, NB2, NB3**: the base paper's neural bandits.
- **Slow fade**: NB1 whose weights fade back toward their initial values at a fixed slow rate (1/987k steps on MIND, 1/1M on
  Forest Cover).
- **Boost every alarm**: slow fade plus a Page-Hinkley alarm on NB1's prediction error; every alarm fades fast (1/20k) for 20k
  steps.
- **Wait-and-recheck rule**: on an alarm it waits 3k steps and fades fast only if the drop is still there.
- **Full model (LLM)**: slow fade plus the alarm plus an LLM controller (Claude Haiku) that decides on each alarm: no change,
  recheck, or fade faster for a while.
- **LLM looks later**: the full model, but its first look comes 3k steps after the alarm.
- **LLM with category check**: looks later, plus it may first explore other arms for 3k steps.
- Ablation-only versions (Fig 4): **LLM on a timer** = the full model with no alarm (the LLM looks on a fixed schedule);
  **extra exploration** = the full model whose LLM may also raise NB1's exploration rate (γ 0.005 → 0.2) for a while.
- A *change* is a planted category **shift** on MIND or a label-rotation **drift** on Forest Cover.

**Figure 1.** Replication on Forest Cover. Cumulative regret (Σ of 0.93 − reward, the base paper's reference) against step;
mean over seeds 0–9, band ± 1 SD. Top: no drift. Bottom: the class labels rotate every 500k steps (dotted lines). In the base paper's figure, NB2 and NB3 also end far below Random (it does not plot NB1). Under drift, NB1's regret grows faster after each drift: the
gap this paper targets.

**Figure 2.** NeuralBandit++. NB1 picks an arm; its weights fade slowly back toward their initial values, so old knowledge is
forgotten gradually. A Page-Hinkley alarm watches NB1's surprise (reward minus prediction). On an alarm, a controller (the
wait-and-recheck rule or the LLM) decides whether to fade faster for a while.

**Figure 3.** After a change: NB1, NB2 and the full model's 10k-step moving average with the change, divided by the same seeds'
run without it (mean of seeds 0–9; 1.0 = no damage; dotted line = 0.95, the recovery level). Top: MIND, planted category shifts.
Bottom: Forest Cover, label rotations. Panels show the first 200k (MIND) and
450k (Forest Cover) steps of the 500k window Tables 1–2 count. The simpler versions are in Tables 1–2 and Fig. 4. A ratio below 1
before a change is damage left over from the previous one.

**Figure 4.** What each piece contributes (MIND, seeds 0–9). Green: clicks saved per shift (mean of shifts 1–3). Red: clicks
lost in a normal week (no shift). Each row compares two versions (in brackets). Error bars ± 2 SE over seed-paired differences;
faded = not clear. Right of zero is good for green (more saved) and bad for red (more lost). The controller row removes the alarm
and the controller together (full model vs slow fade).

**Figure 5.** The improved LLM versions (Section 8; new seeds 10–19, different runs from Tables 1–2). One dot per seed and change
1–3; horizontal line = mean; orange = the rule, black = the LLM versions. Left: MIND, clicks lost per shift. Right: Forest Cover, correct answers lost per drift (thousands). In seed-paired tests (Table 3) no Forest Cover difference is clear.

**Replication accuracies (repo only, not a paper table; key numbers in §3 text, user Nov 25).** Replication on Forest Cover, seeds 0–9. Accuracy over the last 100k steps (the base paper's measure; mean ± SD).
Total regret over all 2.25M steps. The base paper reports no stationary number for NB1. Table 2's no-drift accuracy is over the
whole run instead (NB1 79.19%), so it is lower than the last-100k number here (82.0%).

**Table 1.** MIND, seeds 0–9. Lost = clicks lost in the 500k steps after each planted shift, vs the same seed's run without
shifts. Normal week = click rate on the real week (no planted shifts). Recovery = steps from the start of the dip until the 10-seed mean
curve is back above 95% of the no-shift run for 10k steps, averaged over shifts 1–3. Pays off at = shifts per 1M steps above which the version beats NB1 overall. † = clearly different from NB1
(seed-paired, beyond 2 SE). Negative lost = the version did better than its no-shift run in that window. LinUCB's −2,546 at shift 1 (†) is an artifact: its
no-shift run did worse in that window (it handled a natural news spike badly), not good adaptation.

**Table 2.** Forest Cover, seeds 0–9. As Table 1, but lost = correct answers (thousands) after each drift, and no drift =
whole-run accuracy without drift. "> X" = the mean curve was not back by the end of the window at one or more drifts (a lower bound). The slow fade, the rule and the LLM share one no-drift accuracy: the latter two never faded faster without drift (§7). Drift 4 is left out: only 250k steps
remain before the run ends.

**Table 3.** The LLM versions compared (MIND, new seeds 10–19). First-named version minus second, mean ± 2 SE; bold = clearly
different (seed-paired). Lost = clicks lost per shift: negative = fewer lost. Normal week = click rate in percentage points:
positive = higher. On Forest Cover no comparison was clearly different at any drift or without drift.

**Appendix A.** Sliding window vs gradual forgetting on MIND (seeds 0–9). Each point is one setting: the window length, or the
fade's time scale (k steps). The slowest fades (493k, 987k) keep NB1's click rate while losing far fewer clicks per shift; faster
fades trade click rate for speed. Every window shown costs 2.0–2.7 points of click rate; windows above 99k are left out because the dead-arm trap distorts their losses. A window's negative loss means its no-shift
run did worse than its shifted run in that window (the window's own instability), not good adaptation.
