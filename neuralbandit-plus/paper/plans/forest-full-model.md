# Forest Cover — the full model on the base paper's own experiment

**Status: DONE (2026-11-23).** Approved rev. 4 (user, 2026-11-22); built, calibrated and run (100 main runs, Nov 22–23). Results, claim verdicts and the paper checklist: RESEARCH_LOG §8 "Forest Cover full model RESULTS" and §5 (Nov 23 checklist). Boost-size follow-up (F4): skipped (user, Nov 23). Rev. 1 after the design discussion (F1–F10);
revs. 2–4 apply three fresh-context reviews (18, 19 and 13 findings), each checked against the code and data, and the user's
decisions on them.
Order: build → `/simplify` + `/code-review` → tests → reproduction check → MIND spike re-check → calibration on stationary Forest
(held-out seeds) → prompt filled in and shown in chat → format check → rehearsal → claims pre-registered in RESEARCH_LOG →
**CHECKPOINT** → 100 main runs (stationary first, then drift) → tables, figures → report.

**Plain names** (labels as on MIND, so scripts and tables line up):
- **Slow fade** (`NB1-Fade_<rate>`) = NB1 + gradual forgetting at the Forest base rate; no alarm.
- **Boost on every alarm, strict** (`NB1-Ctrl_A`) = slow fade + Page-Hinkley alarm at the 10% budget; every alarm boosts.
- **Boost on every alarm, sensitive** (`NB1-Ctrl_B`) = the same at the 30% budget.
- **Wait-and-recheck** (`NB1-Ctrl_BR`) = sensitive alarm; looks again after 3k steps and boosts only if NB1's overall surprise over
  the last 3k steps is still below the 20k before them by more than 2 SE (`recheck_rule`, not per arm).
- **Full model** (`NB1-LLM_C`) = sensitive alarm + Claude Haiku 5.5 (effort high); may look again.
- **Stationary** = Forest Cover with no drift (E1). **Drift** = classes rotate 1→2→…→7→1 every 500k steps (E2).

## 1. Goal and why

Run NeuralBandit++ on the base paper's own drift experiment and compare it with NB1, NB2, NB3 and LinUCB (professor, Nov 20:
"testing on Forest Cover will strengthen the comparison with the original paper").

Facts this plan rests on (checked Nov 21–22 against the saved runs and the paper's text; rechecked by two reviewers):
- **NB1 stalls on Forest drift (loss of plasticity).** Accuracy, 10-seed mean, last 50k block of each 500k segment
  (`results/raw/phase3_{stationary,drift}/NB1`): before drift 1 77.7%; after drifts 1 / 2 / 3 / 4: stationary
  79.7 / 81.0 / 81.7 / 82.0, drift **75.5 / 61.2 / 53.3 / 54.3**. NB2 with drift: 76.2 / 75.4 / 75.6 / 69.6 (`phase4_drift`).
- **Correct answers lost per drift** (`results/forest_e2_recovery.csv`): NB1 38.3k / 109.9k / 152.9k / 77.5k (drift 4 has only
  250k steps), NB2 31.2k–47.4k, NB3 33.6k–48.8k, LinUCB 129.7k–201.3k. Under the 95% stopwatch only NB2 (drift 1, 220k from the
  dip) and NB3 (drifts 1–3: 339k / 369k / 443k) ever recover; NB1 and LinUCB never do.
- **The paper's "75k–350k"** (p. 7): "Models selection algorithms need between 75.000 and 350.000 in the worst case to stabilize
  at each drift" — about **NB2/NB3**, read from regret curves, no criterion given. Our full model is built on NB1.
- **NB1 learns more slowly on Forest:** 95% of its 450–500k level after ≈ 135k steps (MIND-large ≈ 14k); 90% after ≈ 37k
  (MIND ≈ 12k); 10k-step trailing mean on the saved 10-seed mean curves (`phase3_stationary/NB1`, `phase5c_mind_e3/NB1`).
- **Speed on Forest** (one core, 20–30k steps, Nov 21–22): plain NB1 ≈ 57–60 µs/step; fade ≈ 145 µs; controller class with PH
  fed ≈ 150–165 µs (100 hidden units × 7 arms faded every step). Under 8 parallel jobs the saved NB1 runs went up to ≈ 3× slower
  than alone (`phase3_*_summary.csv`: 5,236–15,946 steps/s per job), so a controller run takes up to ≈ 18 min in parallel (8 cores,
  4 performance).

## 2. Design (decided with the user, Nov 21–22)

- **F1 Settings:** re-fit only what has a fitting procedure, on stationary Forest with held-out seeds; keep fixed design choices.
  Same treatment as the Forest baselines (LinUCB α and NB1's size and learning rate were tuned on stationary Forest, seeds
  100–102, 500k steps; NB2/NB3 use the paper's settings). Nothing is fitted on drift data (firewall). Every hyperparameter is
  written in the configs (incl. `d: 94`).
- **F2 Base fade = MIND's own rule.** Candidates 1/100k, 1/250k, 1/500k, 1/1M — all slower than the slowest boost (1/50k), because a
  boost *replaces* the base rate (`_decide`), so every "forget faster" action really is faster. Plain NB1 runs as a reference, not
  a candidate. Stationary Forest, seeds 100–102, 2.25M steps, NB1 C = 100, λ = 1, γ = 0.005 (Phase 3). Pick: **best whole-run
  accuracy, 3-seed mean; exact ties → the faster fade** (MIND's 6b2 rule; expected to be the slowest, 1/1M ≈ MIND's 1/987k). The
  table also reports each fade's seed-paired difference from plain NB1, so the paper can say whether faster fades were free.
- **F3 Alarm thresholds: MIND's 6c procedure in full.**
  (a) Record NB1's surprise (reward minus the chosen arm's output, before the update) on stationary Forest, seeds 100–102 in
  parallel, 2.25M steps, at the F2 base fade.
  (b) Replay Page-Hinkley offline over the 25-value grid 10–2000 (geometric, rounded to 0.1), a 20k boost after each alarm (PH
  not fed), then a fresh PH. Strict = smallest value with boosted share ≤ 10% on every seed; sensitive = ≤ 30%. If no value
  qualifies, extend upward with the same spacing until the first that does; if the smallest already qualifies, extend downward
  until the first that fails and take the value above it.
  (c) **Confirm with real runs:** boost on every alarm at both thresholds, same seeds and length; boosted share from
  `scripts/llm_report.py runs`. If a real run is over budget, take **the next larger value that also qualifies offline on every
  seed** (the share is not monotone in λ: MIND's table has 9.7% at 219.9 but 19.3% at 274.2) and confirm again.
  Outputs in `results/raw/forest_full_measure/` and `results/forest_full_measure.csv`; MIND's `phase6c_measure` files are never
  read or overwritten.
  **Disclosure:** the 30% budget is a per-step rate (≈ one alarm per 67k steps, as MIND's calibration); on MIND-large the
  sensitive alarm realised only 7–10% boosted, so on Forest it may be up to ≈ 3× busier (≤ ≈ 33 boosts per run). The strict
  version shows the alternative.
  **If strict = sensitive** (the share is a step function of λ, so both budgets can pick the same value): that rule runs once and
  is reported as both; "the LLM helps" is judged against the two distinct no-LLM rules; strict vs sensitive is reported as "no
  difference by construction".
- **F3b Warm-up (user, Nov 22, after the calibration replay; disclosed):** on stationary Forest the alarm fired once in the first
  ~3,000 steps of every run (steps 520–2,949, at every threshold from 30.2 to 426.5): NB1's start-up learning, not a change in the
  data. MIND never did this (first alarms ≈ 18k on MIND-small, ≈ 200k on MIND-large). So on Forest PH ignores the first **23,000
  steps** (= the LLM's own 3k + 20k windows, not a tuned number; `warmup` param, default 0 = MIND unchanged); the thresholds are
  re-picked by replaying the saved surprise from step 23,001. Chosen from stationary data only (firewall-safe). Without it every
  Forest controller's first action would answer start-up noise, and the LLM's first look would have a near-empty "before" window.
- **F4 Boost sizes and LLM windows unchanged** (user, Nov 21): rule boost 1/20k for 20k; LLM menu no change / 10k / 20k / 50k (each
  ≈ 63% pull) / recheck 3k; windows recent 3k, before 20k, ≥ 30 plays per arm. Disclosure carried over from 6c: the menu was
  fixed after MIND's fixed-fade planted-shift results were known. A boost-size follow-up on Forest (≈ half a day) is decided
  after the main results and would be **descriptive only** (never used to choose settings).
- **F5 Versions (5):** slow fade; boost on every alarm, strict; boost on every alarm, sensitive; wait-and-recheck; full model —
  MIND's four controllers, so each question has a pair that changes one thing. Baselines reused from saved runs (Random, LinUCB
  `phase2_*`; NB1 `phase3_*`; NB2, NB3 `phase4_*`; seeds 0–9, 2.25M steps; same data order per seed). Ablations stay on MIND.
- **F6 Forest prompt = a domain swap of `controller_v3.txt` that hides the dataset** (Appendix A). The alarm paragraph, actions and
  63% paragraph are word for word; the field list keeps its structure and field names, with domain words swapped. The LLM is not
  told the dataset (no feature description: 94 binary features + 7 classes would fingerprint Covertype, a known drift benchmark)
  or anything about the experiment's design (shuffled, looped, no real events, rotation, timing).
  **Check:** the LLM's `reason` texts (format check and main runs) are searched, case-insensitive, for "forest", "cover type",
  "covertype", "covtype", whole-word "UCI" (`\bUCI\b`), "benchmark", "rotat"; every real hit is reported and the LLM result is
  flagged as possibly informed by recognising the dataset. **Limitation (disclosed):** the per-arm play shares the LLM sees
  roughly track Covertype's class mix (36.5% / 48.8% / 6.2% / 0.5% / 1.6% / 3.0% / 3.5%), so recognition cannot be fully ruled
  out by a word search.
- **F7 Short-lived line; rules fixed before any Forest number is seen.**
  - **Spike check:** stationary Forest, seeds 100–109, 2.25M steps, sensitive alarm, a probe that never boosts, at the F2 base
    fade; per-step surprise saved (§4).
  - **Surprise dip** (to be added to `scripts/check_spikes.py`): per alarm, before = the 20k steps before the recent 3k;
    threshold = mean(before) − 2 · SD(before, ddof 1) / √3000; duration = steps until the first trailing-3k window ending at or
    after the alarm is ≥ threshold, searched up to 100k. **Correct-rate dip:** the script's existing rule (p − 2·√(p(1−p)/3000)).
  - **Validation (calm MIND data, firewall-safe):** re-run MIND-small's spike check (seeds 100–109, as `phase6d_spike_check`,
    new config name) with the surprise saved. Pass = alarm steps identical to `results/raw/phase6d_spike_check` (the save option
    changes nothing), median surprise dip exactly 0 and max exactly 8,671 (75th ≈ 5.3k and 90th ≈ 8.3k reported; the scratch
    run's exact SE was not recorded). If it fails, stop and discuss before any Forest [N].
  - **[N] = the smallest multiple of 5,000 that is ≥ the longest surprise dip among those that recover within 100k, and at least
    5,000** (reproduces MIND: 8,671 → 10,000). Dips that never recover and alarms in the last 100k of a run (censored) are
    reported separately. **"It is often already over by the time the alarm
    fires"** is kept only if the median surprise dip is 0 (MIND's reason). Also reported: arms chosen ≥ 30 times in each alarm's
    recent window (input to the "LLM with category check" plan) and alarms per run (→ cost).
- **F8 Measures:** main = correct answers lost per drift window (vs the same method's stationary run), the 95% stopwatch in both
  kinds (from the dip, from the drift), the Phase 5d "adapts better" verdicts, as `make_recovery.py forest`. Plus, only for the
  side-by-side with the paper, the **rough Phase 4 measure** for every method: on the 10-seed mean curve, 10k trailing average;
  reference = mean of the 100k steps before the drift; time = steps from the drift until the average is back within 2 points
  **after first falling below**; "0" if it never falls below; "not back" if not back before the next drift (reproduces the log:
  NB2 249,196 / 294,457 / 166,789; NB3 348,713 / 239,961 / 169,266). Labelled as ours. Stationary: whole-run accuracy and the
  paper's last-100k rate.
- **F9 Statistics:** the claims (F10) are judged on **10-seed, seed-paired differences, 2 × SE = "clear"**, as 6d's pre-registered
  claims. The unpaired verdict files are still produced; 6f decides which test the paper's tables use (RESEARCH_LOG §8, "open
  decision for 6f"), with the flip table — **6f's choice changes only the tables, never the Forest claim verdicts.**
  **Power** (saved runs, 2 × SE of answers lost per drift, drifts 1 / 2 / 3): NB1 8.9k / 44.6k / 41.5k; NB2 6.1k / 9.4k / 8.5k.
  A claim against NB1 at drifts 2–3 needs a difference of roughly 40k+ (NB1's outcome varies widely by seed; NB1 itself loses
  110k / 153k there), so only a large real gain registers.
- **F10 Questions and claims (pre-registered).** "Answers lost" = correct answers lost per drift window; "stationary accuracy" =
  whole-run accuracy on the stationary run (as MIND's whole-week click rate). Every claim must hold **at each of drifts 1, 2 and
  3** (judged separately, never averaged); drift 4 (250k steps) is reported but not in any claim.
  1. **Forgetting alone:** the slow fade "fixes NB1's stalling" if it loses clearly fewer answers than NB1 at each of drifts 1–3
     (seed-paired); otherwise reported per drift as "clearly fewer / no clear difference / clearly more".
  2. **Beats the paper's methods:** the full model vs NB1, NB2, NB3 and LinUCB, each separately, with the guard of the Phase 5d
     rule, seed-paired (same seeds, same data order): **"better"** at a drift if it loses clearly fewer answers **and** has no
     clear drop in total correct answers in that drift window; fewer lost but clearly fewer total = **"trades performance for
     robustness"**; clearly more lost = "worse"; otherwise "no clear difference". "Beats X" = "better" at each of drifts 1–3.
  3. **Stationary cost** (no drifts): each version's stationary accuracy vs plain NB1 and vs the slow fade, reported as "clear
     drop / no clear difference / clear gain" (seed-paired).
  4. **"The LLM helps"** (6d D21) if, against **each** no-LLM rule, it (a) loses clearly fewer answers at each of drifts 1–3 with no
     clear stationary drop, or (b) has clearly better stationary accuracy with no clearly larger loss at any of drifts 1–3.
     **"Worse"** (as 6d) if clearly more answers lost at any of drifts 1–3 or a clear stationary drop; otherwise **"matched"**.
  5. **Stricter alarm / waiting** (descriptive, paired table, no verdict): boost on every alarm, strict vs sensitive; boost on
     every alarm vs wait-and-recheck, both sensitive.

  **"The controller helps"** (6c R3, 6d) if **any** of the four controllers loses clearly fewer answers than the slow fade with
  no clear stationary drop. Disclosed: "any of four controllers" is a multiple comparison; requiring all three drifts limits it.

## 3. Steps

1. **Build** (§4). Tests; `/simplify` + `/code-review`.
2. **Reproduction check (one-off):** on Forest drift, seed 0, the fade class with ρ = 0 and the controller class with ρ = 0 and an
   alarm that never fires both reproduce the first 300k steps of saved `phase3_drift/NB1_seed0` bit for bit.
3. **MIND spike re-check** (F7 validation): 10 MIND-small runs, ≈ 15 min.
4. **Fade calibration** (F2): 15 runs, ≈ 40 min → base fade.
5. **Alarm calibration** (F3): 3 surprise runs in parallel + offline replay, ≈ 20 min; 6 confirmation runs, ≈ 20 min.
6. **Spike check** (F7): 10 runs, ≈ 35 min → [N], the "already over" sentence, arms per window, alarms per run. Logged in
   RESEARCH_LOG before any LLM run.
7. **Prompt** filled in and shown **in full in chat** for approval; checked to contain no "[" left; frozen; sha256 logged.
8. **Cost projection:** (alarms per run without boosts × 2 looks × 20 full-model runs + format-check and rehearsal calls) ×
   $0.0009 per call (a conservative bound: Haiku high-effort calls so far average $0.00073, 1,869 calls; the $0.0009 mean includes
   50 Sonnet calls). Calm-data alarms only; drift-induced looks add a few. If the project total would pass the $15 stop, stop and
   ask.
9. **Format check:** full model on stationary Forest, seeds 100–101, 500k steps: every answer valid; labels, actions and reasons
   read; the dataset-name search (F6). If it fails, fix only the format → new prompt version shown in chat (MIND D14: nothing is
   tuned on its behaviour).
10. **Rehearsal** (seed 100, 400k steps, drift every 100k vs its stationary twin, all 5 versions; **stationary twin first**):
    pipeline check only — pairs identical before the first drift, every output produced, the rehearsal recovery setup runs. Never
    used for choices.
11. **Pre-register** the claims (F10), the power statement (F9) and the settings found (F2, F3, F7) in RESEARCH_LOG. **CHECKPOINT**
    with the user.
12. **Main runs:** 5 versions × seeds 0–9; **all 50 stationary runs first, then the 50 drift runs** (the answer cache loads once per
    process, so the drift runs replay their stationary twin's answers before 500k). ≈ 3.9 h + LLM wait (≈ 6 s per call).
    *(Nov 22, measured: fade runs took 28–31 min each with 8 in parallel, so ≈ 6 h.)*
13. **Report:** recovery table and figure, verdicts (unpaired), the paired claims table, rough paper measure, stationary table;
    `scripts/llm_report.py` cost, runs (looks, rechecks, boosts per run) and labels (`--shifts 500000 1000000 1500000 2000000`);
    regenerated Figure 1 regret plot; RESEARCH_LOG results.

Total compute ≈ 6 h, all in the background. *(Nov 22: ≈ 8 h with the measured fade-run times.)*

## 4. Files

| File | Change |
|---|---|
| `llm/prompts/controller_forest_v1.txt` | new (Appendix A; [N] and the "already over" sentence filled in at step 7) |
| `algorithms/neuralbandit.py` | option to save the per-step surprise in the controller's diagnostics (probe runs only; 2.25M float32 ≈ 9 MB per run; results/raw is gitignored) |
| `scripts/measure_ph.py` | Forest option: NB1 C = 100, λ = 1, 7 arms, ρ = the F2 result, 2.25M steps, seeds in parallel, own paths; the F3 grid-extension rule; prints strict and sensitive. MIND path and outputs unchanged |
| `scripts/check_spikes.py` | config/dir argument, output CSV named after it (`results/<config>_alarms.csv`); surprise-dip timing (F7); arms per alarm window |
| `scripts/make_recovery.py` | setups `forest_full` (stem `forest_full_e2`) and `forest_full_trial` (length 100,000, stem `forest_full_trial`); the new fade label added to `LEARNERS` (the controller labels exist already); the rough Phase 4 measure; the paired claims table (pairs from F10; answers lost and total correct answers at drifts 1–4; whole-run stationary accuracy; mean, 2 SE, verdict) — `llm_report.py components` is MIND-only and is not reused |
| `scripts/forest_checks.py` | new, small: the step-2 reproduction check; the F2 pick table (3-seed means, tie rule, seed-paired differences from plain NB1); the F6 dataset-name search over the cached `reason` texts |
| `configs/mind_spike_recheck.yaml`, `configs/forest_full_{fade_cal,measure_confirm,spike_check,format_check,trial,trial_noshift,stationary,drift}.yaml` | new; `stationary`/`drift` names let `make_figures.py` regenerate Figure 1; run-order comments; `d: 94` |
| LLM caches | `results/llm_cache/forest_full_{format,trial_noshift,trial,stationary,drift}/` (committed) |
| `tests/` | Forest smoke test of the controller class; the per-step surprise option; the rough measure; the F2 pick rule |
| Docs | RESEARCH_LOG; README (E1 and E2 rows, roadmap); CLAUDE.md scope; this plan's status |

## 5. Settings and sources

| Setting | Value | Source |
|---|---|---|
| NB1 | C = 100, λ = 1, γ = 0.005, d = 94, 7 arms | `configs/phase3_drift.yaml` (Phase 3 tuning; d is the class default there, written explicitly now) |
| Runs | 2.25M steps, drift every 500k, seeds 0–9 | `configs/phase{2,3,4}_drift.yaml`, paper §5 |
| Base fade | F2 result | step 4 |
| Thresholds | F3 results (strict 10%, sensitive 30%) | step 5 |
| Boost / menu / windows | 1/20k × 20k; 10k / 20k / 50k / recheck 3k; 3k / 20k / 30 plays | user, Nov 21 (F4); 6c, 6d |
| LLM | Claude Haiku 5.5, effort high, cached answers committed | 6d |
| Spend | $15 project stop; $1.73 spent so far (`llm.client.spent()` = 1.735) | 6d |

## 6. Done-check

- Reproduction check passes; all tests pass; the MIND spike re-check reproduces MIND's logged numbers.
- Calibration outputs saved; the picked values follow F2, F3 and F7 exactly; confirmed boosted shares within budget; [N] and the
  "already over" decision logged; spike check logged before any LLM run.
- Prompt approved in chat, no "[" left, frozen, sha256 logged; cost projection within the stop (or the user's decision logged).
- Rehearsal pairs identical before the first drift.
- 100 main runs finite; every drift run identical to its stationary twin before 500k.
- Every LLM answer valid and cached; spend below the stop; dataset-name search reported.
- All step-13 outputs written; Figure 1 and the recovery figure saved.

## 7. Decisions (user, Nov 21–22)

- **Design discussion:** F1 recalibrate on stationary Forest; F4 keep MIND's boost sizes and windows; F5 versions; F6 hide the
  experiment's design from the LLM; F7 a saved spike check timed on the surprise; F8 main measures plus the rough paper measure;
  F9 both tests computed; F10 questions and MIND's bar.
- **Review round 1 (rev. 2):**
  - Fade grid limited to rates slower than the boosts.
  - Fade rule changed from "fastest free fade" to **MIND's own rule** (user, after weighing: both would likely give 1/1M; MIND's
    rule needs no disclosure about having seen NB1 stall on drift, and a slow base fade leaves the controller real work).
  - Boost sizes re-confirmed after correcting a wrong citation (6c's "both datasets" meant MIND-small and MIND-large, not Forest);
    the 6c menu disclosure carries over.
  - A fifth version (boost on every alarm, sensitive) so each question changes one thing.
  - Claims judged seed-paired, per drift, as 6d; alarm calibration fully as 6c; [N] and "already over" rules; cause lines
    mirroring MIND's; the dataset not named (side note: Covertype is a known drift benchmark).
- **Review round 2 (rev. 3):**
  - Claims fully defined: "LLM helps" against each no-LLM rule; every claim at each of drifts 1–3; "beats the paper's methods" =
    fewer answers lost, seed-paired; stationary cost = whole-run accuracy; question 5 descriptive; power stated before the runs.
  - Sensitive-alarm budget kept as a per-step rule, with the disclosure that it may be busier than on MIND-large.
  - Prompt: the short-lived line no longer contradicts the lasting one; the surprise is "the reward (1 if correct, else 0)"; the
    feature description dropped.
  - MIND spike re-check added to validate the [N] script.
  - Mechanical: rough-measure definition, "next larger value that also qualifies", `measure_ph.py` changes, time and cost
    re-estimates, dataset-name search terms and consequence, wait-and-recheck description, tie rule, labels and stems, `d: 94`,
    "[" check, extra done-checks.
- **Review round 3 (rev. 4; every finding checked against the code and data, weighed against the phase's goal — a fair
  head-to-head with the paper's methods on its own drift, judged like MIND):**
  - Claim 2 gets the Phase 5d guard (fewer answers lost **and** no clear drop in total correct answers), seed-paired.
  - Prompt: "briefly makes the learner's predictions less accurate" (MIND's spike check: natural alarms were prediction errors,
    not drops in correct answers).
  - If strict = sensitive: run once, report as both.
  - Disclosed: the play shares roughly track Covertype's class mix.
  - Mechanical: verdict wording for claims 1, 3, 4; MIND validation exact (median 0, max 8,671, identical alarm steps); [N] edge
    cases; `\bUCI\b`; cost bound; power numbers; time ≈ 3.9 h; 6f changes tables only; missing build items in §4.
- **During the build (Nov 22):** base fade 1/1M picked by F2 (every fade has a clear stationary cost on Forest: 1/1M −1.03 ± 0.43
  points whole-run vs plain NB1); F3b warm-up added (user); runs take ≈ 5× longer in parallel than alone, parallel job count chosen by
  measurement.
- The "LLM with category check" stays a MIND follow-up; the spike check's arms-per-window count feeds its plan.

## Appendix A — Forest prompt draft (`controller_forest_v1.txt`)

Everything except the bold parts is word for word `controller_v3.txt` (word diff, Nov 21–22). [N] and the bracketed sentence are
settled at step 7 by F7; if the sentence is dropped, the line reads "It usually passes within about [N] steps".

> You advise the learning part of **a classifier. Each step it sees one item and must pick its class. It has 7 options ("arms"),
> one per class.** The labels **arm_0 … arm_6** carry no meaning. A neural learner estimates, for each arm, how likely **that arm
> is the correct class for the current item**, and usually **picks** the arm with the highest estimate. All the time, it slowly
> pulls its weights back toward their starting values, so old data gradually loses weight.
>
> A drift alarm has just fired: the learner's recent predictions have become worse than its running average. Alarms have two
> kinds of cause:
> - Short-lived: **an unusual stretch of incoming items briefly makes the learner's predictions less accurate.** [It is often already
>   over by the time the alarm fires, and] usually passes within about **[N]** steps; what the learner knows stays valid.
> - Lasting: **what the correct answers are** has changed for good, so some or all of what the learner knows is now wrong.
>
> You can make the learner forget faster for a while. After a lasting change, this lets it relearn sooner and saves **correct
> answers**. After a short-lived event, it throws away knowledge that was still right and costs **correct answers**.
>
> Actions (choose one):
> - `no_change`
> - `forget_over_10k_steps`: pull rate 1/10,000 for 10,000 steps.
> - `forget_over_20k_steps`: pull rate 1/20,000 for 20,000 steps.
> - `forget_over_50k_steps`: pull rate 1/50,000 for 50,000 steps.
> - `recheck_in_3k_steps`: change nothing now; you will see this alarm again with 3,000 more steps of data. Allowed only when
>   `look` is 1.
>
> On its own, each forget option pulls the weights about 63% of the way back to their starting values. They differ only in how
> many steps this is spread over. A shorter one does it quickly; a longer one also fades some of what the learner learns during
> those steps. The learner keeps learning from new data throughout.
>
> Fields. "recent" = the last 3,000 steps; "before" = the 20,000 steps before that. One step = **one item classified with one
> arm.**
> - `click_rate`: share of steps where **the chosen arm was the correct class.**
> - `mean_surprise`: average of **the reward (1 if correct, else 0)** minus the learner's predicted **probability** for the
>   **chosen** arm. Below 0 means the learner was too optimistic.
> - `arms_played_enough`: arms **chosen** at least 30 times in the recent window. `arms_worse`: how many of those have a recent
>   surprise below their "before" surprise by more than 2 standard errors.
> - Per arm (only arms **chosen** at least 30 times recently): `play_share` (share of steps it was **chosen**; adds up to 1 across
>   all arms), `click_rate`, `estimate` (the learner's average predicted **probability** on the steps it was **chosen**).
> - `look`: 1 on the first look at this alarm, 2 after a recheck.
> - `history`: the previous alarm in this run (steps since it, the action taken, and the change in click rate since then), or
>   null if this is the first.
>
> Reply with `label` (lasting / short_lived / unsure), `action` (one of the five above), and `reason` (one sentence).
