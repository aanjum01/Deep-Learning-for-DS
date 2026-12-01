# Phase 6g — The LLM with category check (disclosed follow-up, fresh seeds)

**Status: MIND DONE (2026-11-23; results RESEARCH_LOG §8 "Phase 6g MIND-large RESULTS"); Forest DONE (2026-11-24; RESEARCH_LOG §8 "Phase 6g Forest RESULTS").** *Was:* APPROVED rev. 2 (user, 2026-11-23: "let's get MIND done" today).** Rev. 1 = design answers G1–G7 (§8); rev. 2 applies
the fresh-context review R1–R16 and the user's answers G8–G12 (**§10 overrides anything above it**). Open questions: **none**
(prompt wording is approved at step 3, after the burst check fills its numbers, as in 6d step 4). MIND runs Nov 23; Forest follows.
Order: build → `/simplify` + `/code-review` → tests → calm burst check (MIND-small + stationary Forest) → prompts shown in chat
→ format check → claims pre-registered → rehearsal → **CHECKPOINT** → MIND-large (seeds 10–19) → **CHECKPOINT** → Forest (seeds
10–19) → tables + report.

**Plain names** (config labels in brackets):
- **Full model** = the 6d LLM controller: it looks at the alarm and may recheck [`NB1-LLM_C`].
- **LLM looks later** (new): it waits 3k steps after the alarm, then the LLM looks; same menu as the full model [`NB1-LLM_Wait`].
- **LLM with category check** (new): the same as "LLM looks later", plus one more action, "check other arms" [`NB1-LLM_Check`].
- **Wait-and-recheck rule** (no LLM, 6d) [`NB1-Ctrl_BR`]; **slow fade** [`NB1-Fade_987k` on MIND, `NB1-Fade_1M` on Forest]; **NB1**.

## 1. Goal and why

Test whether the LLM controller helps once it can **see** more. NB1 shows only about 4 of 16 MIND categories (≈ 4.3 of 7 Forest
classes) in a 3k window. So the 6d LLM could not tell a one-topic news spike from a change that touched everything, and it tied the
no-LLM wait-and-recheck rule. Here the LLM may order a short burst of random showings, look at the arms it normally can't see, and
then decide.

| Why | Source |
|---|---|
| Professor approved "exploring whether the LLM can trigger temporary exploration" | Slack Nov 20; RESEARCH_LOG §5 (Nov 20) |
| Reported as a **disclosed follow-up on fresh seeds**; the 6d result stays the main finding | RESEARCH_LOG §5 Nov 20; §8 Nov 19 "Deferred: an improved LLM controller" (seeds 10–19) |
| Diagnosis: breadth signal is thin (≈ 4.3 arms with ≥ 30 plays per 3k on MIND-small, mean 4.3 classes on Forest) | §8 6d step 3 spike check; §8 Forest calibration (F7) |
| 6e already allowed "recheck + explore_more", but the LLM chose it on only **3 of 205 first looks**; after those 3 bursts it saw 7–10 arms instead of ≈ 5 | counted Nov 23 from `results/llm_cache/phase6e_{e3,e4}_explore/` |
| Forest: the LLM's first look came 15–90 steps after a drift (window ≈ 99% pre-drift), and it said "no change" on 17 of 40 drifts (15 got no boost). The next plan should "consider looking later or always rechecking"; any such change = new version, fresh seeds, disclosed | §8 Forest RESULTS; §5 Nov 23 "Three follow-ups settled" (3) |
| Every result judged as gain (lost per drift) + cost (no-drift accuracy vs NB1) + break-even | §5 Nov 23 (user decision) |

Research question served: does the LLM's judgement add anything over a simple rule once its information problem is removed?
(Primary question: adapt faster than NB1 after drift without losing clicks, reported as gain + cost + break-even.)

## 2. Design (user, Nov 23)

- **First look 3k after the alarm (G3).** At a sensitive alarm nothing changes for 3,000 steps (PH not fed, as a recheck wait). Then
  the LLM gets look 1, whose "recent" window is exactly those 3k steps. Same wait as 6d's recheck (D6). It fixes Forest's
  too-early look. On MIND it should change little, because the 6d LLM rechecked nearly every first look (228 rechecks).
- **Menus.**
  - **LLM looks later:** v3's five actions: `no_change`, `forget_over_{10k,20k,50k}_steps`, `recheck_in_3k_steps` (look 1 only).
  - **LLM with category check:** the same five plus **`check_other_arms_in_3k_steps`** (look 1 only; G1). The two new versions
    differ in this one option only, so the comparison isolates the check.
- **The check** = a recheck during which γ is 0.005 → **0.2 for 3,000 steps**, then look 2 with fresh inputs. This reuses 6e's tested
  path (recheck + γ boost on look 1). NB1's learning-step weight is held at its base-γ value (6e E12), so the check only changes
  which arms are shown. The alarm is paused during it, and PH restarts after a final no-change, as in 6d/6e. A recheck or check on
  look 2 is invalid = no change.
- **Inputs:** exactly the 6d fields, plus `explored_share` {recent, before} (6e E10) in **both** new versions (the inputs stay
  identical between them). No new per-arm fields. After a check, an arm's `click_rate` next to its `estimate` already shows whether
  the learner's estimate on arms it rarely plays is wrong. `before` values for rarely played arms rest on few plays; the prompt says
  so.
- **Prompt (G2): mechanism + what the check shows, never when to use it.** There is no breadth hint about lasting changes (6d D13
  holds). The prompt adds one sentence of measured calm-data fact and the measured cost per check, both filled from the burst
  check by the pre-stated rule in §5 (as v3's 10,000 came from the spike check). Drafts are in Appendix A. Forest versions are a
  domain swap of `controller_forest_v1`, as Forest's v1 was of v3.
- **Unchanged:** NB1 settings, base fades, alarms (MIND λ 90.9; Forest λ 30.2 + 23k warm-up), the boost menu, windows 3k/20k,
  `min_plays` 30, Claude Haiku 5.5, effort high, cache rules (each shifted run replays its calm twin's answers before the first
  shift), $15 project stop. No rule twin for the check (G6).
- **Fresh seeds 10–19 for every compared version** (G5). Never used before: every existing config uses 0–9 or 100+ (checked Nov 23).
  NB2/NB3/LinUCB are not re-run (Forest NB2 is too slow). They stay seeds 0–9, so any comparison with them is unpaired, and it is
  labelled that way.
- **Disclosures:** designed after seeing the 6d, 6e and Forest results; γ 0.2 and 3k come from 6e (and were themselves new and
  untuned there); the "look later" choice comes from the Forest results; seeds 10–19 are run once.

## 3. Comparisons (seed-paired, per dataset)

| Question | Compared | Answers |
|---|---|---|
| Looking later | LLM looks later vs full model | did Forest's too-early look cost answers? |
| The check | LLM with category check vs LLM looks later | the one-option difference |
| The improved LLM's judgement | LLM with category check vs wait-and-recheck rule | the 6d question, retried with better information |
| Whole follow-up | LLM with category check vs full model | the headline line for the paper |
| Primary question | each version vs NB1 and vs slow fade | gain + cost + break-even |

## 4. Steps

1. **Build** (§6) → `/simplify` + `/code-review` → tests (§7.1).
2. **Burst check** (no LLM; descriptive; firewall: calm data only, 6d D5):
   - Data: calm MIND-small seeds 100–109 (λ 90.9) and stationary Forest seeds 100–109 (λ 30.2, warm-up 23k).
   - A probe controller that at every alarm waits 3k, records look 1's input, always checks (γ 0.2 × 3k), records look 2's input,
     and never boosts.
   - Report: arms with ≥ 30 plays at look 1 and look 2; `arms_worse` at both; per-arm |click_rate − estimate| for arms visible only
     after the check; clicks/answers lost per check (§5 rule).
   - It fills the prompt numbers by the §5 rule. Nothing else is chosen from it.
3. **Prompts** filled and shown in full in the chat for approval (MIND ×2, Forest ×2).
4. **Format check** (calm MIND-small seeds 100–103; stationary Forest seeds 100–101; both new versions). Format fixes only (any
   change shown in chat); then freeze and log the hashes.
5. **Claims pre-registered** in RESEARCH_LOG verbatim (§7.4) before any seed-10–19 run.
6. **Rehearsal** (MIND-small trial shifts 50k/100k/150k, seed 100, calm twin first; one Forest seed, 1.1M steps). Mechanics only.
7. **CHECKPOINT** (user).
8. **MIND-large** E3 (6 versions × seeds 10–19, `--jobs 8`), then E4 (replays E3 answers before 300k). 120 runs.
9. **CHECKPOINT** (user): MIND tables; go/no-go for Forest. The Forest claims are already pre-registered, so nothing is changed
   from what MIND shows.
10. **Forest** E1 stationary, then E2 drift (6 versions × seeds 10–19, `--jobs 3`). 120 runs, overnight.
11. **Tables + report:** component rows (`llm_report.py components`), recovery and paired files, label/action table, check usage,
    cost; RESEARCH_LOG, README, CLAUDE.md.

## 5. Settings and sources

| Setting | Value | Source |
|---|---|---|
| NB1 MIND / Forest | C 1, λ 1, γ 0.005, d 19 / C 100, λ 1, γ 0.005, d 94 | Phase 5c / Phase 3 |
| Base fade MIND / Forest | 1/987k / 1/1M | 6c; Forest F2 |
| Alarm MIND / Forest | PH λ 90.9 / λ 30.2 + warm-up 23k | 6d D1; Forest F3, F3b |
| Boost menu | 1/10k × 10k, 1/20k × 20k, 1/50k × 50k | 6d D6, D17 |
| First-look wait | 3,000 steps after the alarm, PH paused | 6d D6 (recheck wait); user G3, Nov 23 |
| Check | γ 0.2 for 3,000 steps, then look 2; learning-step weight held at base γ | 6e E3, E12; 6d D6; user G1 |
| Check cost (stated in advance) | ≈ 140 clicks per check on MIND (6c γ check: γ 0.05 permanently cost 1.18 points); Forest ≈ 3k × 0.195 × (≈ 0.80 − ≈ 1/7) ≈ 390 answers (estimate). Measured in step 2 | 6e plan §7; this plan |
| Prompt numbers (pre-stated rule) | [K] = median arms with ≥ 30 plays at look 1; [A] / [W] = median arms with ≥ 30 plays / `arms_worse` after a check; [C] = median (click rate of the 3k wait − click rate of the 3k check) × 3,000, rounded to 10; all from calm burst-check data of that dataset | user G2; precedent 6d step 3 → v3's [N] |
| Windows | recent 3k, before 20k, `min_plays` 30 | 6d D7 |
| Model | Claude Haiku 5.5, effort high, $15 project stop | 6d D25–D27 |
| Seeds | 10–19 (fresh), MIND-large E3 + E4 (shifts 300k/1M/1.5M); Forest E1 + E2 (rotation every 500k, 2.25M steps) | §8 Nov 19 deferred-v2 entry; Phase 5d; Forest plan |
| Claim rule | 6e component rule (§7.4) | user G7, Nov 23 |

## 6. Files

| File | What | Who |
|---|---|---|
| `algorithms/neuralbandit.py` | `NeuralBandit1Ctrl`: new param `first_wait` (0 = as 6d, bit-identical; 3000 = an alarm only starts a wait, then `_decide(1)`). `explore` flag is on for the new menus | Opus |
| `llm/client.py` | menus `wait` (= base actions) and `check` (+ `check_other_arms_in_3k_steps`), each in the cache key (6e R8) | Opus |
| `llm/controller.py` | check → `{"recheck": 3000, "gamma": 0.2, "gamma_length": 3000}` (look 1 only) | Opus |
| `nonstationary/controller.py` | `check_probe` for step 2 (always checks on look 1, never boosts, logs both inputs) | Opus |
| `llm/prompts/controller_{wait,check}_v1.txt`, `controller_forest_{wait,check}_v1.txt` | Appendix A | Opus |
| `tests/test_llm_controller.py` | §7.1 | Opus |
| `configs/phase6g_*.yaml` | burst check ×2, format check, rehearsal, `mind_{e3,e4}`, `forest_{stationary,drift}` (6 versions, seeds 10–19) | Opus (mechanical) |
| `scripts/check_bursts.py` | step 2 table + the four prompt numbers | Sonnet agent, checked |
| `scripts/make_recovery.py`, `scripts/llm_report.py` | new labels and setups (`e4_6g`, `forest_6g`); component rows; check-usage report | Sonnet agent, checked |

## 7. Done-check

1. **Tests:** the 6d full model, the 6c/6d rules and the Forest versions are bit-identical with `first_wait` 0; with 3000, no
   controller call and no PH input for 3k steps after an alarm, then look 1; the check sets γ 0.2 for exactly 3k steps with the
   weight held, then look 2, and γ is back to 0.005; a check or recheck on look 2 = no change; the `check` menu is rejected by the
   `wait` schema; the summary holds only whitelisted keys; cache replay is identical, including E4/E2 before the first drift.
2. **Burst check** logged; prompt numbers filled by the rule; 4 prompts approved and frozen (hashes logged); format check all valid.
3. **240 runs** complete and finite; each shifted run equals its calm twin before its first drift.
4. **Claims, pre-registered** (seed-paired, 2 × SE = clear; MIND: shifts 1, 2, 3 + real-week click rate; Forest: drifts 1, 2, 3 +
   stationary whole-run accuracy; drift 4 reported only; each dataset judged on its own):
   - **Rule (6e):** X **helps** over Y if X is clearly better on ≥ 1 of those numbers (fewer lost at a shift/drift, or higher
     no-drift accuracy) and clearly worse on none; X **hurts** if the reverse; otherwise **no clear effect**. If X is clearly
     better on one and clearly worse on another, it is a **trade**, reported as such.
   - **C1 "Looking later helps":** LLM looks later vs full model.
   - **C2 "The check helps":** LLM with category check vs LLM looks later.
   - **C3 "The improved LLM helps":** LLM with category check vs wait-and-recheck rule.
   - **C4 (headline) "The LLM with category check beats the 6d LLM":** LLM with category check vs full model.
   - **Expected in advance:** on MIND, C1 shows no clear effect (the 6d LLM already rechecked). Each check costs clicks (≈ 140 MIND,
     ≈ 390 Forest), so C2 needs a real gain at shifts to show. If the LLM chooses the check on < 5% of first looks, C2 reads "the LLM
     rarely chose to look", reported as is, and the prompt is not changed after the runs.
   - **Power:** MIND per-shift 2 × SE ≈ 700 clicks (6d); Forest between controllers ≈ 25–30k at d2–d3 (Forest results). Four claims
     × two datasets: an occasional "clear" may be chance (disclosed).
   - **Reported, not gates:** gain + cost + break-even vs NB1 for every version; how often each action was chosen; arms visible at
     look 2 after a check; labels; first-look "no change" count within 15k after a Forest drift (vs 17 of 40); calls, $, time;
     unpaired comparison with NB2/NB3 (seeds 0–9), labelled unpaired.
5. **Docs:** RESEARCH_LOG (burst check, prompts, claims, results, disclosures); README roadmap; CLAUDE.md scope.

## 8. Decisions (user, Nov 23)

- **G1** The LLM triggers the check: a named 6th action next to the recheck (not automatic).
- **G2** Prompt: the mechanism + what the check shows + one measured calm-data sentence and its cost; never when to use it.
- **G3** First look 3k after the alarm in both new versions.
- **G4** Datasets: MIND-large first, then Forest, both in this plan, with a checkpoint between them.
- **G5** Six versions on fresh seeds 10–19: NB1, slow fade, wait-and-recheck rule, full model, LLM looks later, LLM with category
  check.
- **G6** No no-LLM check rule.
- **G7** Claims by the 6e component rule.
- **Prior constraints kept:** API key only in `.env`; plain names; prompts shown in full in the chat; nothing committed by Claude.

## 9. Cost and time (estimates)

- **API:** MIND 3 LLM versions × 20 runs × ≈ 24 calls (6d: 23.5 per run; E4 replays pre-300k answers) ≈ 1,400 calls × $0.0007 ≈
  **$1.0**. Forest ≈ 3 × 305 calls (Forest results) × $0.0005 ≈ **$0.5**. Format check + rehearsal ≈ $0.1. Total ≈ **$1.6**; project
  ≈ $3.5 of the $15 stop.
- **Compute** (measured per run from saved runs: MIND 3.1–5.4 min at 8 jobs; Forest 8.5 min at 3 jobs): MIND 120 runs ≈ **1.5 h**;
  Forest 120 runs ≈ **5.7 h**; burst checks ≈ 0.5 h (Forest stationary × 10) + minutes (MIND-small).
- **Calendar:** build + checks Nov 24; MIND Nov 24 evening; Forest overnight Nov 24–25; report Nov 25. This leaves Nov 26–29 for 6f
  and the paper.

## Appendix A — Prompt drafts (shown in chat; numbers [K] [A] [W] [C] filled at step 3)

**LLM looks later (`controller_wait_v1`)** = v3 with one paragraph changed. v3's "A drift alarm has just fired: the learner's recent
predictions have become worse than its running average. Alarms have two kinds of cause:" becomes:

> A drift alarm fired 3,000 steps ago: the learner's predictions had become worse than its running average. Nothing has been
> changed since, so the "recent" window below covers exactly those 3,000 steps. Alarms have two kinds of cause:

and in the `explored_share` field guide (added, as 6e v2): "`explored_share`: share of steps that were random exploration (the
shown arm was not the learner's best estimate)." Everything else is v3 word for word (menu, 63% line, fields, reply).

**LLM with category check (`controller_check_v1`)** = `controller_wait_v1` plus one action and one paragraph:

> - `check_other_arms_in_3k_steps`: for the next 3,000 steps the learner shows a randomly chosen arm on 20% of steps instead of
>   0.5%; then you see this alarm again with those 3,000 steps of data. Allowed only when `look` is 1.
>
> Checking other arms. The learner shows only a few arms often: usually about [K] of the 16 have 30 or more showings in 3,000
> steps, so the table normally covers only those. A check makes most arms appear in the table, each with its click rate next to
> the learner's estimate, so you can see whether its estimates are wrong only on the arms it usually shows or also on the others.
> The learner does not learn from the random showings, and a check costs about [C] clicks. On calm data, after a check the
> table typically lists about [A] arms, [W] of them worse. "Before" values of arms the learner rarely shows rest on few showings.

(The reply line reads "`action` (one of the six above)".)

**Forest versions:** the same two edits applied to `controller_forest_v1` (domain words as there: items / classes / correct answers),
with Forest's [K] [A] [W] [C] and "7" in place of "16".

## 10. Rev. 2 — fresh-context review (R1–R16, checked against code and data) and user answers (G8–G12), Nov 23

**User answers:**
- **G8 (R5)** Drop the breadth sentence ("only on the arms it usually shows or also on the others"). The check paragraph states the
  mechanism only. Paper discloses: both planted drifts change every arm, so a breadth signal is favoured on our test drifts.
- **G9 (R1)** "LLM looks later" gets the **full model's exact input and v3 wording**, except the alarm sentence ("fired 3,000 steps
  ago …"). No `explored_share`, menu `base`-equivalent (own cache name). So looking later vs the full model changes the timing only.
  The check version adds the check action **and** `explored_share` with its field line; disclosed as one paired change.
- **G10 (R4)** [C] by a **paired calm twin**: the burst probe run twice on the same calm seeds (γ raised vs γ left at base during
  the 3k after look 1). Only alarms at the **same step in both runs** are paired (the runs diverge after the first check). [C] =
  median (twin clicks − probe clicks) over those 3k steps, rounded to 10; if the median ≤ 0 the prompt says "a small number of
  clicks". [A], [W], [K] from the probe run, reported with their spread (min–max, IQR), not only the median.
- **G11 (R8)** The full model vs the wait-and-recheck rule on seeds 10–19 is a **reported replication row, not a claim**; if it
  disagrees with seeds 0–9 it is said plainly, and the 6d seeds 0–9 result stays the main finding.
- **G12 (R14)** MIND runs today (Nov 23). Forest follows; **cut line end of Nov 26** (default; the user did not pick one): if Forest
  is not run and reported by then, the follow-up is reported on MIND only and Forest is listed "not run in time".

**Applied without a user decision (facts / mechanics):**
- **R2** Both new versions can decide 3k later than the 6d versions: the 6d LLM rechecked **247 of 263** first looks in the runs
  (cache count 228), so "LLM looks later" will usually decide ≈ 6k after the alarm, and the check version always does after a check.
  Expected in advance for C1: **no clear effect on MIND, or slightly more clicks lost at shifts** from the extra 3k; on Forest a
  gain from fewer too-early "no change" answers. Reported: share of final decisions made at 3k vs 6k after the alarm.
- **R3** Expected in advance (logged with the claims): a check costs ≈ 140–150 clicks (6c γ check 0.4451 → 0.4333); 6d had **10.9
  first looks per E3 run**; checking at most of them ≈ 1,500–1,650 clicks per real week ≈ 0.075 points, above the real-week 2 × SE
  between controllers (≈ 0.00032 ≈ 650 clicks). So unless the LLM checks rarely on calm alarms, C2/C4 will likely read **"trade" or
  "hurts"** on MIND. Forest: ≈ 10 calm alarms × ≈ 390 ≈ 3.9k answers per run (≈ 0.17 points), near its 2 × SE. Check usage is
  reported split into shift-related and natural first looks.
- **R6** Prompt: "most arms" → "about [A] arms"; masking limits random showings to categories on screen (6e bursts showed 7, 7, 10
  arms). `explored_share` is defined as "share of steps where the shown arm was not the learner's best estimate (about 0.16 during
  a check, because some random picks land on the best arm)" — the 0.16 is from the 6e look-2 data (0.156–0.162).
- **R7** Power: MIND per-shift 2 × SE between LLM-type versions ≈ 220–720 clicks (`phase6e_components.csv`), real week ≈ 0.00032;
  4 claims × 2 datasets × 4 numbers = 32 tests at 2 × SE → about 1–2 chance "clears" expected (disclosed).
- **R9** Reporting: `llm_report.py components` gets a setup argument and writes `results/phase6g_{mind,forest}_components.csv`
  (never overwrites 6e's file); Forest uses stationary twins and drift points 500k/1M/1.5M(/2M). `labels()` follows a check to its
  look 2 like a recheck; `runs()` gets a separate `checks` column (a check is not counted as a recheck or explore).
- **R10** Every alarm entry and the diagnostics log `alarm_at` (the step the alarm fired); `step` stays the decision step. Shift
  attribution in `labels()` and the Forest "first-look no change within 15k after a drift" count use `alarm_at`.
- **R11** `first_wait` has its own countdown (`wait_at`), counted in `busy` (PH not fed), and calls `_decide(1)`; it never reuses
  `recheck_at`. Look 1 after the wait still allows recheck/check (tested). The probe runs with `first_wait=3000`.
- **R12** `ask()` refuses any prompt still holding a `[A-Z]` placeholder (tested).
- **R13** 6e counts (runs): first looks 234 (95 E3 + 139 E4); recheck + explore together on 3; `explore_more` on 10 first looks (7
  with a forget action).
- **R14** MIND minutes per run 3.1–6.8 (6d E4 LLM runs 6.8); total ≈ 1.5–2 h at 8 jobs.
- **R15** Forest rehearsal = `forest_full_trial` pattern: one seed (100), 400k steps, drift every 100k, calm twin first, warm-up
  23k. After any rehearsal (shifted data) only bug fixes are allowed, never prompt edits.
- **R16** Done-check adds the Forest dataset-name search over the LLM's reasons. "< 5% of first looks" = per dataset, E3 + E4 (E1 +
  E2) together, counted in runs. Check prompt: "`look`: 1 on the first look at this alarm, 2 after a recheck or a check". The
  history field's `last_action` shows the final decision only (a check before it is not shown); disclosed.

**Prompt drafts as revised** (check version; the wait version = v3 with only the alarm paragraph changed, as Appendix A):
- Action: "`check_other_arms_in_3k_steps`: for the next 3,000 steps the learner shows a randomly chosen arm on 20% of steps instead
  of 0.5%; then you see this alarm again with those 3,000 steps of data. Allowed only when `look` is 1."
- Paragraph: "Checking other arms. The learner shows only a few arms often: usually about [K] of the 16 have 30 or more showings in
  3,000 steps, so the table normally covers only those. A check makes about [A] arms appear in the table, each with its click rate
  next to the learner's estimate. The learner does not learn from the random showings, and a check costs about [C] clicks. On calm
  data, after a check the table typically lists about [A] arms, [W] of them worse. "Before" values of arms the learner rarely shows
  rest on few showings."

## 11. Forest execution (approved Nov 23, after a second fresh-context review R1–R14; full text in the session plan file)
- **F-G1** run Forest tonight; **F-G2** burst check on stationary Forest at the full 2.25M steps (the saved spike check has only 22 calm
  alarms before 1M); **F-G3** format check on calm seeds 100 + 105 (4 alarms in 500k); **F-G4** Forest drift alarms counted per drift
  window with no twin exclusion (`llm_report.py drift_windows`; validated on the old Forest runs: full model 17 of 40 first-look
  "no change", 25 windows boosted; rule 39 of 40); **F-G5** main runs start automatically if the rehearsal passes its mechanical checks.
- Forest prompts `controller_forest_{wait,check}_v1` = `controller_forest_v1` + the MIND edits; `explored_share` "about 0.17 during a
  check" is **computed** (0.2 × 6/7, no masking on Forest), not measured (R1). [K] [A] [W] [C] from the Forest burst check.
- Configs `phase6g_forest_{burst_check,format_check,trial_noshift,trial,stationary,drift}.yaml` (every controller `warmup: 23000`);
  report: `llm_report.py components 6g_forest` (drifts 1–4 + `stationary_acc`), `drift_windows`, `make_recovery.py forest_6g`.
- Forest gain / cost / break-even (R5): cost = (NB1 − X) whole-run stationary accuracy × 2.25M; gain = mean over d1–3 of (lost by NB1 −
  lost by X); break-even = one drift every 2.25M × gain / cost steps; seed-paired, seeds 10–19.
- Overnight chain under `caffeinate -i`: E1 → E2 (strictly after) → done-checks (E2 = E1 before 500k, 60/60; finite) → cost report.
