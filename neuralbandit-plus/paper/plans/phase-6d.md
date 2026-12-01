# Phase 6d — LLM controller C (the full model), a "rule + recheck" version, and the "−detector" ablation

**Status: DONE (2026-11-19).** Results: RESEARCH_LOG §8, entries "Phase 6d step 9" and "Phase 6d step 10" (pointer at the top of §6). *Was:* **APPROVED (user, 2026-11-19), rev. 3.** Rev. 1 written after the 6d design discussion (D1–D20); rev. 2 applies
the fresh-context review (R1–R15) and the user's decisions on it (D21–D24); rev. 3 switches to Haiku 5.5 with a project-wide
$15 stop (D25–D27).
Order: 6c audit + literature (parallel with build) → build → `/simplify` + `/code-review` → tests → spike check (calm MIND-small)
→ prompt v3 (shown in chat) + format and cost check → claims pre-registered in the log → rehearsal → **CHECKPOINT** → rule +
recheck (20 runs) and C (20 runs) → −detector (20 runs) → repeat check → outputs + report.

**Plain names** (used in chat; letters kept here to match the 6c files):
- **A** = rule with the less sensitive alarm (λ 219.9).
- **B** = rule with the sensitive alarm (λ 90.9).
- **B+R** = rule with the sensitive alarm + recheck (new, no LLM).
- **C** = the LLM controller (sensitive alarm + LLM).
- **−detector** = the LLM on a fixed schedule.
- **Slow fade** = NB1 + fixed fade 1/987k.

## 1. Goal and why

Replace the rules' fixed response with an LLM that looks at each alarm and decides whether it is a short-lived news event (skip
it) or a lasting change (boost forgetting). Target: keep the shift gains while removing the 0.18-point real-week cost of rule A.

| Why | Source |
|---|---|
| Abstract: LLM agents "monitor drift, decide how much old data to forget"; ablations "measure the value of each component" | Approved abstract (Oct 5) |
| Primary question: adapt faster after drift than NB1 without losing clicks | CLAUDE.md; RESEARCH_LOG §5 |
| 6c: A loses 33% fewer clicks per shift than the slow fade but costs a clear 0.18 points on E3; ≈ 5 alarms per E3 run fire at natural news events | RESEARCH_LOG §6 (6c results) |
| A never detected shifts 1–2; B's alarms are the only stream that sees shifts 2–3 (0–3k steps after) | RESEARCH_LOG §6 (Nov 19 correction) |
| "−detector" is a required ablation; "LLM → rules" needs C; B+R separates the LLM's judgement from the recheck | 6c plan §2–§3; professor, Nov 18; R5/D22 |
| Tune only on MIND-small without shifts; shift times and category names never visible; cache and replay LLM answers | Phase 5d Q10, R6 |

## 2. Design

- **Alarms:** C and B+R answer **B's** Page-Hinkley alarms (λ 90.9, same detector as 6c; the LLM never changes PH, R4). (D1)
  After the first decision the alarm streams of B, B+R and C diverge (a boost hides alarms for its length; a no-change does
  not: on calm MIND-small seeds 100–102, 3 alarms per run with boosts vs 5 without, checked Nov 19). (R2, R6)
- **One structured-output call per look, two roles** in one answer: drift monitor (`label`: lasting / short_lived / unsure) and
  memory manager (`action`), plus a one-sentence `reason`. Plain `anthropic` SDK (`client.messages.parse` + a small Pydantic
  class; *as built: `messages.create` with a hand-written JSON schema in `output_config` and a `valid()` check, no Pydantic*); no framework. Exploration-tuner agent dropped: raising γ never helps NB1 (6c R2, R9). (D8, D9)
- **Action menu (fixed):** `no_change`; `forget_over_10k_steps` (ρ 1/10k for 10k); `forget_over_20k_steps` (1/20k for 20k);
  `forget_over_50k_steps` (1/50k for 50k); `recheck_in_3k_steps` (first look only). Same dials as the rules, so the comparison
  tests judgement only. Free choice within bounds = future work. (D6, D17)
- **Recheck:** no boost for 3k steps and PH is not fed; then a second look (`look` 2) with fresh inputs; a second recheck is
  invalid = no change. After a final `no_change`, PH restarts (as 6c). Boost mechanics exactly as 6c.
- **B+R (new, no LLM):** at every B alarm, wait 3k steps (PH not fed), then boost 1/20k for 20k steps only if `mean_surprise`
  recent is still below before by more than 2 SE (SE of the difference of the two window means); else no change. Threshold fixed
  in advance, not tuned. (D22)
- **Inputs (JSON; §6 and Appendix A):** breadth + size, a per-arm table (recent vs before), and this run's previous alarm. Recent =
  last 3k steps, before = the 20k steps before that, in steps on both datasets (like R1). (D4, D7)
- **Never shown to the LLM:** step number, category names, dataset name, shift times, how shifts are built (all arms relabelled),
  the scoring rule. Arms are `arm_0` … `arm_15`. (D15)
- **Prompt:** neutral trade-off; nothing about how many arms a lasting change affects; zero-shot. v3 = v2 with two line changes
  (D23): "some or all of what the learner knows" and the measured duration of natural drops from the spike check. Tried on calm
  MIND-small **only to fix format problems, never to raise clicks**; then frozen, hash stored with every cached answer. Every
  version is shown to the user **in the chat** before use. (D13, D14)
- **Model:** Claude Haiku 5.5 (`claude-haiku-5-5`) for **every** LLM version (C, −detector, 6e's −forgetting), so comparisons stay
  fair. Effort **high or medium**, chosen by the user from the measured cost and time per call at the cost check, then fixed for
  all versions. Project-wide hard stop at **$15** across all remaining phases. No temperature setting exists, so reproducibility =
  the committed cache. No refusal fallback (it would switch models mid-run): a refusal or invalid answer = no change, logged.
  Paper states the small-model risk. (D25, D26, D27, D11)
- **Sonnet agreement check:** at the end, 50 saved alarm questions re-asked once to Claude Sonnet 5.5 (same prompt and effort);
  report how often it picks the same action as Haiku (≈ $1). Answers the "a stronger model might have won" objection. (D25)
- **Cost check (step 5):** the same ~20 calm-data questions at high and at medium effort. Report measured tokens, dollars and
  seconds per call (`usage` input + output, output includes thinking; no prompt-cache discount assumed) and project, for each
  effort, the cost and wall-clock of all remaining phases from an upper-bound call count (alarms without boosts × 2 for rechecks,
  for C, −detector and −forgetting). **The user picks the effort.** If the projection exceeds the $15 stop: stop and ask. (D24,
  D26, D27, R2, R13)
- **Repeat check:** at the end, 20 cached prompts re-asked once without the cache; report how often the action matches. (D12)
- **−detector:** no PH; the LLM looks every 2.04M / k steps, k = C's mean first-look calls per run over all its E3 + E4 runs (one
  number for both). Each seed gets a seeded random offset in [0, spacing), shared by its E3 and E4 runs, so no look sits at a fixed
  distance from a shift (R3). A look that falls during a boost or recheck wait is skipped (counted). Same inputs and menu; prompt
  differs by one sentence, and "previous alarm" reads "previous look" (R10). (D16)
- **Disclosure for the paper (R9):** choosing B's alarms (D1) and the 15k "shift alarm" window used MIND-large E4 alarm positions,
  which bends the Phase 5d rule "tune only on MIND-small without shifts". Stated, as 6c did for the boost menu.

## 3. Steps

0. **6c audit** (saved runs only; paper and log only, never used for C's inputs or prompt — D2, D3): (a) B's gains split per shift
   at B's first post-shift alarm, as done for A; (b) on E3, clicks gained/lost in the 50k steps after each natural alarm, A and B
   vs the slow fade.
1. **Literature for −detector** (alongside): papers comparing event-triggered vs scheduled controllers / LLM calls in drift or
   bandit settings. Full published papers only; anything cited goes through REFERENCES_VERIFICATION first.
2. **Build** (§4) → `/simplify` + `/code-review` → tests (§7).
3. **Spike check** (calm MIND-small, seeds 100–109, λ 90.9, a probe controller that never boosts and records the inputs at each
   alarm): what natural alarms look like (breadth, size, per-arm moves) and **how long natural drops last** (steps until the 3k
   trailing click rate is back within 2 SE of "before"; median and range) → the number for prompt v3. Descriptive, no gate. (D5, D19, D23)
4. **Prompt v3** shown in the chat for approval.
5. **Format + cost check** (calm MIND-small, seeds 100–103, ≈ 20 questions at high and medium): format fixes only (any change →
   shown in chat as v4); cost and time projection as §2 → **user picks the effort**; freeze. (R12, D24, D26)
6. **Claims pre-registered** in RESEARCH_LOG (§7.5 wording) before any MIND-large LLM run. (D21)
7. **Rehearsal** (MIND-small trial shifts 50k/100k/150k, seed 100): all outputs incl. the label table. Mechanics only (Phase 5d S5).
8. **CHECKPOINT** (user).
9. **B+R and C** on MIND-large: **E3 runs first** (B+R and C, seeds 0–9, 8 jobs), **then E4**, whose jobs read the same seed's E3
   cache, so pre-300k answers are replayed, not re-asked (R1). 40 runs.
10. **−detector**: k from step 9; E3 first, then E4 (same cache rule). 20 runs.
11. **Repeat check** and **Sonnet agreement check**; outputs; report.

## 4. Files

| File | What | Who |
|---|---|---|
| `algorithms/neuralbandit.py` | `NeuralBandit1Ctrl`: appends (arm, reward, pre-update estimate) to plain growing lists (≈ 50 MB per MIND-large run; also serves `history`) (R11); `summary(look)` builds the JSON (§6); controller may return `{"recheck": 3000}` (pause PH, call again with `look` 2); param `schedule_every` + `schedule_offset` (0 = PH alarms as 6c; > 0 = no PH, scheduled looks: −detector). *As built: no `schedule_offset` param (the offset is drawn inside the class from the seed); storage is `array.array`, ≈ 14 MB per run.* A/B unchanged bit-for-bit. Diagnostics add labels, actions, looks, skipped looks | Opus |
| `nonstationary/controller.py` | add `recheck_rule` (B+R, §2) and `probe` (never boosts, records inputs: step 3); registers `"llm"` from `llm/controller.py` | Opus |
| `llm/controller.py` | `llm_controller(policy)`: `policy.summary()` → cached call → `{"rho", "length"}` / `{"recheck"}` / None; logs label + reason | Opus |
| `llm/client.py` | One cached structured call. Key = sha256(model, effort, prompt hash, input JSON). Each run writes its own committed JSONL under `results/llm_cache/<config>/`; lookups search every cache file of the config and of the paired E3 config (R1). *As built: lookups search every cache file under `results/llm_cache/` (all phases); replays stay exact because the key includes model, effort, prompt and input.* Replays need no API key. Live calls check the spend ledger (sum of logged costs in all cache files under `results/llm_cache/`, all phases) and stop at $15; with 8 jobs it can overshoot by ≤ 8 calls (a fraction of a cent) (R13, D27) | Opus |
| `llm/prompts/controller_v3.txt`, `controller_detector_v3.txt` | Appendix A (C and −detector) | Opus |
| `tests/test_llm_controller.py` | §7 (mocked client; no API calls in tests) | Opus |
| `configs/phase6d_*.yaml` | spike check, format check, rehearsal, B+R / C / −detector × E3 / E4; labels `NB1-Ctrl_BR`, `NB1-LLM_C`, `NB1-LLM_noDetector` | Sonnet agent, checked |
| `scripts/audit_6c.py`, `scripts/check_spikes.py`, `scripts/llm_report.py` | step 0; step 3; label table, calls/rechecks/boosts per run, tokens and dollars, repeat check | Sonnet agent, checked |
| `scripts/make_recovery.py` | add the three labels | Sonnet agent, checked |
| `requirements.txt` | add pinned `anthropic` when the code is built | Opus |

Parallel: steps 0 and 1 run as subagents while step 2 is built. Runs use `--jobs 8`; each job writes its own cache file.

## 5. Settings and sources

| Setting | Value | Source |
|---|---|---|
| NB1 | C 1, λ 1, γ 0.005, d 19 | Phase 5c |
| Base fade | 1/100k (MIND-small), 1/987k (MIND-large) | 6b part 2; 6c |
| PH | as 6c B: river PageHinkley, mode "down", alpha 1, δ 0.005, min_instances 30, λ 90.9 | 6c R6, R8; D1 |
| Menu | none; 1/10k × 10k; 1/20k × 20k; 1/50k × 50k; recheck 3k (once) | 6c §2 (rates from 6b part 2); D6, D17 |
| B+R | wait 3k; boost 1/20k × 20k if recent mean surprise < before by > 2 SE | D22 |
| Windows | recent 3k, before 20k; per-arm rows need ≥ 30 recent plays; `arms_worse` = arms whose recent mean surprise is below their before mean by > 2 SE of the difference (each window's per-step surprises on that arm) | D7; R11 |
| Model | `claude-haiku-5-5`, effort high or medium (user picks at the cost check), structured output, no refusal fallback; project-wide stop $15 | D25–D27, D11 |
| Prompt | v3 (Appendix A), zero-shot, frozen after the format check | D13, D14, D18, D23 |
| −detector | every 2.04M / k steps, seeded random offset per seed; k from C's E3 + E4 mean | D16; R3 |
| Runs | MIND-large E3 + E4, seeds 0–9, shifts 300k / 1M / 1.5M | Phase 5d |
| References | slow fade E3 45.965%, NB1 45.974% (10-seed means, 3 decimals; both print as 45.97 rounded) | `results/phase6b2_mind_e3_summary.csv`, phase 5c |

## 6. Inputs (exact fields)

`look` (1 / 2); `click_rate` {recent, before}; `mean_surprise` {recent, before} (surprise = reward − pre-update estimate for the
played arm, as PH's signal); `arms_played_enough`; `arms_worse`; `arms`: one row per arm with ≥ 30 recent plays: `arm`,
`play_share` {recent, before}, `click_rate` {recent, before}, `estimate` {recent, before} (mean pre-update estimate on that
arm's plays); `history`: null, or {`steps_since_previous`, `last_action` (as applied: an invalid recheck counts as `no_change`),
`click_rate_change_since_previous` (click rate since the previous alarm / check minus its "before" click rate)} — one key set in
both modes (build review, Nov 19). Windows, min plays and the recheck wait are config params (`recent`, `before`, `min_plays`,
`recheck_after`). −detector's first look is at a per-seed random step in [3k, 3k + spacing), so no look falls on a near-empty window. Numbers rounded to 3 decimals;
keys sorted (stable cache keys).

## 7. Done-check

1. **Tests:** A/B runs bit-identical to 6c after the changes; `summary()` equals hand-computed values on a fixed stream; the JSON
   contains only whitelisted keys (no step number, no category names); recheck: no boost and no PH input for 3k steps, `look` 2
   next, a second recheck = no change; B+R boosts only when the 2-SE condition holds; schedule mode makes exactly the expected looks
   (offset applied, looks during a boost skipped); cache hit → no API call, also across the paired E3 cache; invalid answer or
   refusal → no change; same seed + cache → identical rerun; masking respected.
2. **Spike check and audit** logged before any MIND-large LLM run.
3. **Prompt** v3 approved and frozen (hash logged); effort picked by the user from measured numbers; projection within $15 or the
   user's decision logged.
4. **60 runs** complete and finite; E4 = E3 bit-for-bit before 300k for every pair.
5. **Research result — claims written in advance (D21):** compared with the better of the three rules (A, B, B+R) on 10-seed,
   seed-paired differences (2 × SE = "clear"):
   - **"The LLM helps"** if C (a) loses clearly fewer clicks per shift with no clear E3 drop, **or** (b) has clearly more E3
     clicks with no clear rise in clicks lost per shift. Otherwise **"matched"** (or "worse" if clearly worse on either).
   - **"The controller helps"** (6c R3, unchanged) if any controller loses clearly fewer clicks per shift than the slow fade with no
     clear E3 drop.
   - **Bar (descriptive):** E3 within 2 × SE of the slow fade (45.965%) and ≤ ≈ 2.1k clicks lost per shift.
   - **Power, stated in advance (R14):** with 10 seeds, 2 × SE of a per-shift difference is ≈ 700 clicks (B's shift-1 SD 1,175),
     so smaller differences will read "matched".
   - **Reported, not gates:** per shift, never averaged (Phase 5d R4); each version's gains split at its first post-shift alarm
     (R6); the E4 label table per shift, where an E4 alarm counts as "natural" if the same seed's E3 run alarmed within ±3k steps of
     it (R7); boosts, rechecks, skipped looks and calls per run; −detector vs C; tokens, dollars and seconds; repeat-check
     agreement; Sonnet agreement.
6. **Docs:** RESEARCH_LOG (audit, spike check, prompt versions, claims, results, cost, R9 disclosure); README §2 (agents merged
   into one call; tuner dropped; "Page-Hinkley / ADWIN" → Page-Hinkley), §6, §7 cost line, §8 ("temperature 0" → committed cache +
   repeat check), roadmap; CLAUDE.md scope (6d; B+R; Forest after 6e if time; Jev dropped); REFERENCES_VERIFICATION (step 1).

## 8. Decisions

**Design discussion (user, Nov 19):**
- **D1** C keeps B's alarms (A never detected shifts 1–2).
- **D2** 6c audit = B's gains split + cost of each natural boost.
- **D3** Firewall: the audit is for the paper only; never used for C's inputs or prompt.
- **D4** Inputs: breadth + size, per-arm table, alarm history.
- **D5** Spike check uses calm MIND-small only.
- **D6** Menu: 4 options + one recheck.
- **D7** Windows: recent 3k, before 20k.
- **D8** No framework; plain `anthropic` SDK with structured output.
- **D9** One call, two roles; exploration tuner dropped (γ, R2).
- **D10** Claude Sonnet 5.5, effort medium, cap $30 (superseded by D25–D27).
- **D11** Reproducibility = committed cache.
- **D12** 20-prompt repeat check.
- **D13** Prompt: neutral trade-off; "news event" allowed; no breadth hint.
- **D14** Prompt settled by format fixes only, then frozen; every version shown in the chat.
- **D15** Never-tell list (§2).
- **D16** −detector: even spacing, one k from C's E3 + E4 mean.
- **D17** Fixed menu; action names say what they do; the 63% line says "on its own".
- **D18** Per-arm estimate shown recent and before; field guide in the instructions; prompt v2 approved.
- **D19** Spike check is descriptive, no gate.
- **D20** Judging includes the label table.
- **Also:** Forest Cover for the full model after 6e, if time; Jev (D) dropped. ↪ *Superseded (Nov 20): Forest Cover next, then the LLM with
  category check, both professor-approved (RESEARCH_LOG §5, Nov 20).*

**After the fresh-context review (user, Nov 19):**
- **D21** "The LLM helps" counts either way (fewer clicks lost per shift, or more real-week clicks), against the better rule.
  Replaces 6c R3's LLM clause (the "controller helps" clause is unchanged).
- **D22** Add B+R (rule + recheck, no LLM) so the LLM's judgement is tested apart from the recheck.
- **D23** Prompt: "some or all of what the learner knows"; the short-lived line states the measured duration of natural drops.
- **D24** Cost over the cap projected → stop and ask.

**Cost (user, Nov 19, after seeing whole-project estimates; replaces D10's Sonnet / $30):**
- **D25** Claude Haiku 5.5 for every LLM version; plus a ≈ $1 Sonnet 5.5 agreement check on 50 saved questions.
- **D26** Effort high or medium: both measured at the cost check (< $0.10), the user picks from measured cost and time.
- **D27** Project-wide spending stop $15 across all remaining phases (estimate: ≈ $4–10 required work on Haiku high, ≈ $5–12
  with Forest; ≈ $3–7 / $4–8 on medium).

**Review (fresh-context Opus, Nov 19), applied:** R1 E3-first ordering + paired cache lookup; R2 more alarms without boosts →
upper-bound cost projection; R3 random per-seed offset for −detector; R6 "same alarms" only at the first alarm, gains split for C;
R7 per-shift label table with the E3 cross-check; R9 disclosure; R10 −detector "previous look", looks during boosts skipped; R11
growing lists, `arms_worse` defined; R12 4 seeds for the format check; R13 ledger overshoot stated, output tokens include
thinking, no cache discount assumed; R14 power stated in advance; R15 README/CLAUDE.md wording. R4: the claimed swap of 45.97 /
45.96 is a rounding difference (slow fade 45.965%, NB1 45.974%), so no log change; the plan uses 3 decimals. R5 → D22, R8 → D23.

## 9. Carried to 6e

- **−adaptive exploration:** as defined it equals C (C never changes γ). Decide whether the 6c γ check counts, or whether a full
  model with a γ option is needed (RESEARCH_LOG §5, Nov 19).
- **−forgetting:** LLM sets γ only, no fade: needs its own prompt variant (the pull sentence and the forget actions go; γ options
  come in), shown in the chat when written.
- All four ablations stay in (user, Nov 19).

## Appendix A — Prompt v3 (APPROVED by the user, Nov 19; N = 10,000 from the spike check's surprise durations)

**C (instructions, fixed and cached):**

> You advise the learning part of a news recommender. It has 16 options ("arms"), each a group of news articles. The labels arm_0
> … arm_15 carry no meaning. A neural learner estimates, for each arm, how likely the current user is to click it, and usually
> shows the arm with the highest estimate. All the time, it slowly pulls its weights back toward their starting values, so old
> data gradually loses weight.
>
> A drift alarm has just fired: the learner's recent predictions have become worse than its running average. Alarms have two
> kinds of cause:
> - **Short-lived:** a news event briefly changes what users click. It is often already over by the time the alarm fires, and
>   usually passes within about 10,000 steps; what the learner knows stays valid.
> - **Lasting:** what users click has changed for good, so some or all of what the learner knows is now wrong.
>
> You can make the learner forget faster for a while. After a lasting change, this lets it relearn sooner and saves clicks. After
> a short-lived event, it throws away knowledge that was still right and costs clicks.
>
> **Actions (choose one):**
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
> **Fields.** "recent" = the last 3,000 steps; "before" = the 20,000 steps before that. One step = one user shown one arm.
> - `click_rate`: share of steps where the user clicked the shown arm.
> - `mean_surprise`: average of click (1 or 0) minus the learner's predicted click probability for the shown arm. Below 0 means
>   the learner was too optimistic.
> - `arms_played_enough`: arms shown at least 30 times in the recent window. `arms_worse`: how many of those have a recent
>   surprise below their "before" surprise by more than 2 standard errors.
> - Per arm (only arms shown at least 30 times recently): `play_share` (share of steps it was shown; adds up to 1 across all
>   arms), `click_rate`, `estimate` (the learner's average predicted click probability on the steps it was shown).
> - `look`: 1 on the first look at this alarm, 2 after a recheck.
> - `history`: the previous alarm in this run (steps since it, the action taken, and the change in click rate since then), or
>   null if this is the first.
>
> Reply with `label` (lasting / short_lived / unsure), `action` (one of the five above), and `reason` (one sentence).

**−detector:** identical, except (1) "A drift alarm has just fired: the learner's recent predictions have become worse than its
running average. Alarms have two kinds of cause:" → "This is a scheduled check; it may or may not follow a change. Drops in the
learner's predictions have two kinds of cause:"; (2) in `history`, "the previous alarm" →
"the previous check" (*as built: the field stays `steps_since_previous` in both modes, per §6*).

**−forgetting:** written in 6e (§9).
