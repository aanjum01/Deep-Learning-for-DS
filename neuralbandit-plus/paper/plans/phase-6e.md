# Phase 6e — Ablations: adaptive exploration and forgetting, tested for real

**Status: DONE (2026-11-19).** Results: RESEARCH_LOG §8, entries "Phase 6e results" (pointer at the top of §6). *Was:* **APPROVED (user, 2026-11-19), rev. 2 with prompts v2.** Rev. 1 after the 6e design discussion (E1–E11); rev. 2 applies the
fresh-context review (R1–R12) and the user's decisions on it (E12–E13).
Order: build → `/simplify` + `/code-review` → tests → prompts shown in chat → format check (calm MIND-small) → claims pre-registered
→ rehearsal → **CHECKPOINT** → 40 MIND-large runs (E3 first, then E4) → component table → report.

**Plain names** (letters in brackets match earlier files):
- **Full model** = the LLM controller from 6d (`NB1-LLM_C`): NB1 + slow fade + sensitive alarm + Claude Haiku 5.5, may look again.
- **Full model + exploration** (`NB1-LLM_Explore`, new): the same, plus a yes/no "explore more" on every decision.
- **Exploration only, no forgetting** (`NB1-LLM_NoForget`, new): no fade at all; the LLM can only raise exploration.

## 1. Goal and why

Finish the four core ablations so every component of the final model has its contribution measured.

| Why | Source |
|---|---|
| "Remove one component at a time … Measure what actually caused the improvement" | Course slide 68 (Ablation studies) |
| Professor: "appropriate baselines and ablation studies to evaluate the contribution of each component" | Slack, Nov 18 |
| Core 4 ablations: −controller, LLM → rules, −adaptive exploration, −forgetting | CLAUDE.md scope (Nov 13, renamed Nov 18) |
| Abstract: the controller agents "adjust exploration settings" | Approved abstract (Oct 5) |
| −adaptive exploration and −forgetting both assume a controller that sets γ, removed in 6c (R2): they must be redefined | RESEARCH_LOG §5 (Nov 19) |
| User, Nov 19: test them for real (option 2), not by reframing | 6e discussion, E1 |

## 2. Design (decided Nov 19)

- **Full model + exploration (E2–E4):** the full model's answer gains one field, `explore_more` (true / false). If true, NB1's exploration
  rate γ goes from 0.005 to **0.2** for as long as the chosen action lasts: 3,000 steps for `recheck_in_3k_steps` or `no_change`; the
  forgetting period (10k / 20k / 50k) for a forget action. γ then returns to 0.005. Everything else (alarm, fade, menu, windows) is as
  6d. Exploration plays never train NB1 (Eq. 1 as printed) but are recorded and appear in the per-arm table. 0.2 is new (6c's grid
  stopped at 0.05). It is chosen so other arms become visible in a 3k-step look; it is derived from the 3k window and the 30-play
  minimum, not from the planted shifts (R7). Measured on MIND-large (seed 0, first 200k steps): **8.4 available arms per step**
  (median 9, 10th–90th percentile 2–13). At γ 0.2, a 3k-step look has ≈ 600 random showings over 16 categories, ≈ 37 each on
  average: popular categories become visible (≥ 30), rare ones may not. A new, untuned value; disclosed.
- **Learning-step weight held at normal while exploring (E12, R1):** NB1 weights each greedy update by 1/P(k̂) (Eq. 1). At γ 0.2 that
  weight would rise from 1.004 to 1.214 (+21%), so "explore more" would also mean "learn harder". While γ is raised, the weight is
  held at its base-γ value 1/(1 − 0.005 + 0.005/K), K = available arms at that step. So "explore more" changes only which arms are
  shown. A documented deviation from Eq. 1, applied only during exploration; tested.
- **Implementation (R4):** every exploration period reuses the boost path: a "boost" that sets γ (and keeps ρ unchanged: the current
  ρ, or 0 in the no-forgetting version). `_calm()` restores γ, so the alarm pause, the PH restart and the order "period ends → second
  look" use existing, tested code. "No change + explore more" therefore also pauses the alarm for 3k steps (R5); the prompt says so.
- **Exploration only, no forgetting (E2):** base fade ρ = 0 and no boosts. Menu: `no_change`; `explore_more_for_10k_steps`,
  `_20k_steps`, `_50k_steps` (γ 0.2 for that long); `recheck_in_3k_steps`. An exploration period is handled like a boost: PH is not fed
  and alarms are ignored during it, and PH restarts after it. Same alarm, λ 90.9 unchanged (E6; 6c R8 precedent); its alarm count is
  reported as is.
- **Explored share (E10):** in the two new versions only, the summary gains `explored_share` {recent, before}: the share of steps
  that were random exploration plays (played arm ≠ NB1's best estimate). The LLM can then account for the click drop its own
  exploring causes. The full model's inputs stay exactly as in 6d (no new cache keys).
- **Every exploration period pauses the alarm (E11):** any period with raised γ counts as "busy", like a boost or a recheck wait: PH
  is not fed, alarms are ignored, PH restarts afterwards. So the alarm never fires on the random showings themselves.
- **Final model unchanged (E7):** the full model stays the 6d LLM controller whatever "full model + exploration" shows. If adding
  exploration clearly helps, that is reported as the contribution of adaptive exploration; the other ablations are not re-run.
- **Model and settings:** Claude Haiku 5.5, effort high (6d D25–D26); project-wide $15 stop (D27); same windows, alarm and cache
  rules as 6d (E4 replays E3's answers before 300k).
- **Prompts (E4):** the 6d prompt v3 with the exploration mechanism stated factually, never when or why to use it (Appendix A). Shown
  in the chat before use; tried on calm MIND-small for format only, then frozen.
- **Disclosures:** γ 0.2 is new; the "explore more" option overlaps the "check other categories" idea (deferred then; approved Nov 20 as "the LLM with category check") (an LLM may use it to
  look at other arms). That is allowed here because the prompt states only the mechanism.

## 3. Ablation map (what each comparison measures)

| Component | Compared (seed-paired) | Data |
|---|---|---|
| Forgetting ("forgetting replaced by exploration", E13) | **headline:** full model + exploration vs exploration only, no forgetting (both can explore; only forgetting differs, menus differ slightly in exploration length). Also: full model vs exploration only; plain NB1 vs slow fade | new (6e); 6b part 2 |
| Adaptive exploration | full model + exploration vs full model (here the run *with* the component is new; if it helps: "adding it helps (not adopted)", R6) | new (6e) |
| Alarm | full model vs LLM on a schedule | 6d |
| LLM's judgement | full model vs wait-and-recheck rule (also vs the boost-every-alarm rules) | 6c, 6d |
| Controller as a whole | full model vs slow fade alone | 6b part 2, 6d |

## 4. Steps

1. **Build** (§5) → `/simplify` + `/code-review` → tests (§7).
2. **Prompts** (Appendix A) shown in the chat for approval.
3. **Format check** (calm MIND-small, seeds 100–103, both new versions): format fixes only (any change → shown in chat); freeze.
4. **Claims pre-registered** in RESEARCH_LOG (§7.4 wording) before any MIND-large run.
5. **Rehearsal** (MIND-small trial shifts 50k/100k/150k, seed 100; calm twin first). Mechanics only.
6. **CHECKPOINT** (user).
7. **Runs:** both new versions on MIND-large E3 (seeds 0–9, 20 runs), then E4 (20 runs). ≈ 1.5 h; ≈ $0.50–1.
8. **Component table** (§3) with seed-paired differences per shift and on E3; recovery table and label/action reports; report.

## 5. Files

| File | What | Who |
|---|---|---|
| `algorithms/neuralbandit.py` | `NeuralBandit1Ctrl`: a decision may carry `"gamma"` and `"gamma_length"`: γ is set for that many steps, then back to the base γ. Every raised-γ period is "busy" like a boost (PH not fed, alarms ignored, PH restarts after; E11). Records a per-step "explored" flag (played ≠ greedy); `summary()` adds `explored_share` only when param `explore` is set (E10). Diagnostics add `alarm_gamma`. Rules A/B and the 6d LLM controller unchanged bit-for-bit | Opus |
| `llm/client.py` | three menus (`base` = 6d, `explore` = 6d + `explore_more` true/false, `noforget` = no change / explore more for 10k, 20k, 50k / recheck), each with its own schema; the config names the menu (`llm.menu`), and the menu is part of the cache key (R8); forget actions rejected under `noforget` (tested) | Opus |
| `llm/controller.py` | maps `explore_more` / explore actions to `{"gamma": 0.2, "gamma_length": …}`; γ value and the `explore_more` length from the policy's config (*as built: the 10k/20k/50k lengths of the no-forgetting actions are fixed in `llm/client.py` `EXPLORE`*) | Opus |
| `llm/prompts/controller_explore_v2.txt`, `controller_noforget_v2.txt` | Appendix A | Opus |
| `tests/test_llm_controller.py` | §7 | Opus |
| `configs/phase6e_*.yaml` | format check, rehearsal (calm + shifted), E3, E4; labels `NB1-LLM_Explore`, `NB1-LLM_NoForget` | Opus (mechanical) |
| `scripts/make_recovery.py`, `scripts/llm_report.py` | add the two labels; a `components` subcommand that prints §3's table | Sonnet agent, checked |

## 6. Settings and sources

| Setting | Value | Source |
|---|---|---|
| Base | as 6d full model (NB1 C 1, λ 1, γ 0.005, fade 1/987k, PH λ 90.9, windows 3k/20k, recheck 3k) | 6d plan |
| Raised γ | 0.2 while "explore more" lasts | E3 (user, Nov 19) |
| Exploration lengths | as the chosen action (full + exploration); 10k / 20k / 50k (no forgetting) | E2 |
| No-forgetting fade | ρ = 0, no boosts; λ 90.9 kept (the surprise stream barely changes: the base fade 1/987k is tiny; 6c R8) | CLAUDE.md scope; E2, E6; R12 |
| Learning-step weight while exploring | held at base γ: 1/(1 − 0.005 + 0.005/K) | E12 |
| Available arms (MIND-large) | 8.4 per step on average (median 9) | measured Nov 19, seed 0, first 200k steps |
| Model | Claude Haiku 5.5, effort high, $15 project stop | 6d D25–D27 |
| Seeds | MIND-large E3 + E4, seeds 0–9 | E5 (README §8's "5 for ablations" updated) |

## 7. Done-check

1. **Tests:** the 6d LLM controller and rules A/B bit-identical after the change; γ = 0.2 exactly for the chosen length, then back to
   0.005, including when the period ends on the same step as a second look (R4); the greedy-update weight stays at its base-γ value
   while γ is raised (E12); an exploration period pauses PH and restarts it after; the no-forgetting version keeps ρ exactly 0 and
   never applies a boost; schemas accept/reject per menu (forget actions rejected under `noforget`); a refusal or invalid answer
   leaves γ unchanged; `alarm_gamma` diagnostics; cache replay identical, incl. E4 replaying E3 before 300k with the new field (R11).
2. **Prompts** approved and frozen (hashes logged); format check: all answers valid.
3. **40 runs** complete and finite; E4 = E3 bit-for-bit before 300k.
4. **Claims written in advance** (E8; seed-paired 2 × SE = "clear"; per shift, never averaged):
   - **"A component contributes"** if the version without it, against the full model, is clearly worse (clearly more clicks lost at
     ≥ 1 shift, or clearly fewer real-week clicks) and clearly better on neither. **"No clear effect"** if neither. **"Removing it
     helps"** if the version without it is clearly better on one and clearly worse on neither.
   - For adaptive exploration the run *with* it is new: "contributes" if full model + exploration is clearly better than the full
     model by the same rule.
   - Power: with 10 seeds, per-shift differences under ≈ 700 clicks read "no clear effect". About 8 comparisons (3 shifts + E3 ×
     2 components) at 2 × SE: an occasional "clear" result may be chance (R10). Seed pairs stay valid but get noisier once a run's
     random draws diverge from the full model's at its first exploration (R10).
   - **Expected in advance (E13, R3):** "exploration only, no forgetting" should be clearly worse. Exploration never trains NB1
     (Eq. 1), so it cannot speed recovery. From the 6c γ check (γ 0.05 permanently cost 1.18 points), γ 0.2 costs ≈ 4–5 points while
     on: ≈ 140 clicks per 3k-step look, ≈ 2,400 per 50k-step period. A "forgetting contributes" verdict is therefore largely
     expected; the informative numbers are how often the LLM chose to explore and what it cost.
   - Reported, not gates: how often "explore more" was chosen and in which situations; alarm counts (no forgetting); cost.
   - Notes for the paper: `explored_share` counts played ≠ greedy, so random draws that land on the greedy arm (probability γ/K) are
     not counted; after an exploration period the next look's "before" window still holds explored steps (R9).
5. **Docs:** RESEARCH_LOG, README (ablation list, roadmap, §8 seeds line), CLAUDE.md line 8 and scope (the final controller sets the
   fade only; γ control tested in 6e and, if it helps, "not adopted", R6).

## 8. Decisions (user, Nov 19, 6e design discussion)

- **E1** Test both exploration ablations for real (option 2), not by reframing.
- **E2** Shape: a yes/no `explore_more` on every action of the full model; no-forgetting menu = no change / explore more for
  10k, 20k, 50k / recheck.
- **E3** Raised γ = 0.2.
- **E4** Prompt states the mechanism only (incl. "they do appear in the per-arm table"), never when or why to use it.
- **E5** 10 seeds.
- **E6** No-forgetting keeps λ 90.9 unchanged.
- **E7** Final model stays the 6d LLM controller; exploration's effect is reported, other ablations not re-run.
- **E8** Claims wording as §7.4.
- **E10** Summary gains `explored_share` (new versions only).
- **E11** Every exploration period pauses the alarm.
- **E12** While exploring, NB1's learning-step weight is held at its normal (base-γ) value.
- **E13** Forgetting: two pairs reported, headline = full model + exploration vs exploration only; named "forgetting replaced by
  exploration"; the expected loss written in advance.
- **Review (fresh-context Opus, Nov 19), applied:** R1 → E12; R2/R3 → E13; R4 exploration reuses the boost path; R5 the alarm pause
  during "no change + explore" stated in the prompt; R6 "adding it helps (not adopted)" + CLAUDE.md wording; R7 measured arm count
  and arithmetic; R8 menus named in config and cache key; R9–R10 paper notes; R11 tests; R12 λ note.
- **E14** Prompt edits (user, Nov 19): "you see new data only at a recheck or at a later alarm" (both); "the learner keeps learning
  from new data on its normal steps" (no forgetting); `history.last_action` shows "+ explore_more" when the last decision explored
  (full model + exploration); the alarm pause stated for every kind of period. Prompts are now v2.
- **E9** The 6d claim's "better of the three rules": reported against each rule; headline vs the wait-and-recheck rule (same setup
  minus the LLM's judgement). A clarification made after the 6d results; disclosed.
- **Also:** Forest Cover for the full model on the weekend after 6e; then ask the professor (Forest, improved LLM, exploration).
  ↪ *Superseded (Nov 20): the professor approved both; order = Forest Cover, then the LLM with category check (RESEARCH_LOG §5, Nov 20).*

## Appendix A — Prompts v2 (drafts; v1 + the user's four edits E14, Nov 19)

**Full model + exploration (`controller_explore_v2.txt`):**

> You advise the learning part of a news recommender. It has 16 options ("arms"), each a group of news articles. The labels arm_0
> … arm_15 carry no meaning. A neural learner estimates, for each arm, how likely the current user is to click it, and usually
> shows the arm with the highest estimate. All the time, it slowly pulls its weights back toward their starting values, so old
> data gradually loses weight.
>
> A drift alarm has just fired: the learner's recent predictions have become worse than its running average. Alarms have two
> kinds of cause:
> - Short-lived: a news event briefly changes what users click. It is often already over by the time the alarm fires, and
>   usually passes within about 10,000 steps; what the learner knows stays valid.
> - Lasting: what users click has changed for good, so some or all of what the learner knows is now wrong.
>
> You can make the learner forget faster for a while. After a lasting change, this lets it relearn sooner and saves clicks. After
> a short-lived event, it throws away knowledge that was still right and costs clicks.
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
> Exploration. Normally the learner shows a randomly chosen arm on 0.5% of steps instead of its best estimate. If you set
> `explore_more` to true, it does so on 20% of steps for as long as your chosen action lasts (3,000 steps for `no_change` or
> `recheck_in_3k_steps`; the forgetting period for a forget action), then returns to 0.5%. The learner does not learn from those
> steps, and they cost clicks. They do appear in the per-arm table.
>
> No new alarm fires while a forget period, a recheck wait or raised exploration is running. You see new data only at a recheck
> or at a later alarm.
>
> Fields. "recent" = the last 3,000 steps; "before" = the 20,000 steps before that. One step = one user shown one arm.
> - `click_rate`: share of steps where the user clicked the shown arm.
> - `mean_surprise`: average of click (1 or 0) minus the learner's predicted click probability for the shown arm. Below 0 means
>   the learner was too optimistic.
> - `arms_played_enough`: arms shown at least 30 times in the recent window. `arms_worse`: how many of those have a recent
>   surprise below their "before" surprise by more than 2 standard errors.
> - Per arm (only arms shown at least 30 times recently): `play_share` (share of steps it was shown; adds up to 1 across all
>   arms), `click_rate`, `estimate` (the learner's average predicted click probability on the steps it was shown).
> - `explored_share`: share of steps that were random exploration (the shown arm was not the learner's best estimate).
> - `look`: 1 on the first look at this alarm, 2 after a recheck.
> - `history`: the previous alarm in this run (steps since it, the action taken, with "+ explore_more" if it
>   explored, and the change in click rate since then), or null if this is the first.
>
> Reply with `label` (lasting / short_lived / unsure), `action` (one of the five above), `explore_more`
> (true / false), and `reason` (one sentence).

**Exploration only, no forgetting (`controller_noforget_v2.txt`):**

> You advise the learning part of a news recommender. It has 16 options ("arms"), each a group of news articles. The labels arm_0
> … arm_15 carry no meaning. A neural learner estimates, for each arm, how likely the current user is to click it, and usually
> shows the arm with the highest estimate.
>
> A drift alarm has just fired: the learner's recent predictions have become worse than its running average. Alarms have two
> kinds of cause:
> - Short-lived: a news event briefly changes what users click. It is often already over by the time the alarm fires, and
>   usually passes within about 10,000 steps; what the learner knows stays valid.
> - Lasting: what users click has changed for good, so some or all of what the learner knows is now wrong.
>
> You can make the learner explore more for a while: show a randomly chosen arm on 20% of steps instead of 0.5%. The learner does
> not learn from those steps, and they cost clicks. They do appear in the per-arm table. The learner keeps learning from new data on
> its normal steps.
>
> No new alarm fires while a recheck wait or raised exploration is running. You see new data only at a recheck or at a later alarm.
>
> Actions (choose one):
> - `no_change`
> - `explore_more_for_10k_steps`
> - `explore_more_for_20k_steps`
> - `explore_more_for_50k_steps`
> - `recheck_in_3k_steps`: change nothing now; you will see this alarm again with 3,000 more steps of data. Allowed only when
>   `look` is 1.
>
> Fields. "recent" = the last 3,000 steps; "before" = the 20,000 steps before that. One step = one user shown one arm.
> - `click_rate`: share of steps where the user clicked the shown arm.
> - `mean_surprise`: average of click (1 or 0) minus the learner's predicted click probability for the shown arm. Below 0 means
>   the learner was too optimistic.
> - `arms_played_enough`: arms shown at least 30 times in the recent window. `arms_worse`: how many of those have a recent
>   surprise below their "before" surprise by more than 2 standard errors.
> - Per arm (only arms shown at least 30 times recently): `play_share` (share of steps it was shown; adds up to 1 across all
>   arms), `click_rate`, `estimate` (the learner's average predicted click probability on the steps it was shown).
> - `explored_share`: share of steps that were random exploration (the shown arm was not the learner's best estimate).
> - `look`: 1 on the first look at this alarm, 2 after a recheck.
> - `history`: the previous alarm in this run (steps since it, the action taken, and the change in click rate since then), or
>   null if this is the first.
>
> Reply with `label` (lasting / short_lived / unsure), `action` (one of the five above), and `reason` (one sentence).
