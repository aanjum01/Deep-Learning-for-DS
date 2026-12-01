# NeuralBandit++ — paper outline (claims → evidence)

Rev. 3, Nov 25 (audited against the written sections). **Format: ACM Web Conference (WWW), 6–8 pages** (course deliverable; GitHub repo due Dec 1). One line per claim,
the evidence behind it, and whether that evidence exists. Numbers come
from `RESEARCH_LOG.md` — check there before quoting.

**North star (check every section against it; user, Nov 24).**
- *What we set out to do* (approved abstract): make NB1 adapt faster after drift, without losing clicks in normal times, by
  adding forgetting + an alarm + a controller (rule or LLM).
- *What the course asks*: reproduce the base paper, find its gap, a DL/LLM extension, strong baselines, ablations, limitations
  and future work, reproducible code.
- *What we found*: forgetting does most of the work, for free on MIND; the alarm + controller save more at changes but cost
  clicks in normal weeks, so they pay off when changes are frequent; the LLM matches a well-designed rule; on Forest every
  version adapts faster but costs ≈ 1.1 points without drift.

**Writing flow (user, Nov 24).** Order: §4 Method → §3 Setup → §5–8 Results (5 MIND, 6 ablations, 7 Forest, 8 LLM follow-up) → §9 Discussion → §2 Background → §1 Intro →
§10 Conclusion → Abstract. Per section/subsection: discuss → Claude writes a hidden draft (`paper/drafts/claude/`, gitignored,
never shown while the user drafts) and gives keynotes in chat (findings, limitations, decisions and why, the figure/table shown in
chat, references) → the user writes their version in chat → Claude **critiques** the user's version to improve it (accuracy with source, missing points,
concision, clarity; different wording with the same correct meaning is NOT flagged) **plus a link to its draft** for side-by-side → revise the user's version. Final text is copied into
`paper/latex/` **exactly**; any change needs the user's explicit approval. Soft word budget per section (±15%), firm total
≈ 4,500 words (≈ 300 unassigned slack), one rebalance after Results, page count checked in Overleaf after each section; precise
and concise (research paper). Overleaf Premium via GitHub sync; the user commits.
**After every finished subsection and section, Claude updates this outline (user, Nov 25):** mark it DONE, point to the
file, note what the written text added or dropped vs the plan, and update the word tally below.

**Storyline: MIND is the main dataset** (the approved abstract's; everything — window, fade, controllers, LLM, ablations — was built
and tested on MIND first). **Forest Cover is the benchmark**: it reproduces the base paper (the instructor's Figure 1 check) and
then tests whether the final model carries over to the base paper's own drift experiment.

Slide 73's report questions → sections: problem §1 · original method §2 · its limitation 3.2 (the gap) · our DL/LLM idea §4 · why it should
work §4 · how evaluated §3 · did it improve reward/regret §5–8 (5 MIND full model · 6 ablations · 7 Forest · 8 LLM follow-up) · limitations §9.

Status: ✅ evidence exists · **DONE** = section text written and approved (file under `paper/drafts/user/`). All 6f figures and tables
exist (`paper/figures/`, `paper/tables/`); paper tables: Table 1 = MIND, Table 2 = Forest, Table 3 = the LLM versions.

**Word tally (budget ≈ 4,500 total, ±15% per section):** §4 Method ≈ 910 / 800 · §3 Setup ≈ 625 / 500 · §5 MIND ≈ 250 / 350 · §6 ≈ 330 / 350 · §7 ≈ 375 / 350 · §8 ≈ 500 / 350 · §9+§10 ≈ 640 / 450 · §2 ≈ 290 / 225 · §1 ≈ 450 / 400 ·
written so far ≈ 4,410 (§3.1 −25). Over by ≈ 525 so far; absorbed in the rebalance after Results (§5–8).
**Readability rule for every figure:** at most ~5 lines/series per panel; split into panels or move versions to a table otherwise;
same colour = same version in every figure; captions say what to look at.
**Citation rule:** every cited fact read in the full paper and verified in ≥ 2 sources (`REFERENCES_VERIFICATION.md`); a full
citation pass while writing and again at the end. E.g. Page-Hinkley: cite the test's form from Gama et al. 2014 (§3.2.1, App. A)
and its CUSUM origin from Page 1954 (both ✅); ⏳ items (Rauba, Hartland, Liu, Poenaru-Olaru, …) must be verified before use.

---

## 1. Introduction (problem) — **DONE + adversarially reviewed** (Nov 25; ≈ 450 words, two paragraphs; `drafts/user/1-introduction.md`; adopted from Claude's draft with the user's edits; review: the sports jump is a passing spike (13% → 25% → 12% by Nov 13, recomputed), so it motivates react-to-lasting / ignore-spikes; the base paper calls its committees "robust to concept drift" and says NB1 "can adapt … by continuing to learn" (p. 4), so the gap is our replication (§3.2); sports example removed from §3.1 (user OK))
- News recommenders face drift: tastes change, sometimes suddenly. A bandit that keeps its old picks loses clicks for a long time.
- The base paper's gap, without the quote (3.2 quotes "75.000 and 350.000 [steps]", p. 7; don't repeat it): its methods recover
  slowly after drift, and NB1, the best learner without drift, gets worse with every drift.
- Goal: **adapt faster than NB1 after a change, without losing clicks in normal times — on real news data (MIND).**
- Contributions: replication of NB1/2/3 on Forest Cover; a real-news drift testbed (MIND real week + planted shifts); gradual
  forgetting + an alarm + a controller; a controlled test of an LLM controller against simple rules; a check on the base paper's
  own benchmark.

## 2. Background and related work (rewritten Nov 25, user: no repeats of §3/§4) — **DONE + adversarially reviewed** (Nov 25; ≈ 290 words vs ≈ 200–250; `drafts/user/2-background.md`; Krishnamurthy et al. read + logged as R17; EXP3 cited via the base paper only; λ = learning rate (not regularization); 75k–350k quote kept only in §3.2)
- **Planned later (user, Nov 25):** a whole-paper review for unnecessary repeats across sections, and §2 → §4 call-backs; the user has a plan, to run after all sections are written.
- **The base paper's methods, briefly:** NB1 (one network per arm; the greedy-only update itself is explained in 4.1), and
  **NB2/NB3 = committees of 15 networks with EXP3 choosing among them** — explained nowhere else, but in every table and figure.
  LinUCB [li2010contextual] is cited in 3.2.
- **Positioning only (cite, don't re-explain):** drift-aware bandits — sliding-window / discounted UCB (Garivier & Moulines;
  Cheung et al.); loss of plasticity in neural networks (Dohare et al.); LLMs as decision-makers/controllers (to verify).
  Sources we *use* — Gama et al. (window), Kumar et al. (L2 Init), Page-Hinkley, Shaker & Hüllermeier — are explained where used
  (§3, §4); §2 may name them in one line at most.
- **Not here:** the gap and NB1's drift weakness (3.2), the sliding window and forgetting (4.2), the alarm (4.4), the LLM (4.3).
- Budget ≈ 200–250 words.

## 3. Setup and replication — **DONE + adversarially reviewed** (Nov 25; ≈ 670 words vs ≈ 500; review fixes in RESEARCH_LOG)
- **3.1 Datasets and environments — DONE** (`drafts/user/3.1-datasets.md`): MIND [wu2020mind] main (16 category arms, reward =
  any click in the category, only shown categories, context = past clicks by category; tune on MIND-small, report on MIND-large
  without its users, ≈ 2.27M impressions); real week already drifts (daily shares, e.g. sports 11% → 31%); planted shifts at
  300k / 1M / 1.5M (arms relabelled), paired with the same seed's real-week run. Forest Cover [allesiardo2014] = the base paper's
  benchmark, 7 class arms, 2.25M steps, stationary and label rotation every 500k. *Dropped vs plan:* the popularity-rule
  41% → 31% line; 90% user sampling and feature details (repo). Synthetic-shift caveat → §9.
- **3.2 Replication — DONE** (`drafts/user/3.2-replication.md`): Fig 1 (with and without drift); LinUCB [li2010contextual] the
  classical baseline; regret defined in the first sentence (moved from 3.3 for flow, Nov 25); every NB far below Random; NB1 and NB2 below LinUCB in both settings, NB3 only under drift (learns slowly
  early, though its last-100k accuracy edges LinUCB's); LinUCB and NB3 match the base paper (71.9 vs 72, 72.5 vs 73), NB2 higher
  (80.8 vs 76); under drift our NB2 ends below NB3, the reverse of the paper's order; NB1 best without drift but more than
  doubles its mistakes by drift 3; NB2 flat (committee); "Still, the base paper's committee methods, NB2 and NB3, need between
  75.000 and 350.000 [steps]…" (p. 7). *Added vs plan:* the NB2/NB3 swap (checked against the paper's Figure 1, Nov 25).
  *Dropped:* the replication table (decision 5); the label-rotation mechanism (it is 4.1's).
- **3.3 Measures — DONE** (`drafts/user/3.3-measures.md`): opens with Shaker & Hüllermeier
  [shaker2015recovery] (draft accepted as published, Nov 25) for the same-seed comparison and the duration measure our recovery
  time adapts; *lost* (500k window, lower is better); *recovery time* (from the dip, 95% for 10k steps, 10-seed mean curve);
  *normal-week reward*; *pays off at* (per 1M steps, vs NB1); *clear difference* (seed-paired 2 SE, replaces the unpaired test);
  seeds 0–9 unless stated. *Not in the text (captions or tables only):* "> X" recovery bounds, "never" / "better on both",
  the boost-every-alarm alarm note, LinUCB's negative shift-1 loss.
- **Still to place:** the MIND baseline ranking (NB1 46.0% > NB2 45.6% > LinUCB 44.7% > NB3 43.6% > popularity > Random) → §5.

## 4. Method: NeuralBandit++ — **DONE + adversarially reviewed** (Nov 25; ≈ 940 words vs ≈ 800; review fixes in RESEARCH_LOG)
- **4.1 Base learner — DONE** (`drafts/user/4.1-base-learner.md`): why NeuralUCB [zhou2020neural] was planned (uncertainty-
  directed exploration, near-√T guarantee that assumes no drift); MIND-small 41.7% vs NB1 44.6% (LinUCB 43.7%) at higher cost;
  switch to NB1 with the professor's approval (best MIND baseline, Table 1: 45.97%; ≈ 15× faster than NB2/NB3); NB1 trains only
  when its arm was greedy and played (Eq. 1 [allesiardo2014]), so it can't unlearn a stale favourite unless made to forget.
- **4.2 Forgetting — DONE** (`drafts/user/4.2-forgetting.md`): proposal planned a sliding window [gama2014]; W, rebuild every W/5;
  small windows give up 2–3 points (Appendix A), timing-dependent, dead-arm trap (sigmoid(0) = 0.5, zero gradient; one run at
  Random's 20.6%); L2 Init [kumar2024], θ ← θ − ρ(θ − θ₀); why it works (untrained ≈ 0.49 vs trained ≈ 0.23); slow fade
  ρ = 1/987k keeps 45.97% and loses 37% fewer clicks per shift (3,172 vs 5,056; Table 1), never traps. *Dropped:* the
  "pre-registered rule" honest line (user, Nov 25: no reader is misled; all settings shown in Appendix A).
- **4.3 The controller — DONE** (`drafts/user/4.3-controller.md`): natural churn; calm check (MIND-small, no planted shifts):
  natural drops ≤ 15k steps, mostly over when noticed; LLM controller (Claude Haiku 5.5) judges lasting vs passing; inputs (drop
  breadth/size, per-arm table last 3k vs 20k before, previous alarm); never sees step, categories, dataset, shift times; label +
  fixed menu (no change; fade 1/10k–1/50k for 10k–50k; recheck in 3k, once); prompt fixed before the main runs, in the repo;
  compared with boost every alarm and the wait-and-recheck rule (separates judgement from waiting). *Moved:* cost → §9.
  *Not in text:* the 6g variants (§8).
- **4.4 The alarm — DONE** (`drafts/user/4.4-alarm.md`): LLM too slow/costly per step → call on alarms; Page-Hinkley
  [gama2014; page1954] on NB1's surprise (reward − estimate); running sum below the running mean minus a small tolerance at each
  step, alarm when it rises λ above its lowest value; drops only; λ = 90.9 set on MIND-small (≤ 30% boosted), unchanged on
  MIND-large. *Dropped:* ADWIN (unneeded) and the "no rebuilds" line. Forest λ 30.2 and 23k warm-up → §7.
- **Figures:** Fig 2 (architecture) exists; Appendix A (window vs fade) exists.

## 5. Results on MIND — the full model vs the baselines — **DONE + adversarially reviewed** (Nov 25; ≈ 250 words vs ≈ 350) (`drafts/user/5-results-mind.md`)
- **Real week first:** NB1 45.97% highest; full model 45.88% (a little below), above NB2 45.62%, LinUCB 44.72%, NB3 43.57%;
  every learner beats a fixed popularity rule (37.2%) and Random (20.4%). (Places the MIND baseline ranking flagged in §3.)
- **Planted shifts:** baselines get slower every shift (NB1 3,443 → 5,544 → 6,180, recovery 56k; NB2 similar; NB3 and LinUCB lose
  far more at shifts 2–3); full model 2,087 / 2,760 / 2,965, about half of NB1's at shifts 2–3, recovery 19k; clearly faster at
  every shift (Table 1), most visible at shifts 2–3 in Fig. 3; NB1 lingers > 100k after shift 3.
- **Together:** beats NB2 in both experiments; gives up ≈ 1,900 clicks over the real week, saves ≈ 2,450 per shift → ahead of NB1
  when shifts come more than about once every 1.3 weeks (0.38 per 1M steps).
- *Dropped vs plan:* the slow-fade bridge to §6 (user: no teasers); "LLM vs rule" moves to §6 (seeds 0–9) and §8 (seeds 10–19).
  Fig. 3 redone (3 lines + small legend, NB2 orange).

## 6. Ablations (MIND) — **DONE + adversarially reviewed** (Nov 25; ≈ 330 words vs ≈ 350; `drafts/user/6-ablations.md`) — rows = Fig 4, as built
| Fig 4 row | Result | Status |
|---|---|---|
| Forgetting (slow fade vs plain NB1) | 1,883 ± 158 saved per shift; normal week +185 ± 397 (not clear) → **forgetting contributes, for free** | ✅ |
| Alarm (full model vs LLM on a timer) | ≈ 490 saved per shift; ≈ 1,600 lost per normal week (both clear) | ✅ |
| Alarm + controller (full model vs slow fade) | ≈ 570 saved per shift; ≈ 1,700 lost per normal week → pays off at ≈ 1.5 shifts per 1M steps (≈ 3 per week) | ✅ |
| LLM judgement (full model vs wait-and-recheck rule) | no clear effect on seeds 0–9 | ✅ |
| Extra exploration (with vs without) | ≈ 370 more clicks lost per shift (clear) → not adopted | ✅ |
| One line in the text | removing forgetting from the full model (exploration only) is worse than plain NB1 at every shift | ✅ |

## 7. Does it carry over to the base paper's benchmark? (Forest) — **DONE + adversarially reviewed** (Nov 25; ≈ 375 words vs ≈ 350; `drafts/user/7-forest.md`; para 4 = the LLM acts too rarely, not timing) — moved before the LLM follow-up (user, Nov 25): Forest shows the too-early first look that motivates §8
| Claim | Evidence | Status |
|---|---|---|
| Every forgetting version loses **at least 2× fewer** answers than NB1 at drifts 2–3 (slow fade ≈ 2.1–2.4×, full model ≈ 2.3–3.0×, boost every alarm ≈ 5.6–8×) | Table 2 | ✅ |
| But not free here: −1.1 points in normal times; full model ≈ even with NB2 (pays off 0.19 vs 0.16) | Table 2 | ✅ |
| Boost every alarm recovers fastest (≈ 19k lost per drift, recovery 105k) — one sentence pointing to Table 2 | Table 2 | ✅ |
| Forest settings: base fade 1/1M, λ = 30.2, 23k-step warm-up (NB1's start-up learning) | RESEARCH_LOG Forest full model | ✅ |
| The problem that motivates §8: the LLM's first look came ≈ 40 steps after a drift (15–90, median 41), when its 3k window was ≈ 99% pre-drift, so it often said "no change" too early (seeds 0–9: "no change" at the first look on 17 of 40 drift windows, 15 never boosted; two late answers cost 148.5k and 184.9k answers; seeds 10–19, drifts 1–3: final "no change" 10/30) | RESEARCH_LOG Forest full model RESULTS; `tables/llm_behaviour.md` | ✅ |

## 8. Improving the LLM (6g, disclosed follow-up, fresh seeds 10–19) — **DONE + adversarially reviewed** (Nov 25; ≈ 500 words vs ≈ 350; `drafts/user/8-improving-llm.md`; review fixes 1–9 applied: check builds on looks later, both run on both datasets, NB1 learns from neither exploration, Table-3-only "not clear", fade rate vs looks later (19% vs 8%); Forest first, then MIND, then the full model vs rule repeat; added: how each change works + check cost, disclosure, why the check costs clicks on MIND (checks natural alarms almost as often); dropped: per-version mean losses, 650/680 click numbers and 334/0.04 (in Table 3), 9-of-10 seeds, many-tests note → §9)
| Claim | Evidence | Status |
|---|---|---|
| Two ideas: **look later** (3k after the alarm), **check other arms** (short random burst before deciding) | prompts, burst checks | ✅ |
| MIND: the check helps recognise real shifts, not ignore false alarms → costs clicks in normal weeks; looking later is a trade | Table 3 | ✅ |
| Forest: looking later cuts the final "no change" after a real drift from **10/30 to 1/30** (drifts 1–3) and removes the catastrophic drifts; the check was chosen at 21/30 real drifts and 0/94 calm alarms; pre-registered claims: no clear effect | `tables/llm_behaviour.md`, Fig 5, Table 3 | ✅ |
| Per-drift losses (one dot per seed × change) | Fig 5 | ✅ |
| LLM behaviour counts (as numbers in the text, not a table) | `tables/llm_behaviour.md` | ✅ |

## 9. Discussion and conclusion (one section, user Nov 25) — **written + adversarially reviewed, fixes applied** (Nov 25; ≈ 640 words vs ≈ 450; `drafts/user/9-discussion-conclusion.md`; user comments 1–8 applied; FINAL for now — no trimming until all writing is done (user, Nov 25))
- Answer: **yes on MIND** (faster, nearly free); **on Forest faster but not free**. Same trade-off, different sizes of the two costs.
- **Framing (decision 3): forgetting is the main contribution** (the ablation's largest, cost-free piece; slow fade alone pays off
  at 0.05 changes per 1M steps on MIND). The alarm + controller cut losses further at every shift but cost clicks in normal
  weeks (full model vs slow fade: ≈ 570 saved per shift, ≈ 1,700 lost per normal week → worth it at ≈ 3+ shifts per week):
  **a good fit for data where changes are frequent** (untested here). The LLM matches a well-designed rule, at most slightly
  better; *when* it looks mattered more than *what* it sees.
- **Limitation / future work: false alarms.** The alarm's normal-week cost comes from false alarms; if real changes could be told
  from false alarms reliably, the alarm + controller (and the LLM, whose job is exactly that judgement) would keep their gain at
  shifts with less normal-week cost.
- **Small model (moved from 4.3, Nov 25):** every LLM version uses Claude Haiku 5.5 for budget (≈ $0.0007 per decision; project
  LLM spend $3.46 of a $15 stop). When Claude Sonnet 5.5 re-answered 50 saved alarms it chose the same action 35/50 (70%), so a
  stronger model might decide differently — future work.
- **Compute limits shaped the design:** NeuralUCB dropped partly for cost (4.1); the full model is built on NB1, although NB2's
  committee was the most drift-robust baseline (flat regret after drifts) — **fading on NB2 is future work**, not run for time
  (≈ 15× the cost). Numbers to cite (Table 2, Forest, seeds 0–9): NB2 loses 31.2k / 46.0k / 47.4k answers at drifts 1–3 vs the
  full model's 23.5k / 47.4k / 50.5k, and pays off at 0.16 drifts per 1M steps vs the full model's 0.19 — on Forest, NB2 alone
  nearly matches the full model. **Hypothesis (not tested):** the committee and forgetting help in different ways, so fading on
  NB2 could beat both. Say it as a hypothesis, not a result.
- **Many tests (moved from §8, Nov 25):** 32 comparisons fixed before the 6g runs (Table 3's first four rows × three changes + the no-change measure × both datasets); by chance about 1 in 20 passes 2 SE, so 1–2 could be luck; 7 were clear, all on MIND, so most are real.
- 10 seeds per test, heavy-tailed drift losses; fresh-seed comparisons post hoc; one LLM and prompt family; planted shifts are
  synthetic (the real week's natural drift is the counterweight); Forest ablations partial; recovery time adapts Shaker &
  Hüllermeier's duration measure with our own 10k-step and 500k-window choices; MIND data not shared (license).

- **Agreed limitation + future-work list (user, Nov 25; §9 and the conclusion become one section, "Discussion and conclusion"):**
  - Must have: false alarms drive the normal-week cost + MIND has no change-free reference (some "false" alarms may be real short
    changes); small Anthropic LLM, one prompt style, for cost (Sonnet agreed 35/50; larger/other-company models or prompts may judge
    differently); forgetting only on NB1 (on Forest NB2 alone nearly matched the full model; fading on NB2 ≈ 15× compute); 10 seeds,
    a few very bad drifts swing the means (more seeds not possible in time/compute); planted shifts artificial (real week = counterweight);
    every planted change hits every arm (single-topic changes and MIND subcategories untested); Forest forgetting costs ≈ 1.1 points.
  - One clause: 32 tests / 7 clear; §8 designed after results; Forest ablations partial; one real MIND week; logged data, not live users.
  - Future work: stronger base learner — NeuralUCB has a stationary-data guarantee NB1 lacks but only ran on MIND-small (41.7% vs NB1
    44.6%; whether MIND's drift explains that is untested), never in full runs; fading on NB2; larger/other LLMs; subcategories.
  - Dropped: prompt-style detail beyond the LLM line, NB1-learns-only-greedy (§4), per-dataset tuning, recovery-measure choices,
    MIND license, LLM cache, speed/cost.

## 10. Conclusion — three sentences.

---
## Decisions (user, Nov 24)
1. **Figure 1 = baselines only** (Random, LinUCB, NB1, NB2, NB3): a clean replication of the base paper. Our versions go in
   their own figures and tables.
2. **Adaptation time = "duration from the start of the dip"** (the measure used since 6b), defined once in 3.3. *Updated Nov 25:*
   the rough Phase 4 measure is not used; 3.2 quotes the paper's 75k–350k without comparing a number of ours.
   **Fig 3 keeps NB2** (strongest existing baseline; user, Nov 24), not boost every alarm.
3. **Framing (user, Nov 24, after a fresh-reader test of the figures):** be honest — forgetting is the main contribution found in the
   ablation; the alarm + controller help more when changes are frequent (a use case for untested datasets); telling false alarms
   apart is the limitation that, if solved, would make the alarm and the LLM pay off more. "Full model (LLM)" stays the name of the
   complete system, but the paper does not present the LLM as the source of the gain.
   **Story order (user, Nov 24):** the paper is framed by the goal we set out with (approved abstract): improve adaptation after
   drift by adding forgetting + an alarm + a controller (rule or LLM) to NB1, built as one system. The results then say honestly
   which piece did the work: the ablation finds forgetting gives most of the gain for free; the alarm + controller add more at
   changes, at a normal-time cost that pays off when changes are frequent.
4. **Writing tool and length (user, Nov 24):** the paper is written in **Overleaf** with ACM's official `acmart` template
   (`sigconf`; double-column; citations via one verified `.bib` + `\bibliographystyle{ACM-Reference-Format}`, numbered). Aim for
   **8 pages of main text, references not counted**; appendix after the references, assumed not to count until the professor
   says otherwise. Tables from `paper/tables/*.tex`, figures from `paper/figures/*.pdf`.
5. **Tables renumbered (user, Nov 25):** the replication table is dropped from the paper (Fig 1 carries the replication, the
   instructor's criterion: cumulative regret vs the paper's Figure 1, beat LinUCB); its key accuracies go in one §3 sentence.
   Paper tables: **Table 1 = MIND** (was 2a), **Table 2 = Forest** (was 2b), **Table 3 = the LLM versions**.
6. **"The base paper" (user, Nov 25):** the Introduction names it once ("the NeuralBandit methods of Allesiardo et al.
   [allesiardo2014], which we call the base paper"); every later section says "the base paper" (with the citation where a fact
   or quote is taken from it). Never "the 2014 paper".
