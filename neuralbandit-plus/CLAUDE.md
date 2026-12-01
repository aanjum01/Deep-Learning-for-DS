# CLAUDE.md — NeuralBandit++ (Deep Learning for DS final project)

## Project
Reproduce Allesiardo, Féraud & Bouneffouf (2014), "A Neural Networks Committee for the
Contextual Bandit Problem" (NeuralBandit1/2/3), then extend it as NeuralBandit++:
**NB1** + gradual forgetting (weights fade toward their initial values, "L2 Init") + an LLM controller
(one call per Page-Hinkley alarm, drift-monitor + memory-manager roles) that boosts NB1's **fade rate** while NB1 picks
actions. γ control was tested in 6c and 6e and not adopted (raising it never helps NB1: exploration plays never train it; γ = 0 vs 0.005 is ≈ 0.05 points better seed-paired on MIND-small, disclosed in RESEARCH_LOG).
Goal: faster adaptation after concept drift. Datasets: UCI Forest Cover Type, Microsoft MIND.
Full plan, experiments (E1–E4) and metrics: see README.md.

**Base learner changed from NeuralUCB to NB1 (Nov 18, professor-approved, see RESEARCH_LOG §5).** The approved
abstract still says NeuralUCB. Where it differs, this file and the research log are what count:
(1) NB1 is the base, not NeuralUCB; (2) exploration stays NB1's fixed γ = 0.005 (drift-adaptive γ was tested in 6c/6e and
not adopted), not a per-context uncertainty bonus; (3) no regret-guarantee claim; (4) ablation "−UCB" → "−adaptive exploration";
(5) **"sliding window memory" → gradual forgetting** (user, Nov 18, after 6b / 6b part 2): fading met the paper's goal on MIND (faster
adaptation than NB1, same clicks, never trapped; on Forest it adapts faster but costs ≈ 1.1 points stationary vs NB1); the window cost clicks, hit the dead-arm trap and depended on rebuild
timing. The window stays in the paper as the forgetting method tried and rejected; ablation "−sliding window" → "−forgetting".
**Judge every rule and result against the primary question first:** adapt faster after drift than NB1 without losing clicks
— reported as gain (answers/clicks lost per drift) + cost (accuracy on a no-drift stream vs NB1) + a break-even line
(how often drifts must happen to come out ahead); user decision Nov 23, RESEARCH_LOG §5.
Check both halves on every dataset, and never carry a MIND-only conclusion to Forest (or back) without saying so.
The professor's requirement (Nov 18): appropriate baselines plus ablations that show each component's contribution.
Phase 6a (NeuralUCB) is **closed** (user, Nov 18). It was built, reviewed and tuned on MIND-small, and has no full runs.
In the paper it is the method tried and replaced. Do not run or extend it.

## Deadlines
- Paper (6–8 pp, ACM WWW format) + this repo: working target Sun Nov 29, 2026, 11:59 PM (official: Dec 1)
- Presentation + demo: Mon Dec 14, 2026
- Checkpoint Wed Nov 18: NB2 must beat LinUCB on Forest Cover (instructor's success criterion:
  cumulative regret vs. paper Figure 1; NeuralBandit must do better than LinUCB)

## Scope (decided Nov 13, 2026 — short on time, do not add work beyond this)
- Baselines (course slide "Baselines"): NB1, NB2, NB3 + exactly ONE classical baseline = LinUCB
  (chosen because the instructor's check is "beat LinUCB"). Random kept as a sanity line only.
  Banditron and CTS are NOT built.
- Every baseline runs in every environment the method runs in (slide: "identical environments and
  evaluation protocols") — Forest Cover AND MIND, not just Figure 1.
- Ablations = core 4 + −detector, each changing one piece of the full model (NB1 + slow fade + alarm + LLM controller), as RUN
  (6c–6e, MIND E3 + E4, 10 seeds): −controller (NB1 + fixed slow fade; 6b part 2); LLM → rules (boost on every alarm, 6c; wait
  and recheck `NB1-Ctrl_BR`, 6d); −detector (the LLM on a fixed schedule, 6d); −adaptive exploration = full model vs full model
  + "explore more" (`NB1-LLM_Explore`, 6e; was "−UCB"); −forgetting = no fade, the LLM may only raise exploration
  (`NB1-LLM_NoForget`, 6e; was "−sliding window"). Component table: `python scripts/llm_report.py components`.
  The window is not re-tested in the ablations (not part of the final model; 6b is the design comparison). Run on MIND E3 + E4 only (user, Nov 17); E2 only if time allows. The full model runs E1–E4.
- Phase 6 = modular sub-phases (user, Nov 17; base changed to NB1 on Nov 18): 6a NeuralUCB alone (CLOSED: built, tuned
  on MIND-small, no full runs; replaced by NB1), 6b NB1 + window (DONE: reset + retrain, `NeuralBandit1SW`; results phase6b_mind_e3/e4), 6b part 2 gradual
  forgetting (DONE: `NeuralBandit1Fade`, plan `paper/plans/phase-6b2.md`; **chosen as the forgetting method**, user Nov 18;
  the pre-registered pairwise rule favoured the small windows and is reported in one line), 6c rule-based controller (DONE: `NeuralBandit1Ctrl`, plan `paper/plans/phase-6c.md`; slow fade + Page-Hinkley alarm
  on NB1's surprise + fixed boost 1/20k for 20k steps; A λ 219.9, B λ 90.9 set on MIND-small; γ dropped from the controller, R2), 6d LLM controller (DONE: plan `paper/plans/phase-6d.md`; Claude Haiku 5.5, effort high, one call per sensitive-alarm look, menu = no change / fade 1/10k·1/20k·1/50k for one memory length / recheck in 3k; prompt v3 frozen; answers cached in `results/llm_cache/`; $15 project-wide spend stop; new no-LLM rule + recheck `NB1-Ctrl_BR`; −detector run with 13 scheduled looks; result: the LLM ties rule + recheck, "the LLM helps" not met; the improved LLM was deferred then, approved Nov 20 as "the LLM with category check"; Jev dropped), 6e ablations (DONE: plan `paper/plans/phase-6e.md`; new `NB1-LLM_Explore` (LLM may also raise γ to 0.2) and `NB1-LLM_NoForget` (no fade, LLM may only raise γ); forgetting contributes, adaptive exploration does not; component table `scripts/llm_report.py components`). Full model on Forest Cover E1/E2 (DONE Nov 23: plan
  `paper/plans/forest-full-model.md`; base fade 1/1M, PH warm-up 23k, strict λ 37.6 / sensitive λ 30.2, prompt `controller_forest_v1`;
  beats NB1 and LinUCB, ties NB2/NB3 after drift 1; every fade costs ≈ 1.1+ points stationary vs NB1 on Forest, so "without losing
  answers" is NOT met there; boost-on-every-alarm adapts best; "the LLM helps" and "the controller helps" not met; results and the
  paper checklist in RESEARCH_LOG §8 / §5, Nov 23). **Next (user, Nov 20; professor-approved Nov 20):** the LLM with category check
  (the LLM may trigger a short exploration burst to see other categories), planned in its own session; design input from Forest:
  the LLM's first look came ≈ 40 steps after a drift and said "no change" on 17 of 40 (consider looking later / always rechecking;
  fresh seeds, disclosed). **6g MIND DONE Nov 23** (plan `paper/plans/phase-6g-category-check.md` rev. 2; `NB1-LLM_Wait` = first look 3k after the alarm,
  `NB1-LLM_Check` = + `check_other_arms_in_3k_steps` (γ 0.2 for 3k, then look 2); fresh seeds 10–19, 6 versions; results RESEARCH_LOG §8:
  looking later = trade, the check = trade, check vs rule = helps, check vs 6d LLM = hurts (real-week cost); on fresh seeds 10–19 the 6d LLM
  is clearly (slightly) better than the rule, where seeds 0–9 tied: report both side by side; Forest 6g DONE Nov 24: C1–C4 no clear effect; looking later removed the too-early "no change" (14/40 → 0/40) and the catastrophic drifts, descriptive; spend $3.46). Then 6f stats/figures.
  Decided Nov 23: fading on NB2 = future work; Forest boost-size follow-up skipped.
  API spend so far $3.46 of the $15 project stop.
- "Common toolkit" integration: deferred — do not raise it until the user does.

## How we work (MANDATORY) — the phase loop
Work in small phases. Each phase runs: **Plan → Build → Verify → Review → Report → user commits.**

### Research log — `paper/RESEARCH_LOG.md` (update continuously, every phase)
The user writes the paper and presentation from this file. The moment anything paper-worthy
turns up, add a dated, sourced entry under the matching paper section: source facts, decisions
(and why), paper ambiguities, data facts (even small ones, e.g. uneven Slope bins), results with
numbers, failures and dead ends, speed/cost. If in doubt, log it.
Where things are: Phase 1–5 results in §6; the detailed Phase 6 results are in §8 (pointer at the top of §6); the
plain-language summary of findings is the first entry of §6.

### Ground truth: every decision traces to a source (never assume)
Before planning anything, check what the sources actually say. Lesson learned: we assumed all of
the paper's classical baselines were required; the slides only say "at least one" — so we build one.
1. **Course requirements** — final-project slides in `../../Intro-Deep Learning for Data Science.pptx` (two levels up, in `Fall 2026/Deep Learning/`)
   (Baselines, Ablation studies, Final project workflow, What your final report must answer,
   Final deliverable) + instructor Slack (Nov 12: beat LinUCB on cumulative regret vs. Figure 1).
2. **The approved proposal** — `../../Final Project Abstract - Google Docs.pdf`: what we promised to
   build and why (fixed γ, no drift handling, slow re-stabilization → NeuralUCB + sliding window +
   LLM controller; main goal = faster adaptation after drift).
3. **The base paper** — `../../A Neural Networks Committee for the Contextual Bandit Problem.pdf`.
4. **Papers for methods we adopt** (NeuralUCB, LinUCB, EXP3, ...) — primary sources only.
5. **User decisions** — recorded with their date in the Scope section above.
If something is required by none of these, it is out of scope until the user says otherwise.

### 1. Plan — iterate until 95% ready (user approves)
- Draft the plan in `paper/plans/phase-N.md`. Every draft and every edit comes with clarifying
  questions; keep asking until nothing would have to be guessed. Never fill a gap with an assumption.
- Check the sources above first; bring the user only what the sources can't answer, with what was
  found and where (page/slide/section).
- A plan is ready only when it states, with nothing vague:
  1. Goal of the phase and **why**: which course requirement, which part of the proposal, and which
     research question it serves.
  2. Every file to build and what it does.
  3. Every setting/number with its source (paper page/§, slide, or "user decision, date").
  4. Done-check: the exact result or test that proves the phase worked (tied to the research,
     e.g. "LinUCB near the paper's 72%", "NB2 below LinUCB").
  5. Who builds what (Sonnet = routine; Opus = NB1/2/3, EXP3, NeuralUCB, LLM controller, debugging),
     and what runs in parallel.
  6. Open questions: **zero**. No building until this list is empty.

### 2. Build — agents
- Simplest correct version first; well-known library calls over hand-written code
  (e.g. sklearn `fetch_covtype`, not a custom downloader). Complexity only when a result demands it.
- Add a package only when the code that needs it is built; then re-freeze requirements.txt.

### 3. Verify — Claude
- Run the tests and a short real run; compare numbers with the paper / the done-check.
  Anything off is fixed before reporting.

### 4. Review
- `/simplify` (shortest, laziest-senior-engineer version; efficiency), then `/code-review`
  (correctness), then re-run tests.

### 5. Report — user reads
- Results vs. the done-check; one short paragraph per file + the 1–2 lines that matter
  (so the user can explain the code on Dec 14). Update README roadmap, this file, and
  `paper/RESEARCH_LOG.md` (check nothing from the phase is missing).
- Paper ambiguities (e.g. biases, NB2's P(k), NB3's EXP3 rewards) always go to the user as decisions.
- Never git commit, push, or init. The user commits after each phase.

## References & claims (MANDATORY — anti-hallucination)
- Source of truth for the base paper is the PDF the user was given (arXiv:1409.8191v1, 29 Sep 2014):
  authors "Elys Allesiardo, Raphaël Féraud, Djallel Bouneffouf" (current name, as on arXiv, DBLP and Springer; user decision Nov 30, replacing the v1 PDF's printed "Robin"). DOI 10.48550/arXiv.1409.8191.
- Never write a citation, author name, date, venue, or quoted number from memory into the paper,
  README, or code. Look it up in a primary source and log it in `paper/REFERENCES_VERIFICATION.md` first.
- Primary sources only: the provided PDFs, arXiv abstract pages, DOI/publisher pages, DBLP, official
  proceedings. Not blogs, not AI summaries. Bibliographic fields need ≥2 independent sources.
- Anything not yet verified is marked `[UNVERIFIED]` wherever it appears.
- If sources disagree, flag the discrepancy to the user — never silently pick one.
- Every claim about another paper (numbers, theorems, settings) records page/section/equation/table/figure.
- `paper/references.bib` (to be created when writing the paper) holds only ✅ verified entries.
- Code that implements a paper cites it in the docstring as `[citekey, §/Eq./Alg.]`; deliberate
  deviations from the paper are stated with the reason.

## Environment
- Python 3.11.4 in `.venv/` (uv). Install: `uv pip install --python .venv/bin/python -r requirements.txt`
- Tests: `.venv/bin/pytest` (pytest.ini sets pythonpath=. — no `__init__.py` files; implicit namespace packages)
- Secrets: only `ANTHROPIC_API_KEY`, in gitignored `.env`, needed only for the LLM controller.

## Layout (follows course slide 71 — do not add top-level code folders)
algorithms/ models/ exploration/ nonstationary/ llm/ evaluation/
+ configs/ scripts/ data/ (gitignored) tests/ results/ (committed) paper/ notebooks/

## Code conventions
- Every policy subclasses `algorithms/base.py::Bandit`: implement `_init_state`, `select`
  (must set `self.last_probs`), `update`. Constructor: super().__init__ → store hyperparams → self.reset().
- All randomness through `self.rng` (seeded numpy Generator) — never global np.random / random.
- `update` only ever receives the chosen action's reward (bandit feedback).
- UCB logic lives only in `exploration/`; environments and drift never leak into algorithms.
- All hyperparameters in `configs/`; document any value the paper does not specify.

## Decided reproduction details (paper is ambiguous — keep consistent)
- Features: 10 continuous cols → 5 equal-frequency bins (one-hot) + 4 wilderness + 40 soil = 94 binary; 7 actions;
  reward 1 if correct class; data shuffled once (seed 0), streamed in a loop from a random start.
- γ = 0.005, γ_model = 0.1; model grid hidden {1,5,25,50,100} × λ {0.01,0.1,1}; sigmoid + squared error.
- NB update follows **Eq. 1 as printed**: 1[k̂ = k] → update only the greedy network, only when it was
  played, × 1/P(k̂) ≈ 1.004 (user, Nov 15). The "played action × 1/P" reading of Alg. 1 collapses NB1
  to 48.5% (×1,400 steps saturate the sigmoids) — a finding, not the method.
- NB2/NB3 (Phase 4, user Nov 15): NB2 = one EXP3 over 15 models; the chosen model plays ε-greedy
  (γ = 0.005, inferred) and its k̂/P gate the Eq. 1 update of **every** model (Alg. 2, not p. 5 prose).
  NB3 = one EXP3 per action; gate = Alg. 3's k̂_t/P_t; only the played action's EXP3 gets the reward
  (causes a weak-model lock-on for common actions — a finding). Details: `paper/plans/phase-4.md` §10.
- EXP3 in log-space. Drift: label rotation 1→2→…→7→1 every 500k steps. Regret vs. 93% offline reference.
- Report last-100k-step classification rate (paper metric) + cumulative regret.
- Regret = Σ(0.93 − reward) (constant reference). LinUCB: α = 0.1 (tuned, seeds 100–102), no bias
  feature, no normalisation, random tie-break. Tuning seeds 100+ never used for reported results.
- Runs: `scripts/run_experiment.py --config configs/X.yaml` (saves each run; reuses it on rerun only if
  settings match) → `scripts/make_figures.py` (plots every *_stationary / *_drift result file).
  Each parallel job runs single-threaded (`threadpool_limits(1)` in `evaluation/runner.py`); torch is not a dependency (only the one-off `scripts/check_against_torch.py`).
- MIND (Phase 5, full decisions in `paper/plans/phase-5.md` §9): category arms (16 shown categories);
  reward = 1 if the user clicked any shown article of the chosen category; **masking** — `select(x,
  avail=mask)` picks only shown categories (avail=None = Forest Cover, unchanged); context d = 19 (18
  category shares of history + the user's earlier in-week clicks, + constant 1); chronological, one pass,
  each seed keeps a random 90% of users. Tune on `mind_small`, report on `mind_large` (= large minus
  small's users). Dynamic regret = steps − reward on MIND (every impression has a click). MIND configs
  must set `d: 19` (runner checks). LinUCB α = 0.5 on MIND (tuned Nov 16). NB1 on MIND: C = 1, λ = 1
  (tuned Nov 16, Phase 5c); NB2/NB3: paper grid, γ = 0.005, γ_model = 0.1. E3 results: phase5c_mind_e3.
- E4 (Phase 5d, `paper/plans/phase-5d.md`): shifts at 300k/1M/1.5M = cyclic arm relabelling (arm a → category
  (a+j) mod 16); every method needs a paired E3 + E4 run per seed. Deciding number = clicks lost per shift
  (500k window, vs same-seed E3) with the pre-registered `adapts_better` rule; adaptation time = R10 stopwatch
  on 10-seed mean curves. `scripts/make_recovery.py {e4|forest|trial}`. E4 results: phase5d_mind_e4.
- 6b (plan `paper/plans/phase-6b.md`): `NeuralBandit1SW(W)` logs NB1's Eq. 1 updates in `nonstationary/window.py`'s
  Notebook; every W//5 steps once t > W it rebuilds a fresh net from the last W steps (one in-order replay). W can be
  changed and `retrain()` called from outside (6c/6d). Tuned W = 50k on MIND-small → 493k on MIND-large (× 9.868 = same
  span of the week). Known risk: the "dead-arm trap" after a reset (RESEARCH_LOG §8, Phase 6b results). `run_experiment.py --jobs N` (use 6
  for big-window MIND-large batches: ≈ 1 GB per job).
- Reference repo TheAmazingElys/NeuralBandit: no license, unfinished (no NB2/NB3), never copy code,
  and **never a source for any decision** — the 2014 paper is the source of truth; where the repo
  differs (biases, no importance weighting, momentum, γ = 0.05), follow the paper (user, Nov 15).
