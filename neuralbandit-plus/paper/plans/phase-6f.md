# Phase 6f — Statistics, figures and tables for the paper

**Status: APPROVED rev. 2 (user, Nov 24: D9–D14 as recommended) and BUILT (Nov 24): `scripts/make_paper.py`; awaiting the user's review of the drafts (§6).** No new experiments: 6f only reads saved runs
and result CSVs. Deadline: paper + GitHub repo **December 1** (presentation Dec 14 reuses these figures).

## 1. Goal
Make exactly the figures and tables `paper/OUTLINE.md` (rev. 2) needs, **readable**, reproducible from one script, and
checked against the research log, so the user can review them all **before** writing starts.

## 2. Decisions already made (user, Nov 24)
- **D1 Test:** seed-paired 2 × SE everywhere; one sentence in the paper on replacing Phase 5d's unpaired rule ("each seed fixes the
  data order and initial weights"). No flip table; the flipped verdicts stay in the log.
- **D2 Budget:** body = **5 figures + 3 tables**; small appendix. Format ACM WWW (acmart `sigconf`), 6–8 pages, **references do not
  count**; appendix treated as counting until the professor says otherwise.
- **D3 Figure 1 = baselines only** (Random, LinUCB, NB1, NB2, NB3), Forest Cover, base paper Figure 1 style.
- **D4 Adaptation time = duration from the start of the dip** (`make_recovery.py` "duration"), defined once.
- **D5 Fig 3 full-width, MIND and Forest side by side** (try it; the user decides after seeing it).
- **D6 MIND is the main dataset**; Forest = replication benchmark + "does it carry over".
- **D7 Readability:** ≤ ~5 series per panel; one fixed colour per version across every figure; captions say what to look at.
- **D8** Results sorted into three bins in the analysis: clearly better (passed a paired test) / direction only or post hoc /
  not tested.

## 3. Deliverables

Common style (all figures): vector PDF + PNG preview; widths 3.33 in (one column) or 7.0 in (full width); text ≥ 8 pt; colour-blind
safe palette (Okabe–Ito), **fixed colour per version**: NB1, NB2, NB3, LinUCB, Random, slow fade, boost-every-alarm, wait-and-recheck
rule, full model (LLM), LLM looks later, LLM with category check. Mean lines; seed spread as a light band only where it reads.

| # | What | Data (seeds) | Size | Answers |
|---|---|---|---|---|
| **Fig 1** | Cumulative regret vs step, 2 panels (stationary E1, drift E2), Random / LinUCB / NB1 / NB2 / NB3, mean ± SD band; drift lines marked | `results/phase{2,3,4}_{stationary,drift}_regret.csv` (0–9) | one column, panels stacked (**D9**) | reproduce; the gap (NB1 worse at each drift) |
| **Fig 2** | Architecture: context → NB1 (one net per arm) → arm; surprise → Page-Hinkley alarm → controller (rule or LLM; menu) → fade rate (slow ↔ boost) → NB1 weights | — (drawn in code) | one column | the extension |
| **Fig 3** | Performance after a change, ratio shifted / no-shift twin (10k trailing, mean over seeds; 1.0 = no damage), versions NB1, NB2, slow fade, wait-and-recheck rule, full model; left MIND E4 (shifts 300k / 1M / 1.5M), right Forest E2 (drifts every 500k) | MIND: `phase5d_mind_e4`/`phase5c_mind_e3` (NB1, NB2), `phase6b2` (slow fade 1/987k), `phase6d` (rule, full); Forest: `phase{3,4}`, `forest_full` (0–9) | full width | evaluation vs strong baselines |
| **Fig 4** | Ablations (MIND, 0–9): one row per component — forgetting, controller, alarm, the LLM's judgement, adaptive exploration — left panel extra clicks lost per shift (A − B, per shift 1/2/3 as 3 dots ± 2 SE), right panel normal-week cost (E3 points ± 2 SE); "clear" filled, not clear hollow | `results/phase6e_components.csv` | one column (or full width if crowded) | ablation studies |
| **Fig 5** | Per-drift losses, one dot per seed × drift, mean bar: rule, full model, LLM looks later, LLM with category check; left MIND E4 (6g, seeds 10–19, clicks lost per shift), right Forest E2 (6g, seeds 10–19, answers lost per drift 1–3; drift 4 hollow) | `phase6g_mind_*`, `phase6g_forest_*` via the `components`/`per_seed` code | full width (or one column, stacked) | the 6g LLM work; the catastrophes |
| **Table 1** | Replication: last-100k accuracy (stationary, drift) and final cumulative regret, ours vs the paper (LinUCB 72, NB2 76, NB3 73; NB1 none) | `phase{2,3,4}_*_summary.csv` | one column | reproduce |
| **Table 2** | Main results, two blocks (MIND E3/E4, Forest E1/E2; seeds 0–9). Rows: NB1, NB2, NB3, LinUCB, slow fade, boost on every (sensitive) alarm, wait-and-recheck rule, full model. Columns: lost per shift 1 / 2 / 3, normal-time reward (E3 click rate / E1 whole-run accuracy), gain, cost, break-even vs NB1; † = clearly different from NB1 (paired) | `phase6d_mind_e4_recovery.csv`, E3 summaries, `forest_full_e2_{recovery,paired}.csv` + new gain/cost script | full width | evaluation; primary question |
| **Table 3** | The improved LLM (6g, seeds 10–19): claims C1–C4 + replication row × MIND / Forest, each as helps / hurts / trade / no clear effect; plus check use (% of first looks; at shifts vs calm) and "no change at first look after a real change" | `phase6g_{mind,forest}_components.csv`, labels / drift-window CSVs | one column | the LLM improvement |
| **Appendix A** | Window vs fade trade-off (restyled `mind_6b2_tradeoff`); prompt synopsis (full prompts in `llm/prompts/`). NeuralUCB = one sentence in §4; LLM action counts merged into Table 3 (R14) | existing CSVs | — | reproducibility |

**New statistics** (descriptive unless noted):
- **S1** Gain / cost / break-even vs NB1 for every Table 2 row, both datasets, seeds 0–9, seed-paired from raw runs. Gain = mean
  over shifts/drifts 1–3 of (lost by NB1 − lost by X); **cost = (NB1 − X) total no-shift-run reward over the whole run** (no
  "steps per week" constant; R3); **break-even in one unit for both datasets:** k = (cost / gain) × 1M / run length = "worth it if there
  are ≥ k changes per 1M steps" (MIND's "per week" in the text; R4). Rules: gain ≤ 0 → "never"; cost ≤ 0 →
  "better on both". Reproduces the log's 0.78 shifts/week (MIND) and 5.3M (Forest) within rounding (checked in V1).
- **S2** Multiple-comparisons line per claim family (count of tests, expected chance "clears").
- No other new tests; every claim verdict comes from its pre-registered CSV unchanged.

## 4. Build
- Small refactor first (R1): put `llm_report.py`'s argparse block under `if __name__ == "__main__":` so `per_seed`, `VERSIONS*`,
  `COMPONENTS` can be imported; `make_recovery.py` is not imported (its helpers already live in `evaluation/metrics.py`).
- One script **`scripts/make_paper.py`** (reuses `evaluation.metrics` and `llm_report.per_seed`; per-seed numbers from
  `results/raw/`, never from mean-only CSVs (R2); **never** the `*_regret.csv` glob of `make_figures.py`, which mixes seeds (R11)): writes `paper/figures/fig{1..5}.{pdf,png}`, `paper/tables/table{1..3}.{tex,csv}` (booktabs LaTeX generated from the
  CSVs, so numbers are never typed by hand) and `paper/figures/appendix_*`. One subcommand per item, plus `all`.
- `tests/test_make_paper.py`: S1 on a toy case (incl. the "never" / "better on both" cases); table numbers equal the source CSVs.
- Phase loop: build (subagent, checked) → `/simplify` → fresh-context code review → fixes → tests.

## 5. Verify
- **V1** Every number in Tables 1–3 matches the research log entry it came from (scripted diff where a CSV exists; listed where the
  log is the only source). Mismatches go to the user, never silently "fixed".
- **V2** Figures: ≤ 5 series per panel; legend/axis labels say "correct answers" on Forest and "clicks" on MIND (fixes the Nov 23
  Forest y-axis wording); same colour = same version everywhere; readable printed at size.
- **V3** Fig 1 against the base paper's Figure 1 by eye (Random ≈ 1.8M at 2.25M; NB2 lowest under drift).
  ↪ *Corrected Nov 25 (user supplied the paper's Figure 1): in the paper, NB3 ends lowest under drift (≈ 0.67M) and NB2 second
  (≈ 0.76M); ours reverse that order (NB2 0.50M, NB3 0.70M), both far below LinUCB as in the paper. Paper's Random ends ≈ 2.0M
  (ours 1.77M) and its LinUCB under drift ≈ 1.5M (ours 1.16M); shapes and the beat-LinUCB criterion match. Without drift the paper
  shows NB3 ≈ LinUCB (≈ 0.53M); ours NB3 slightly above LinUCB (0.52M vs 0.47M). §3.2 states the NB2/NB3 swap in one clause.*

## 6. User review gate
All 5 figures + 3 tables + appendix shown to the user (PNG previews) **before writing**; changes made; then the outline's
figure/table rows are marked done and writing starts.

## 7. Open questions for the user (recommendation first)
- **D9** Fig 1: one column, two panels stacked (saves width) — vs full width side by side like the base paper.
- **D10** Table 2's alarm row = "boost on every sensitive alarm" (`NB1-Ctrl_B`, same alarm as the full model) on both datasets; a
  footnote that MIND's less-sensitive version lost slightly fewer clicks at shifts (2,123 vs 2,337 per shift).
- **D11** Fig 5 without NB1 and slow fade (they squash the scale; Table 2 has them); keep the MIND panel even though it shows no
  catastrophes — it is the contrast.
- **D12** Fig 2 drawn in code (matplotlib, reproducible) — vs by hand.
- **D13** Fig 3 as 2 rows × 3 zoomed panels (R7) — vs one long axis per dataset.
- **D14** Break-even unit "changes per 1M steps" in Table 2, MIND "per week" in the text (R4).

## 8. Out of scope
New runs; the GitHub README/reproducibility pass (separate, before Dec 1); writing the paper text; the presentation.

## 9. Review rev. 2 (fresh-context review, Nov 24; findings checked)
- **R1 blocker** `make_recovery.py:131` and `llm_report.py:191-203` run at import → `__main__` guard on `llm_report`; metrics helpers
  only (§4). **R2** per-seed data from raw runs (daggers, 2 × SE). **R3/R4** cost from whole-run totals; one break-even unit; "never" /
  "better on both" rules (S1).
- **R5 Fig 4 rows** (`phase6e_components.csv` pairs): forgetting = `forgetting_headline` (no-forget − explore) + `base_fade`
  (NB1 − slow fade); controller = `controller`; alarm = `alarm`; the LLM's judgement = `llm_judgement`; adaptive exploration =
  `exploration` (6 rows). Signs normalised so **positive = the piece helps** (clicks saved per shift; normal-week cost as clicks
  per week, E3 sign flipped).
- **R6** adaptation time (D4) added to Table 2: one column, mean over shifts 1–3 in k steps, "> X" where not recovered.
- **R7 Fig 3** layout: per-change zoomed panels, 2 rows × 3 (MIND shifts 1–3 on top, Forest drifts 1–3 below), 0.95 dotted line,
  caption "ratio of seed means". Still full width (D5); a continuous 2M-step axis would turn 10–40k dips into spikes.
- **R8 colours:** Okabe–Ito for our versions + NB1/NB2/NB3; Random and LinUCB grey/black; 6g LLM variants share the full model's
  hue with line styles (they never share a panel with NB3).
- **R9** Table 1 = last-100k (paper's metric), Table 2 = whole-run; both labelled, footnote on the two NB1 numbers.
- **R10** all data present: slow fade `NB1-Fade_987k` (MIND) / `NB1-Fade_1M` (Forest); boost on every sensitive alarm = `NB1-Ctrl_B`
  (`phase6c_mind_*`, `forest_full_*`); rule `NB1-Ctrl_BR`; full model `NB1-LLM_C`; 6g `NB1-LLM_Wait` / `NB1-LLM_Check`.
- **R11** `figure1.png` currently mixes seeds 0–9 and 10–19 (glob) → retired; Fig 1 reads `phase{2,3,4}` only. Captions say the
  full model's Table 2 row (seeds 0–9) and Table 3 (seeds 10–19) are different runs.
- **R12** Table 3 check use computed from raw `alarm_action` / `alarm_look`; Forest drifts 1–3 only. **R13** Fig 5 drops drift 4.
- **R14** cut the "file written" test and the NeuralUCB appendix item; budget ≈ 2.3 pages of floats, fits 8 pages; outline gaps
  (MIND Popularity/Random ranking; "no-forget worse than plain NB1") → one Table 2 footnote / Fig 4 caption, no new item.
