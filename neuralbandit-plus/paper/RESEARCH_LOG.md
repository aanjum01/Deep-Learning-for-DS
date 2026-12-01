# Research Log — NeuralBandit++

Everything worth knowing when writing the paper or presenting: findings, decisions, deviations,
results, failures and surprises. Each entry is dated and says where it comes from.
Sections follow the paper's structure. Newest entries go at the bottom of each section.

Legend: 📄 paper/source fact · ⚖️ decision · 🔍 finding · 📊 result · ❌ failure/surprise

Names used in older entries (Phases 6c–6e): **A** = boost on every alarm, strict alarm (`NB1-Ctrl_A`); **B** = boost on every
alarm, sensitive alarm (`NB1-Ctrl_B`); **BR** = sensitive alarm, wait and recheck (`NB1-Ctrl_BR`); **C** = the LLM controller
(`NB1-LLM_C`, the full model). The paper uses the plain names.

---

## 1. Problem & motivation (paper §1, presentation "Problem & motivation")

- 📄 *(Nov 13; corrected Nov 23 audit)* The base paper's gap: the model-selection variants "need between 75.000 and 350.000 in
  the worst case to stabilize at each drift" (p. 7, its own words). The "fixed exploration rate" limitation is **our abstract's**
  wording, not the paper's: the paper presents a constant γ as a deliberate choice, "allowing continuing the update of the
  model in the case of non-stationary data" (p. 3). The paper must attribute it that way.
- 📄 *(Nov 13)* Our proposal (abstract, Oct 5): NeuralUCB + sliding window + LLM workflow; main goal =
  faster adaptation after drift; evaluated on MIND; compare cumulative reward, dynamic regret,
  adaptation time; ablations of each component.
  ↪ *Superseded as the method (Nov 18–19): the final model is NB1 + gradual forgetting + a Page-Hinkley alarm + an LLM
  controller that boosts the fade rate; γ stays fixed; run on MIND (E3/E4) and Forest Cover (E1/E2). Outcome against the goal:
  met on MIND; on Forest faster adaptation than NB1 but a clear normal-time cost (§6 summary). Current deviation list: §5,
  Nov 23.*

## 2. The original method (paper §2–3, presentation "Original paper")

- 📄 *(Nov 13)* NB1: one 1-hidden-layer network per action, sigmoid + squared error, weights init in
  (−0.5, 0.5), exploration P(k) = (1−γ)·1[k = best] + γ/K; update gated by 1[k̂ = k] and divided by P(k) (Eq. 1, p. 4;
  Alg. 1 writes the gate on the played action; our reading: the greedy network learns only when it was played, §3/§7).
- 📄 *(Nov 13)* NB2: 15 NB1 models (hidden {1,5,25,50,100} × λ {0.01,0.1,1}), one EXP3 picks the
  model each step; all models update the played action's network (Alg. 2, p. 6; the p. 5 prose conflicts, see §3).
- 📄 *(Nov 13)* NB3: same 15 models, one EXP3 per action (p. 6, Alg. 3). The paper argues NB3 is more
  robust to drift because one bad network doesn't penalise the whole model (p. 7).
- 📄 *(Nov 13)* Paper settings: γ = 0.005, γ_model = 0.1; 10 runs averaged; each run starts at a random
  position; data "played in loop" (p. 5).
- 📄 *(Nov 13)* Paper results, stationary, last-100k classification rate: NB2 76%, CTS 73%, NB3 73%,
  LinUCB 72%, Banditron 57% (p. 6). Drift results are qualitative only (pp. 6–7), except the 75k–350k stabilisation range
  (p. 7). NB1 is not plotted in Figure 1. Figure 1's x-axis runs to ~2.25M steps in both panels.

- 📄 *(Nov 15, audit Nov 16)* **The paper hedges NB3's robustness:** NB3 "seem[s] to be more robust to
  nonstationarity" (p. 7). Our results don't show an NB3 advantage: on Forest Cover drift NB3 beats
  LinUCB but trails NB2 (0.696M vs 0.497M regret), and on MIND E3 it is the weakest learner — cite the
  hedge, not a firm claim (plans/phase-4.md §1).
- 📄 *(audit Nov 16)* **The paper states NeuralBandit has no regret bound** (non-convex cost, §6, p. 7; C13)
  — the contrast with NeuralUCB's guarantee that motivated the original proposal (↪ *NeuralUCB was replaced by NB1; no
  regret-guarantee claim is made, CLAUDE.md (3)*).
- 📄 *(Nov 15)* **EXP3 as used** (Eq. 2–3, p. 5): weights start at 1; P(m) = (1−γ_model)·w_m/Σw + γ_model/M;
  only the drawn model's weight changes, w_m ← w_m·exp(γ_model·y/(P(m)·M)), reward y ∈ {0,1}. NB2/NB3 need
  no tuning phase: the paper gives every setting (plans/phase-4.md §2–3).
- 📄 *(Nov 12, REFERENCES_VERIFICATION R2, C14–C16)* **NeuralUCB facts for the method section:** regret
  Õ(d̃√T) (Thm 4.5; headline Remark 4.8, Eq. 4.5; the abstract writes Õ(√T) with d̃ suppressed — our README
  had that wrong); effective dimension d̃ = log det(I + H/λ) / log(1 + TK/λ) (Def. 4.3, Eq. 4.1); on
  **real** data Zhou et al. approximate Z_t by its diagonal for cost, not on synthetic data (§7.2 vs §7.1)
  — relevant to our NeuralUCB build. (↪ *Background for "the method tried and replaced" only: 6a closed Nov 18, no full
  runs.*)

## 3. Reproduction: ambiguities in the paper and our choices (paper "Reproduction setup")

- 🔍 *(Nov 13; superseded Nov 15 — see §7)* **Eq. 1 vs. Algorithm 1 disagree:** Eq. 1 updates the *greedy* action; Alg. 1 updates
  the *played* action. Only the played action makes the paper's own Theorem 1 (unbiased update) hold for every network.
  ⚖️ We use the played action. (↪ *Superseded by "Eq. 1 as printed" (§7, Nov 15; this was the "Nov 12/13 reading" there).
  Under Eq. 1 as printed the update is unbiased only for the greedy network (a non-greedy network's expected update is 0), so
  the paper must say Theorem 1 holds for the greedy network only.*)
- 🔍 *(Nov 13)* **Importance weight can reach ~1,400×:** 1/P(k) for a non-greedy action = K/γ =
  7/0.005 = 1,400. ⚖️ Run weighted, capped and unweighted variants and report all. (↪ *Superseded Nov 15: under Eq. 1 as
  printed the weight is always 1/P(k̂) ≈ 1.0043; capped/unweighted only as diagnostics, see below and §7.*)
- 🔍 *(Nov 13)* **No bias terms implied:** the paper counts connections as N = dim(X)·C + C (p. 3),
  which leaves no room for biases. ❓ Undecided: copy exactly or add biases and say so. (↪ *Decided Nov 15: no biases,
  below.*)
- 🔍 *(Nov 13)* **NB2's update probability is unspecified:** all 15 models update with "÷ P(k)", but
  each model has its own P(k), and the action was really chosen via EXP3. ❓ Undecided. (↪ *Decided Nov 15: the chosen
  model's k̂ and P gate every model's update, below.*)
- 🔍 *(Nov 13)* **NB3's EXP3 rewards are unspecified** for the 6 actions that weren't played.
  ❓ Undecided. (↪ *Decided Nov 15: only the played action's EXP3 gets the reward, below.*)
- 🔍 *(Nov 15, Phase 4 plan; rev. after a paper re-read + fresh-context review)* Committee ambiguities.
  - Under Eq. 1 as printed (D10), a committee has several k̂ and P. Alg. 2 (p. 6) defines **no** k̂_t
    or P_t line at all. It only says "The model m_t choose action k̃_t" and "update ... for each model
    with (1)". Alg. 3 (p. 6) defines exactly one k̂_t and one P_t.
  - **Prose vs. Alg. 2 conflict:** p. 5 says "each neural network corresponding to the played arm is
    updated", where arm = model, so only m_t would learn. Alg. 2 says "for each model". §4 ("train the
    models in parallel") and the conclusion ("trivially parallelizable") side with Alg. 2.
  - **γ in NB2:** Alg. 2's Data line lists only γ_model; Alg. 3 lists γ and γ_model. §5 says runs use
    γ = 0.005.
  - **Minor:** γ_model ∈ [0, 1] in the text (p. 5) vs. [0, 0.5] in Alg. 2–3. The p. 5 prose says NB3's
    EXP3s have "less possibility to update", which fits only the played action's EXP3 learning.
  - **Limitations of our reading:**
    - NB2's weight 1/P_{m_t}(k̂) ignores the true mixture probability, so Theorem 1 holds only
      approximately.
    - NB3's EXP3_k doesn't correct for how often action k is played, so it may favour models that
      over-score k.
  - **Process note:** the first draft called "each model gates on its own k̂_m" the literal reading of
    Alg. 2. The fresh-context reviewer showed Alg. 2 defines no k̂, so the user switched to the chosen
    model's k̂.
  - ⚖️ User decisions (Nov 15):
    - NB2 updates every model (Alg. 2).
    - Gate: the chosen model's k̂_{m_t}, weight 1/P_{m_t}(k̂) ≈ 1.004 (an interpretation).
    - The chosen model explores with γ = 0.005 (an inference).
    - NB3 gate: Alg. 3's k̂_t and P_t.
    - NB3: only the played action's EXP3 receives y.
    - Done-check: NB2 below LinUCB in both panels. Required toy tests: EXP3 and the committee find the
      clearly best model. Logged: NB2/NB3 vs. NB1 and EXP3's final weights.
- 🔍 *(Nov 15, Phase 4 build)* **A toy case of the D3 limitation (NB3).**
  - Setup: toy problem, K = 3, one-hot context, two models: λ = 1, and λ ≈ 0 (frozen).
  - NB3's EXP3 for one action locked onto the **frozen** model (P = 0.95) in 2 of 6 seeds. NB2 found
    the learning model (P ≈ 0.95) in all 6.
  - Likely reason (not verified): EXP3_k only sees a reward when action k is played. A frozen model
    that always ranks k on top gets k played often, and on those plays it earns about the same reward
    rate as the learning model, so EXP3_k can't tell them apart.
  - This fits the paper's own remark that NB3's EXP3s have "less possibility to update" (p. 5). Check
    for it in the real runs via the saved EXP3 model probabilities.
- ⚖️ *(Nov 12)* EXP3 weights kept in log-space (they overflow over millions of steps).
- ⚖️ *(Nov 15, Phase 3 plan)* NB1 follows the paper's text throughout: **no biases** (N = dim(X)·C + C,
  p. 3); sigmoid hidden **and** output (the paper says only "a sigmoid activation function", p. 3; the output sigmoid is our
  reading); plain gradient step Δ = λ·x̂·δ (no momentum); **weighted**
  ×1/P update as in Eq. 1 / Alg. 1 (capped/unweighted only as diagnostics if weighted fails); loss
  ½(o − r)² (paper says only "quadratic error"; the ½ is the usual backprop convention — our choice);
  C and λ tuned on the paper's own 15-setting grid with tuning seeds 100–102 (paper gives NB1 no
  setting). NB1 counts as working if weights stay finite, it is clearly above the 48.8% majority line,
  and its regret is below Random's.
- ⚖️ *(Nov 15)* Implementation: numpy with hand-written backprop (maps line-for-line onto the paper's
  Δ = λ·x̂·δ), not torch — same maths, ~10× faster at this size. Verified by finite differences, a
  sparse-vs-dense equality test, and a one-time cross-check against torch autograd. The paper does
  not state its software (it predates TensorFlow/PyTorch); it describes backprop by hand, citing
  Rumelhart et al. [25].
- 🔍 *(Nov 15)* **First author's reference repo** (github.com/TheAmazingElys/NeuralBandit; unlicensed,
  self-described WIP, NB2/NB3 not implemented; read only). Confirms: regret = T·0.93 − total reward
  (our constant reference) and the same qcut-5 + one-hot binning. Differs from the paper's text: its
  NB networks have **biases**, sigmoid on hidden **and output**, MSE loss, **no importance weighting**,
  **SGD momentum 0.9**, example γ = 0.05 and 64 hidden units; it reshuffles the data every pass. The
  repo lists the author as "Elys Allesiardo" (README citation); we keep the PDF's "Robin Allesiardo".
  It also cites a follow-up, Allesiardo & Féraud, "Selection of Learning Experts", IJCNN 2017
  (DOI 10.1109/IJCNN.2017.7965962) `[UNVERIFIED]`, described as theory for the committee — possibly
  useful for NB2/NB3's open questions.
- 📄 *(Nov 13)* Baseline hyperparameters (LinUCB α etc.) are not given in the paper → our choice,
  must be reported.

- 📄 *(Nov 15)* LinUCB = Li, Chu, Langford, Schapire, "A Contextual-Bandit Approach to Personalized
  News Article Recommendation", WWW 2010 (arXiv:1003.0146; cited as ref. [17] in the base paper).
  Checked against the arXiv v2 PDF (user copy, 10 pp.; Nov 15; REFERENCES_VERIFICATION C23–C24 record v1, read Nov 16;
  the quotes used match both). Alg. 1 (§3.1, p. 4): A_a = I,
  b_a = 0; θ_a = A_a⁻¹b_a; score θ_aᵀx + α√(xᵀA_a⁻¹x); ties "broken arbitrarily"; only the chosen
  arm updates (A += xxᵀ, b += r·x). Eq. 4 (p. 3): α = 1 + √(ln(2/δ)/2), which "may be conservatively
  large". α tuned on a separate day of "tuning data" (§5.2.1, p. 6; §5.5.1, p. 8); Fig. 2 (p. 7) shows
  an inverted-U of reward vs. α over roughly 0–1.4; chosen value not reported. They append a constant
  feature 1 and normalise feature vectors to unit length (§5.2.2, p. 6) — ⚖️ we do neither: every
  algorithm gets the base paper's same 94 binary features (decision D3, Nov 15).
- 🔍 *(Nov 15)* The base paper states the 94 binary features once for the whole experiment (§5,
  p. 5) and is silent on LinUCB's bias feature, normalisation and α — our choices don't contradict
  it but can't claim to match it. Note: every row has exactly 12 ones, so every context has the same
  length √12; unit-normalising would divide all contexts by one constant, which for LinUCB only
  amounts to a different ridge strength and a rescaled α (absorbed by α tuning).
- ⚖️ *(Nov 15, Phase 2 plan)* Regret = Σ(0.93 − reward) (constant reference). LinUCB α tuned on a grid
  {0.01…2} with separate tuning seeds 100–102, 500k steps. No constant feature (94 one-hot features
  already imply one: feature rank is 83 on all 581,012 rows; 94 − 11 dependencies from the 12 one-hot groups; corrected Nov 23
  audit, earlier written as 82). Random tie-breaking. LinUCB counts as reproduced if its
  stationary last-100k accuracy is within 72% ± 3 points.
- 🔍 *(Nov 15)* Under the 0.93 reference, Random's expected regret slope is 0.93 − 1/7 ≈ 0.79/step
  (≈1.8M at 2.25M steps), consistent with Figure 1's Random line ending near 2M.

- ⚖️ *(Nov 15, Phase 2 Q1 → D1)* **The regret reference is our reading:** the paper says regret is
  "computed from the rewards of an offline algorithm fitting the data with 93% of classification" (§5,
  p. 5) and never names that algorithm or says the reference is constant per step; we use a constant
  0.93 per step (user decision) — state it as an interpretation (plans/phase-2.md §3/§6; C2).
- ⚖️ *(Nov 15, Phase 4)* **NB2/NB3 implementation defaults not in the paper:** one seeded rng feeds the 15
  models' initial weights, EXP3 draws and ε-greedy draws; committee start weights are not matched to the
  standalone NB1 runs; ties (incl. across models in NB3's argmax) broken uniformly at random; NB2's
  logged action probability is the true mixture Σ_m P_model(m)·P_m(k), while its update weight uses
  1/P_{m_t}(k̂) (plans/phase-4.md §3–4).
- ⚖️ *(Nov 15, user)* **Faithfulness rule:** the 2014 paper is the source of truth; the author's repo is
  never a source for any decision — where it differs (biases, no importance weighting, momentum,
  γ = 0.05) we follow the paper. **Process rule:** every paper ambiguity goes to the user as a decision,
  never assumed (CLAUDE.md).
- ⚖️ *(Nov 15, Phase 5 Q16)* On MIND the constant-1 input is the only bias-like input of NB1/2/3, so it
  acts like a first-layer bias the 2014 networks don't have — a deliberate, documented MIND input choice
  (follows LinUCB's news experiment, C24), not a change to the networks.

## 4. Data & environment (paper "Experimental setup")

- 📄 *(Nov 13)* Forest Cover Type, UCI (Blackard, 1998; DOI 10.24432/C50K5N; CC BY 4.0) [UNVERIFIED: not yet logged in
  REFERENCES_VERIFICATION]:
  **581,012 rows**, 54 features, 7 classes. The paper rounds this to "581.000".
- ⚖️ *(Nov 13)* Downloaded with scikit-learn 1.9.1 `fetch_covtype` (simplest; same data).
- 🔍 *(Nov 13)* Paper's encoding gives exactly 94 features: 10 numeric × 5 equal-frequency bins = 50,
  + 4 wilderness + 40 soil. Every row has exactly one wilderness and one soil column set →
  **exactly 12 ones per row**.
- 🔍 *(Nov 13)* **Slope's bins are uneven** (99,685–141,865 rows vs 113,197–121,542 for the others) because many
  rows share the same slope value; exact equal frequency is impossible with ties. ⚖️ Accepted.
- 🔍 *(Nov 13)* **Class imbalance:** shares 36.5%, 48.8%, 6.2%, 0.5%, 1.6%, 3.0%, 3.5%. Always guessing
  class 2 scores 48.8% — a useful floor when reading results (and context for Banditron's 57%).
- ⚖️ *(Nov 13, Phase 1 plan)* Drift = cumulative class rotation (+1 at 500k, +2 at 1M, …) counted
  from each run's start; bin edges computed once on all rows (feature values only); data shuffled
  once (seed 0); for each seed every algorithm starts at the same row ("identical environments").
- ⚖️ *(Nov 15, Phase 1 code review)* The environment's start row uses its own random stream
  (`default_rng((seed, 1))`), separate from the algorithm's `default_rng(seed)`, so a run's start row
  and the algorithm's exploration draws are independent. Contexts are handed to algorithms as float32
  copies (prevents integer wrap-around and protects the shared dataset from in-place edits).
- 📊 *(Nov 15)* Phase 1 done: processed data 581,012 × 94, all 0/1, exactly 12 ones per row; class
  shares match; seeded, looping, drifting stream verified (+1 at 500k, +2 at 1M, 7 shifts wrap to 0).

### MIND (Phase 5 plan, decided with the user Nov 15–16; full reasoning in `paper/plans/phase-5.md` §9)
- 📄 *(Nov 15)* **Access:** the official page links to a gated HF copy (`yjw1029/MIND`, login needed);
  `Recommenders/MIND` (used by Microsoft's `recommenders` library) is open; the old Azure blob is dead
  (HTTP 409). Zip sizes differ by ~0.08% between the two HF copies (re-zipped) → we use the open copy,
  record SHA-256 + row counts, and compare unzipped files once against the official copy.
- 📄 *(Nov 15)* **License** (MSR License Terms, read in full): research use and publishing results allowed
  if "no material portion of the Dataset" is included; **distribution forbidden**; accepted by use.
  User agreed. → no MIND data (raw or processed) in git; no real rows in the paper/demo.
- 📄 *(Nov 15)* **Time span:** small and large both have usable impressions only for **week 5** (≈ 1 week,
  Nov 2019); large's test week has no public labels. → natural drift may be small (side-agent note). (↪ *Not so: strong
  day-to-day spikes, "the drift is real" — Nov 16 facts below.*)
- ⚖️ *(Nov 16)* **Small vs large:** build and tune on MIND-small; final MIND results on MIND-large
  **minus small's 50k users** (small ⊂ MIND, C20) → tuning and evaluation never share a person. One large
  pass ≈ 2.3M steps [UNVERIFIED] ≈ Forest Cover's 2.25M-step runs. *(Nov 20 audit: verified — the 90% cut of full large ≈ 2,348,297 steps (0.9 × 2,609,219); the runs use large minus small's users ≈ 2.04M steps, see below.)*
- ⚖️ *(Nov 16)* **Stream:** train + dev glued, chronological, one pass (looping would fake an end→start
  drift), each seed keeps a random 90% of users (same subset for every algorithm).
- ⚖️ *(Nov 16)* **Category-arm bandit:** arms = shown categories; reward = 1 if the user clicked any
  shown article of the chosen category; **masking** — only categories shown in the impression can be
  chosen. Source: LinUCB is defined for a per-trial arm set A_t and "works well for a dynamic arm set"
  (Li et al. 2010 §2.1 p. 2, §3.1 p. 3; C23). Why it matters: a 0 then means "seen, not clicked", so
  measured drift is mostly **user-interest and news-event drift**: masking keeps changes in what MSN shows from appearing as
  false zeros, but which articles are shown inside a category still moves its click rate (see the limitation below) —
  matches the abstract.
  Adaptation for NB1/2/3: Eq. 1's P(k) is over available arms (not in the 2014 paper). Limitation: MSN
  decided what was available.
- ⚖️ *(Nov 16)* **Context:** category shares of the user's click history + **constant 1**, as in LinUCB's
  own news experiment (shares "normalized so that they sum up to unity" + "a constant feature 1",
  Li et al. 2010 p. 6; C24). History grows during the week with the user's own logged clicks (plain
  counts; recency weighting would hand baselines part of our forgetting mechanism). MiniLM and subcategories
  not used: arms are categories, so within-category detail barely changes the decision.
- ⚖️ *(Nov 16)* **Metric:** dynamic regret vs. the best available arm (= 1 if the impression has any click)
  + cumulative reward — both named in the abstract. Zero-click impressions kept.
- ⚖️ *(Nov 16)* **Protocol:** one runner for both datasets (Forest Cover must reproduce exactly);
  α tuned on small (seeds 100–102, Forest Cover's grid) by total reward over the pass; sanity check
  includes a hindsight "most popular available category" reference line (not a baseline).
- ⚖️ *(Nov 16)* **Data review gate:** after download/counting, stop and re-check every MIND decision
  against the real data before building the environment (user).
- 📊 *(Nov 16, Phase 5a)* **MIND-small facts** (`results/mind_small_facts.txt`, aggregates only). Download
  9 s; zip sizes match the HF listing; SHA-256 recorded in the script output.
  - 230,117 impressions: train 156,965 (Nov 9–14, 2019), dev 73,152 (Nov 15); dev follows train; no
    duplicates. ≈ 207k steps per run after the 90% user cut.
  - 🔍 **The last day is 32% of the stream:** ~14k impressions/day on the weekend, ~32k on weekdays,
    73k on Nov 15 (dev). Dev samples its own 50,000 users for one day.
  - 🔍 Users: 50,000 per file but 94,057 overall (only 5,943 in both) — the site's "50,000 users" is per file.
    Impressions per user: median 2, mean 2.45, p99 13.
  - Every impression has ≥ 1 click (min 1, median 1, max 35) → **no zero-click impressions** (Q12 moot);
    the best-available-arm reward is always 1, so dynamic regret = steps − reward. CTR 4.05%.
    Articles shown per impression: median 24 (2–299).
  - **Arms:** 18 categories in news.tsv, **16 shown**. Two are almost never shown: kids (0.07% of
    impressions), northamerica (0.01%) — clicked in 1.9% / 3.4% of the few impressions that show them. The rest are
    shown in 35–96% of impressions.
  - **Categories shown per impression:** mean 8.8 of 16 (55%), median 10 → masking (Q11) matters.
  - Random's expected reward with masking: 0.1995. Always-best-available = 1.0.
  - History: median 19 clicks; **5,452 impressions have an empty history** (contradicts the MIND paper's
    "non-empty history" rule for full MIND); all history IDs are in news.tsv.
  - **History never changes within the week:** 0 of 47,827 multi-impression users have >1 distinct
    History → the Q14 online update is the only way context follows the week.
  - 🔍 **Natural drift is visible day to day** (share of impressions with a click in the category):
    tv 18.8% (Nov 9) → 5.0% (Nov 10); music 4.7% → 25.0% (Nov 10) → 7.5%; finance 21.9% on Nov 12 vs
    5–11% otherwise; sports 10.8% → 25.2% (Nov 11) … 30.9% (Nov 15). Likely news events — strong, short spikes.
- 📊 *(Nov 16, Phase 5a)* **MIND-large facts** (`results/mind_large_facts.txt`; download 84 s, 1.7 GB
  unzipped; counting 90 s, 2.3 GB RAM after a line-by-line rewrite of the facts script — the first
  version kept every article list in memory, grew to 22 GB on a 16 GB Mac and stalled in swap).
  - 2,609,219 impressions: train 2,232,748 (Nov 9–14), dev 376,471 (Nov 15); 750,434 users (the 1M in
    the MIND paper includes test-week users); **6 impressions appear in both files** (drop duplicates).
  - 🔍 **Last day = 14% of the stream on large** (32% on small): small's dev over-weight is a small-only
    artifact of sampling 50k users per file.
  - Same 16 shown categories; kids and northamerica again almost never shown (0.09%, 0.02%).
    Categories shown per impression: mean 8.7 of 16 (54%). CTR 4.06%. No zero-click impressions.
    Random's expected reward 0.204 (small 0.200).
  - Impressions per user: median 2, mean 3.48, p90 7, p99 17 (small: mean 2.45, p90 5) — slightly more
    per user on large, not fewer as estimated. Empty histories: 57,335 (2.2%). History never changes
    within the week (0 of 533,415 multi-impression users).
  - 🔍 **Daily category shares on large match small almost exactly** (e.g. music 24.8% vs 25.0% on Nov 10,
    finance 21.9% on Nov 12 in both) → small is representative for tuning, and the drift is real.
  - ✅ **Q4 official-copy check passed:** every file inside all four official zips (small/large ×
    train/dev, downloaded by the user from msnews.github.io → gated HF) is SHA-256-identical to our open
    `Recommenders/MIND` copy. Official large zips add an empty `__placeholder__`; the zip-size
    difference is re-compression only. Paper wording: "obtained from the Microsoft Recommenders copy,
    verified byte-identical to the official release" (C28).
  - **Q22 split works:** all 94,057 small users are in large; large minus them = 2,270,818 impressions (2,270,815 rows after
    dropping 3 duplicates, `mind_large.npz`),
    656,377 users → ≈ 2.04M steps per run after the 90% cut (Forest Cover runs: 2.25M).

- 📄 *(audit Nov 16; REFERENCES_VERIFICATION C17–C20)* **MIND paper facts for context:** full MIND =
  1,000,000 users, 161,013 news, **20 categories**, 15,777,377 impressions, 24,155,470 clicks (R7 Table 2,
  p. 3600); 6 weeks Oct 12 – Nov 22 2019, users with ≥ 5 clicks; training = week 5, validation = its last
  day, test = week 6 (labels hidden), history from weeks 1–4, only non-empty histories kept (§3.1).
  Categories: **20 in the MIND paper (full MIND) vs 18 in our news.tsv vs 16 ever shown** (= our arms).
  The site's "50,000 users" for MIND-small (C20, one source) is per file — 94,057 distinct (C25); cite carefully.
- ⚖️ *(Nov 15, Phase 5 Q9, fixed before seeing data)* Arm rule = every category ever shown; no merging, no
  top-K. kids (0.09%) and northamerica (0.02%) stay — with masking they are almost never available, so they
  cost only compute.
- ⚖️ *(Nov 15, Phase 5 Q10)* **Reward-definition limitations to state:** what a user would have done with an
  unshown category is unknown (counterfactual); a category shown many times in one impression has more
  chances of a click; Li et al.'s replay estimator is not used because MSN's logging policy was not
  uniformly random.
- 🔍 *(Nov 16, data review)* **Masking evidence:** 8.7 of 16 categories shown per impression (54%, below
  the 80% cut-off agreed in Q11), 13.9% of impressions show ≤ 3 *(Nov 20 audit: recounted on MIND-large; the facts file's p10 = 3 only bounds it)* → without masking about half the arms would
  be fake zeros each step. **Constant-1 evidence:** 57,335 empty-history impressions on full large (2.2%),
  5,452 on small; on the evaluated streams (history + in-week clicks) 12,380 of 2,270,815 rows (0.55%) on large and 2,122 of
  230,117 (0.92%) on small have an all-zero share vector → the constant is actually needed (cold start); those impressions are
  kept.
- ⚖️ *(Nov 15–16, Phase 5 Q7/Q22)* Protocol: algorithms learn from scratch in every run; only chosen
  settings carry over from small to large; each seed leaves out 10% of users (≈ 66k on large).
- ⚖️ *(Nov 23 audit; summary of the protocols as run)* **Forest Cover:** 2.25M steps per run, seeds 0–9 (tuning seeds 100+),
  E1 stationary vs E2 class rotation every 500k steps, same start row per seed for every method. **NB1 settings:** Forest C = 100,
  λ = 1 (`configs/phase3_stationary.yaml`); MIND C = 1, λ = 1 (Phase 5c); γ = 0.005 on both. **MIND:** E3 real week and E4
  planted shifts at 300k / 1M / 1.5M on MIND-large minus small's users, ≈ 2.04M steps, seeds 0–9.

## 5. Scope & experimental design decisions

- ⚖️ *(Nov 12)* Instructor's success criterion: cumulative regret vs. the paper's Figure 1; NeuralBandit
  must beat LinUCB (Prof. Bouneffouf, Slack).
- ⚖️ *(Nov 13)* Baselines = NB1, NB2, NB3 + **one** classical baseline, **LinUCB** (slides require "at
  least one"; LinUCB because the instructor's check uses it). Random kept as a sanity line.
  Banditron and CTS not reproduced — our Figure 1 will omit them.
- ⚖️ *(Nov 13)* Every baseline runs in every environment (slides: "identical environments and
  evaluation protocols") — Forest Cover and MIND.
- ⚖️ *(Nov 13)* Ablations = core 4: −LLM controller; LLM → rule-based controller; −UCB; −sliding window
  (slides: "remove one component at a time").
  ↪ *Superseded (Nov 18–19): the ablations as run are −controller (slow fade), LLM → rules (boost on every alarm, wait and
  recheck), −detector, −adaptive exploration (full model vs full model + "explore more") and −forgetting (`NB1-LLM_NoForget`);
  MIND only. Component table: `scripts/llm_report.py components` (6e).*
- ❓ *(Nov 13)* Abstract evaluates the new method on MIND; README's E2 also runs it on Forest Cover
  drift. To settle in the Phase 5 plan.
- ⚖️ *(Nov 16, Phase 5 Q25 — resolves the ❓ above)* The new method runs on **both**: MIND (promised in
  the abstract) and Forest Cover drift (E2), for a head-to-head with the paper's "75k–350k" steps to
  stabilise — the abstract's own motivation. Whether ablations also run on E2: decided later (cost
  incl. LLM API calls). ↪ *Decided: ablations run on MIND only (user, Nov 17; Forest plan F5, Nov 21–22).*
- ⚖️ *(Nov 16, Phase 5 Q24)* MIND has two experiments: **E4** (planted shifts at known times) is the main
  adaptation-time test — adaptation time needs a known drift moment; **E3** (real week, untouched) is the
  real-behaviour check. Revisit after the data review.
- ⚖️ *(Nov 16, Phase 5 Q26)* Article-level (shared-network) MIND formulation → future work.
- ⚖️ *(Nov 16, Phase 5c plan, all decided with the user; full text in `paper/plans/phase-5c.md` §8)*
  **How the MIND baselines were run (paper "Experimental setup"):**
  - Tuning budget = only what the paper leaves open: NB1's C and λ re-tuned on MIND-small over the paper's
    15-setting grid (seeds 100–102, best total reward); LinUCB's α likewise (Phase 5b). The paper's
    γ = 0.005 and γ_model = 0.1 kept unchanged — NB stays the published algorithm, and the abstract's gap
    is exactly NB's *fixed* exploration. NB2/NB3 use the paper's full 15-model grid, nothing tuned.
    Paper sentence: "we use the paper's γ, γ_model and tune only the settings it leaves open".
  - 10 seeds (0–9) as on Forest Cover; popularity line included as a labelled hindsight reference.
  - Success on MIND is not pass/fail on "NB beats LinUCB" (no instructor criterion exists for MIND; making
    it pass/fail would invite tuning toward a result). Done-check = runs complete and finite, Random ≈ its
    analytic value, outputs produced.
  - Statistics: mean ± std now; significance tests in one later step for all experiments (paired over
    seeds is possible: every algorithm sees the same users within a seed; per-step rewards are kept in
    `results/raw/`, local only).
  - Figures: day boundaries on the regret plot = mean day-start step over seeds (seeds differ by ≤ 2,436
    steps = 0.12% of a run); the per-day chart uses each seed's own boundaries.
- ⚖️ *(Nov 16)* **Phase order:** 5c = baselines on MIND E3 → 5d = design E4 (planted shifts) + baselines
  on it → Phase 6 = the new method (planned in a separate session). E4 is designed **before** the method's
  results exist, so the main drift test can't be shaped (even unintentionally) to suit the method.
- ⚖️ *(Nov 16, data review)* **E3 is worth more than expected** (user): the real week has strong,
  event-like interest drift (daily category click shares: music 5% → 25% → 8% around Nov 10, finance 22%
  on Nov 12, sports 11% → 31% on Nov 15; identical pattern in small and large). E3 is therefore a real
  adaptation test, not only a sanity check; the daily table motivates it in the paper. E4 stays the
  precise adaptation-time test (natural spikes have no clean start moment at our daily resolution).
- ⚖️ *(Nov 16, data review — side-agent note)* On MIND every impression has ≥ 1 click, so dynamic regret
  = steps − cumulative reward: **one metric, not two**. Paper: MIND regret curves (Figure 1 style) as
  the main charts, click rates in tables/text, one sentence stating the equivalence; never presented as
  two independent wins. On Forest Cover they differ (regret uses the 0.93 reference).
- ⚖️ *(Nov 16)* **Data review result:** all MIND decisions re-checked against small and large; none
  changed. Additions: drop large's duplicate impressions (3 duplicate pairs: 6 rows, 3 dropped, the first copy kept); E3
  upgraded in importance.
- ⚖️ *(Nov 16, Phase 5b build)* Context = shares over **all 18** news categories (incl. the 2 never shown,
  so no past click is discarded) + constant 1 → **d = 19**; arms = the 16 shown categories. Processed:
  `mind_small.npz` 230,117 rows; `mind_large.npz` 2,270,815 rows (small's users and 3 duplicate pairs
  removed). Masking implemented in every policy; with no mask (Forest Cover) every code path and random
  draw is unchanged — **Forest Cover reruns are step-for-step identical** to the saved Phase 2–4 runs
  (all algorithms, both panels, 2 seeds × 50k steps; a 5k-step version is a permanent test).
- 📊 *(Nov 16, Phase 5b)* **MIND-small sanity + LinUCB α tuning** (`results/phase5_mind_tune_summary.csv`;
  tuning seeds 100–102, ≈ 207k steps each, 27 runs in 75 s). Mean reward (click rate of the chosen
  category):

  | | seed 100 | 101 | 102 |
  |---|---|---|---|
  | Random | 0.199 | 0.199 | 0.200 |
  | Popularity (hindsight reference) | 0.359 | 0.360 | 0.360 |
  | LinUCB α = 0.01 … 2 | 0.432–0.437 | 0.433–0.437 | 0.431–0.437 |
  | **LinUCB α = 0.5 (best)** | **0.437** | **0.437** | **0.437** |

  - ✅ Random 0.1993 = its analytic value 0.1995 → reward wiring and masking are correct.
  - ✅ Every LinUCB α beats Random (×2.2) **and the popularity line** (0.43 vs 0.36) on every seed →
    the category-share context carries real personal signal.
  - **α = 0.5** is best on all 3 seeds (chosen by total reward, plan Q23). As on Forest Cover, α barely
    matters (0.432–0.437). Use α = 0.5 for LinUCB on MIND.
  - LinUCB runs at ~8k steps/s with 9 parallel jobs → a 2.04M-step MIND-large run ≈ 4–5 min.
- 📊 *(Nov 16, Phase 5c)* **NB1 tuning on MIND-small** (`results/phase5c_tune_nb1_summary.csv`; paper grid,
  seeds 100–102, one pass ≈ 207k steps, 45 runs in 4 min). Mean click rate: **C = 1, λ = 1: 44.6%** (best
  on all 3 seeds) ≈ C = 5, λ = 1: 44.5% > C = 25, λ = 1: 44.0% … C = 100, λ = 1: 40.0%; λ = 0.01 is worst
  for small nets (C = 1: 36.7%). → **NB1 on MIND = C = 1, λ = 1** (user confirmed at the checkpoint).
  - 🔍 The **opposite** of Forest Cover (C = 100, λ = 1 best there). With one hidden unit and no biases,
    NB1 is close to a per-arm logistic model of the category shares — the MIND category context looks
    mostly linear. Tuned NB1 (44.6%) already edges LinUCB (43.7%) on small.
  - ⚠️ Caveat: tuning passes are ~10× shorter than the final MIND-large runs (≈ 207k vs 2.04M steps), which
    may favour small, fast-learning networks; Forest Cover had the same issue (500k vs 2.25M).
  - ❓ **For Phase 6 and the paper's framing (side-agent note, Nov 16; written when NeuralUCB was the base, superseded by the NB1
    switch on Nov 18):** if MIND's category context is
    mostly linear, NeuralUCB's edge over LinUCB on MIND may come mainly from **adapting to drift**, not
    from being neural — frame MIND results around adaptation, and don't promise non-linear gains there.
    **Evidence to check after the E3 runs:** NB2's EXP3 model weights on the full 2.04M-step runs
    (saved per run) show whether large networks win once runs are long — that tests the caveat above.
- 📊 *(Nov 16, Phase 5c)* **MIND-large E3 (real week), baselines** (`results/phase5c_mind_e3_table.csv`,
  `_daily.csv`; figures `mind_e3_regret.png`, `mind_e3_daily.png`, `mind_daily_categories.png`). 60 runs
  (6 × seeds 0–9), ≈ 2.04M steps each, 2 h 29 min on 8 cores (M2: 4 performance + 4 efficiency cores).
  Done-check passed: all runs finite; Random − analytic ≤ 0.0003 on every seed.

  | | click rate (mean ± std) | final regret |
  |---|---|---|
  | **NB1** (C = 1, λ = 1) | **46.0% ± 0.04** | **1.104M** |
  | NB2 | 45.6% ± 0.06 | 1.111M |
  | LinUCB (α = 0.5) | 44.7% ± 0.03 | 1.130M |
  | NB3 | 43.6% ± 0.14 | 1.153M |
  | Popularity (hindsight reference) | 37.2% ± 0.01 | 1.283M |
  | Random | 20.4% ± 0.02 | 1.626M |

  - 🔍 **NB1 and NB2 beat LinUCB on MIND too** (+1.3 and +0.9 points), as on Forest Cover; NB3 is below
    LinUCB. All learners beat the fixed popularity rule by 6–9 points → personalising and adapting pay.
    Seed spread is tiny (≤ 0.14 points), so the ranking is stable (formal tests: later statistics step).
  - 🔍 **Per day:** LinUCB is best on the first day (learns fastest); NB1/NB2 lead on the other days except Nov 14 (LinUCB 42.0% vs NB1 41.9%). Every
    learner peaks on **Nov 10** (the music spike). On **Nov 15** (sports spike) LinUCB stays at 41.8%
    while NB1/2/3 jump to 45–46%; the fixed popularity rule falls (41% → 31%, with small rebounds on Nov 10 and Nov 12) as interests move
    away from its whole-week ranking — the clearest picture of natural drift hurting a non-adaptive rule.
  - 🔍 **Answer to the "is MIND linear?" question:** on the full 2.04M-step runs, **NB2's EXP3 puts 51% of
    its weight on C = 25** (λ = 1), 16–17% each on C = 1 and C = 5, 14% on C = 50, **2% on C = 100**
    (argmax: C = 25 in 6/10 seeds). So with long runs a **mid-size network is preferred** over C = 1 —
    the tuning winner (C = 1) was partly a short-run effect, and MIND is **not purely linear**. But very
    large networks gain nothing, the margins are small (NB1 C = 1 still has the best overall click rate,
    NB2 pays for running 15 models), and λ = 1 wins everywhere. **For Phase 6:** frame MIND gains mainly
    around adaptation; some, but modest, non-linear structure exists.
  - 🔍 **NB3's lock-on reappears, stronger:** 69% of its per-category EXP3s end on the weakest model
    (C = 1, λ = 0.01) — same mechanism as Phase 4 (only the played category's EXP3 is rewarded) → NB3 is
    the weakest learner on MIND.
- 📝 *(Nov 16, user: keep for the paper)* **Two definitions to state in the paper:**
  1. On MIND every impression has ≥ 1 click, so **dynamic regret = steps − cumulative reward** — one
     metric shown two ways, never two separate wins (regret charts; click rates in tables/text).
  2. The **popularity reference line** ranks categories by their share of **all** impressions in which
     they were clicked (unclicked or unshown = 0), not by click rate when shown; it plays the highest-
     ranked category among those shown. Hindsight (whole run), non-learning, not a baseline.
- 📊 *(Nov 16)* **NB2 speed on MIND** (measured, 20k steps, one job alone): 408 µs/step vs 325 µs on
  Forest Cover (×1.26) — 16 arms vs 7 cost more, partly offset by fewer non-zero inputs (median 8 vs 12;
  the networks only process non-zero inputs). → one MIND-large run ≈ 14 min alone, ≈ 60–70 min with 8 in
  parallel (Phase 4 NB2: 39–54 min; *measured in Phase 5c: 51–53 min*) → ≈ 2.5 h for 10 seeds of NB2. (Side-agent note predicted ×2; the
  earlier "40–50 min" estimate ignored the arm count.)

- 📝 *(CLAUDE.md, "Ground truth")* **Workflow lesson:** we first assumed all of the paper's classical
  baselines were required; the slides only say "at least one", so we build one (LinUCB). Since then every
  decision traces to a source, in this order: course slides + instructor Slack > approved abstract >
  base paper > primary papers of adopted methods > user decisions; anything none of them requires is out
  of scope. (Good methodology point for the presentation.)
- ⚖️ *(Nov 13)* "Common toolkit" integration deferred — not raised until the user does.
- 📅 **Deadlines:** instructor checkpoint Wed Nov 18 (NB2 must beat LinUCB — passed, Phase 4); paper
  working target Sun Nov 29 (official Dec 1); presentation + demo Mon Dec 14.
- ⚖️ *(Nov 15, Phase 2 D7)* Forest Cover metrics so far: cumulative regret vs 0.93 + last-100k accuracy;
  dynamic regret and a formal **adaptation-time definition are still open** — the only recovery measure
  so far is our ad-hoc one in §6 (Phase 4). To define in Phase 5d (E4) and apply to E2 as well.
  ↪ *Settled by Phase 5d R2 (next entry): clicks lost per shift decides; applied to E2 in `forest_e2_recovery.csv` and
  `forest_full_e2_*`.*
- ⚖️ *(Nov 17, Phase 5d R2)* **What decides "adapts better" (fixed before Phase 6):** per shift, **clicks
  lost** (extra regret vs the no-shift run over the 500k steps after the shift) decides; adaptation time
  (R10 stopwatch, 95%, on 10-seed-averaged curves, "> X" if not recovered) and the click rate are reported
  alongside. Reason: on Forest Cover the 95% bar is often never reached (LinUCB, NB1 "> 500k" after every
  drift), so the stopwatch can't rank methods.
  **Refined (S2, Nov 17):** "adapts better" needs fewer clicks lost **and** at least as many total E4 clicks in
  the same window — otherwise "trades normal performance for robustness" (Random loses ~0 clicks by never learning).
  **Margin (S3, Nov 17):** a difference counts only if the 10-seed means differ by > 2 × combined standard
  error; otherwise "no clear difference"; Random shown as the noise floor.
- 🔍 *(Nov 17, Phase 5d planning, verified on saved runs)* **Forest Cover recovery under the new, sourced
  measure** (R10 stopwatch on 10-seed-averaged curves vs the stationary run): LinUCB and NB1 never get back to
  95% before the next drift; NB2 recovers after drift 1 only (220k steps); NB3 after drifts 1–3 (339k, 369k,
  443k). This is **stricter** than Phase 4's ad-hoc "within 2 points of the pre-drift level" (§6), because the
  stationary reference keeps improving — the paper must explain both and use the new one. Per-seed stopwatches
  were rejected: they make Random "dip" after every drift on every seed (noise); averaging over seeds removes it.
- ⚖️ *(Nov 17, Phase 5d S1)* **E4 shift times = 300k, 1M, 1.5M**, from a data-only rule fixed before any E4
  run: no shift within ±50k steps of a natural jump (a category's click rate when shown changes by ≥ 0.15
  between the 50k steps before and after). The originally planned 500k sat on the week's biggest natural
  event — **tv click rate 0.08 → 0.52 → 0.14 over ≈ 460k–540k**, in every seed — where stale LinUCB (E3 drops
  to 0.335) got a relabelling windfall while NB1/2/3 (rising to ~0.52 in E3) didn't; that biases clicks lost
  against methods that track real drift. Other natural jumps ≥ 0.15: ≈ 160–200k (music), 360–380k, 640k,
  780–820k, 1.24–1.26M, 1.94–1.96M. Uneven spacing (paper: every 500k), stated with this reason. Caveat: the tv spike
  (≈ 460k–540k) still falls inside shift 1's measurement window [300k, 800k) and drives LinUCB's negative clicks lost there
  (−2,546; §7, Nov 17).
- 🔍 *(Nov 17, Phase 5d S8)* On MIND a planted shift can make an arm almost unplayable (it inherits the
  availability of kids / northamerica, ≈ 0% shown), forcing exploration — Forest Cover has no such effect (all
  arms always available). E4 and Forest Cover adaptation times are therefore **not compared like-for-like**.
- ⚖️ *(Nov 17, Phase 5d R6)* **Rules for Phase 6 from the E4 design:** (1) every method/ablation needs a
  paired E3 + E4 run per seed (adaptation is measured against the same seed's no-shift run) — budget runs and
  LLM API cost; (2) cache/replay LLM answers so runs are repeatable; (3) shift times are never visible to any
  method (settings, prompts, code) — it must detect the change; (4) the LLM sees arm numbers / neutral labels,
  not category names (relabelling is only a pure renaming for arm-agnostic learners), or this is a stated
  limitation.
- ⚖️ *(Nov 17, after Phase 5d results, user agreed)* **What Phase 6 must keep in mind:** (1) the bar is NB1/NB2,
  not LinUCB — "adapts better" needs fewer than ≈ 5.5–6.5k clicks lost at shifts 2–3 **and** at least as many
  total clicks; (2) little room at shift 1 (NB1/NB2 already recover in 14–18k steps) — the chance to show a
  gain is at the later shifts (47k–116k); (3) gains may be small in absolute terms (6k ≈ under 3% of the
  ≈ 220k clicks in a window), so a marginal gain may not clear the 2 × SE margin with 10 seeds; (4) the
  "slower each shift" trend mixes lost plasticity with later, weaker days — if the sliding window flattens
  it, that is evidence for plasticity; (5) only 3 shifts — a stated limitation.
- ⚖️ *(Nov 17, user)* **What the ablations answer:** which component made a meaningful difference. The core 4
  (Nov 13) are leave-one-out from the full model: −LLM controller (= NeuralUCB + window), LLM → rule-based
  controller, −UCB (ε-greedy network + window + LLM), −sliding window (= NeuralUCB + LLM). "NeuralUCB alone"
  (no window, no controller) is **not** among the core 4; whether to add it is a Phase 6 planning question
  (it would separate "NeuralUCB vs NB" from "drift handling"). Each needs paired E3 + E4 runs (rule above).
  ↪ *Superseded: NeuralUCB was replaced by NB1 (Nov 18) and the window by gradual forgetting; the ablations as run are listed
  under the Nov 13 entry above.*
- ❓ *(Nov 17, user ideas for Phase 6 planning — not decided)* (1) NeuralUCB's guarantees appear to be for
  stationary data [UNVERIFIED — check the NeuralUCB paper, log in REFERENCES_VERIFICATION before any claim];
  the window/LLM may be what makes it work under drift. (2) Since NB1 is the best baseline, also try the
  sliding window and/or LLM controller **on NB1** — this would show whether drift handling helps any learner
  or only NeuralUCB. Out of the Nov 13 scope until the user decides; it adds paired runs. (3) **Make Phase 6
  modular:** Phase 5 grew into 5, 5b, 5c, 5d, each needing a full plan; plan Phase 6 as small sub-phases
  (e.g. NeuralUCB alone → + sliding window → rule-based controller → LLM controller → ablation runs), each
  with its own plan, checks and commit, so a deadline slip cuts the last pieces rather than everything.
- ⚖️ *(Nov 17, user)* **Phase 6 decisions and roadmap** (resolves the open items above and the Nov 13 "ablations
  on E2?" question):
  ↪ *Superseded in part: on Nov 18 the base switched from NeuralUCB to NB1 (6a closed, no NeuralUCB full runs) and the sliding window
    was replaced by gradual forgetting. The phases as actually run are listed in CLAUDE.md (Scope).*
  - **Ablations run on MIND E3 + E4 only**; E2 only at the end if time allows. Why: an ablation asks "which
    component matters" — E4 (precise clock) + E3 (real drift) answer it; 4 ablations × E1/E2 × 10 seeds = 80
    more 2.25M-step runs + LLM calls for little new information. The **full model** still runs on E1–E4
    (every baseline did; the proposal compares with the paper's 75k–350k on Forest Cover).
  - **NeuralUCB alone becomes a reported method** (E1–E4): it is built anyway (6a) and separates "NeuralUCB is
    a better learner than NB" from "drift handling helps".
  - **Window / LLM on NB1: deferred**, last optional sub-phase, dropped if short on time (outside the Nov 13
    scope; NB1 learns online with no stored data, so a window changes its algorithm — new design work).
  - **Sub-phases** (each: plan → build → verify → review → report → commit). Build order adds pieces; the
    reported ablations remove one piece from the full model.
    - 6a NeuralUCB alone: build, tune on MIND-small without shifts, full runs E1–E4.
    - 6b + sliding window: build + short checks + tune the window (full E3/E4 runs of this version happen
      in 6e as the "−LLM controller" ablation).
    - 6c rule-based controller: build + short checks + tune (full runs in 6e as "LLM → rule-based").
    - 6d LLM controller → full model: build, then full runs E1–E4.
    - 6e the 4 ablations on MIND E3 + E4.
    - 6f statistics, figures, paper tables.
    - Optional if time: ablations on E2; window/LLM on NB1.
  - ❓ For 6b planning: the window size must be tuned without planted shifts (Q10 fairness rule), but on
    shift-free data the best window may simply be "as large as possible" — decide how to tune it then.
    User idea (Nov 18): test several window sizes. Fair if the size used for the headline comparison is
    chosen without shifted data and the other sizes are shown as a sensitivity sweep (all reported, none
    picked by its E4 result). Also: the user has ideas for the LLM controller — raise them in 6d planning. baselines on E4 keep their 5c
  settings, tuned on MIND-small **without** planted shifts; the new method must be tuned the same way —
  never on shifted data — otherwise it would get a drift-specific advantage the baselines didn't.
- 📄 *(Nov 18, Phase 6a planning; REFERENCES_VERIFICATION C32–C40)* **NeuralUCB paper read in full (arXiv v3,
  checked against the PMLR version) — answers the Nov 17 "[UNVERIFIED]" idea:**
  - ✅ **Its guarantee is for a stationary world:** rewards come from **one fixed unknown function h** for every
    round plus zero-mean noise (Eq. 2.2, p. 2); contexts may be any sequence, but the context → reward map never
    changes. The paper never mentions drift. So E4's relabelling (and E3's natural drift) break the assumption
    behind Õ(d̃√T) — the theory gives NeuralUCB **no** reason to adapt; any adaptation must come from training.
    Paper sentence: "NeuralUCB's bound assumes a fixed reward function (Zhou et al., Eq. 2.2), which concept
    drift violates; this motivates adding a sliding window and a controller."
    ↪ *Superseded (Nov 18): NeuralUCB was tried and replaced, and the window rejected; use this only as background for why
    NeuralUCB's guarantee doesn't cover drift.*
  - 🔍 It also trains on **all past data, restarting from θ₀ each time** (Alg. 1–2, p. 3) — with long runs this
    remembers the old world, which is exactly what 6b's window will cut. (↪ *6b's window was later rejected for gradual
    forgetting.*)
  - 🔍 The bound also needs a very wide network, a specific step size and unit-norm duplicated inputs
    (Assumption 4.2, Thm 4.5); the authors' own experiments relax all of these (m = 100, diagonal Z, constant γ,
    tuned η) — so in practice NeuralUCB is a heuristic with a theoretically-motivated bonus, as ours will be.
  - 🔍 The paper names NeuralBandit [allesiardo2014] directly (p. 3): "UCB … more effective than ϵ-greedy", one
    network instead of K — but never runs it as a baseline. ~~Our E1–E4 runs are a direct test of that claim.~~
    ↪ *Not true any more: 6a was closed with no NeuralUCB full runs (Nov 18), so the paper cannot test this claim; only the
    MIND-small tuning comparison exists (41.7% vs NB1 44.6%).*
  - 🔍 Their real-data runs are **T = 15,000** steps (§7.2) with J = 1000 SGD steps of batch 500 every 100 rounds
    — 5,000 gradient evaluations per new observation; our runs are 2.0–2.25M steps (×150).
  - 🔍 The authors' code (uclaml = Prof. Gu's lab; no license → reference only) differs from the paper in init,
    regulariser, batch size, bonus formula, and keeps only every 100th observation after round 2000 (C40).
- 📊 *(Nov 18, Phase 6a planning)* **Measured NeuralUCB cost** (throwaway numpy prototype, paper form: disjoint
  arms, one hidden ReLU layer, m = 100, diagonal Z; real contexts; M2): one job alone — selection + Z update
  85 µs/step (MIND-small, K = 16, d = 19) / 71 µs (Forest Cover, K = 7, d = 94); one SGD step 0.12 ms (batch 1),
  0.39 ms (batch 50), 0.8–0.9 ms (batch 500). **8 jobs in parallel: ×4–5 slower** (selection ≈ 420 / 320 µs,
  batch-500 step ≈ 4 ms) — same factor as Phases 4–5. ⇒ the paper's schedule (J = 1000, batch 500, every 100
  rounds) would take **≈ 23 h per MIND-large run** in parallel — infeasible; the authors' repo schedule ≈ 2–5 h
  per run. Training budget is therefore a planning decision (phase-6a plan).
- 🔍 *(Nov 18, Phase 6a review, fresh-context Opus; checked analytically)* **The paper's step-size grid does not fit
  its own network form:** with f = √m·w₂ᵀReLU(W₁x) (Eq. 2.3) the gradient at init has ‖g‖² ≈ m‖x‖² (≈ 1,700 on
  Forest Cover, ≈ 275 on MIND), so a plain gradient step is stable only for η ≲ 1e-3 (Forest) / 7e-3 (MIND),
  while the paper's grid is η ∈ {2, 5}·10⁻ⁱ, i = 1…4 (up to 0.5). Scratch runs: on Forest 6 of 8 η values → NaN
  within a few rounds. The grid likely belongs to an implementation like the authors' code (no √m, default init,
  normalised inputs). ⚖️ **Decision (user, Phase 6a R1):** step = η/m, following Thm 4.5's η ∝ 1/m (p. 4);
  divergent settings fail fast and count as failed (R2). Paper sentence: "the paper's η grid is applied as η/m,
  the 1/m scaling of its Theorem 4.5, because with the √m output scaling of Eq. 2.3 the raw grid diverges."
- 🔍 *(Nov 18, Phase 6a review)* **Paper ambiguity — training before round 2000:** §7.2 trains "every 100 rounds
  starting from round 2000" (literally: none before), Alg. 1 trains every round; the authors' code trains every
  round before 2000. ⚖️ We train every round before 2000 (user, R6) — 0.1% of a run.
- 🔍 *(Nov 18, Phase 6a review, maths checked)* The paper's mirrored init on a doubled input [x, x]/√2 equals a
  width-m net on raw x with mirrored hidden pairs (first layer [W; W]/√2, output (w, −w)): both input copies always
  get identical updates. Same f, training path and penalty; the diagonal-Z bonus matches with g²/(2m) for the first
  layer. Built this way (user, R5) — no doubled input.
- ⚖️ *(Nov 18, professor via Slack + user)* **The base learner changes from NeuralUCB to NB1.** The user asked the
  professor about compute time and NeuralUCB's MIND result. The question gave him: tuned NeuralUCB 41.8% (as sent; exact 3-seed mean 41.75%) clicks on MIND-small vs
  LinUCB 43.7% and NB1 44.6%; about 5 h per full set of NeuralUCB runs; about 30 h of compute left before Dec 1. His
  reply: "switching to NB1 is reasonable given the computational constraints", and "make sure to include appropriate
  baselines and ablation studies to evaluate the contribution of each component."
  Why NB1 and not NB2/NB3: it is the best of the three on MIND E3 (46.0% vs NB2 45.6%, NB3 43.6%), and as one
  network instead of a 15-model committee it is ≈ 15× faster per run (≈ 3 min vs ≈ 50 min on E3, Phase 5c summary).
  - **Why we considered switching, and why we switched (for the paper):**
    1. *Compute.* The paper's training schedule (J = 1000 SGD steps of batch 500 every 100 rounds) would take ≈ 23 h
       per MIND-large run (measured, entry above). On top of that, the paper's runs are 15k steps and ours are 2–2.25M. We cut
       the schedule to J = 50 (J check) and it still cost ≈ 5 h per set of 40 full runs. NeuralUCB was the base of every later phase
       (window, controllers, ablations): ≈ 30 h of compute left on one laptop before Dec 1, every batch run overnight,
       no room for reruns.
    2. *Results.* Even tuned, it scored below the simpler methods on MIND-small (41.7% vs LinUCB 43.7%, NB1 44.6%).
       Likely causes: the cut-down training means it is undertrained; and it retrains on all past data equally, only every
       100 rounds, so it is slow to follow MIND's natural drift. LinUCB also assumes a fixed world but updates exactly
       after every click. Raising the training budget to close the gap would slow every later phase by the same factor.
    3. *Theory.* Its regret guarantee assumes a fixed reward function (Eq. 2.2), so the theoretical reason for picking it
       does not cover drift, which is the project's main question.
    4. *The alternative.* NB1 is already the best baseline on MIND and ≈ 15× faster than NB2/NB3. Having the controller set
       its exploration rate keeps the abstract's aim of replacing fixed exploration. (↪ *Not how it ended: γ control was
       tested in 6c and 6e and not adopted; the final model keeps γ = 0.005 fixed.*)
    The instructor agreed: "switching to NB1 is reasonable given the computational constraints."
    Suggested paper sentence: "We first implemented NeuralUCB as the base learner, but under our compute budget it had
    to be trained far less than in its original paper, and it underperformed simpler baselines on MIND-small (41.7% vs
    44.6% clicks for NB1). We therefore build on NB1 and make its exploration rate adaptive instead."
    ↪ *The last sentence is wrong for the final model; use: "We therefore build on NB1." (exploration stays fixed; see the
    current deviation list, Nov 23, below).*
  - **New full model:** NB1 + sliding window + LLM controller. The controller also sets NB1's exploration rate γ
    (fixed at 0.005 in the paper), so exploration adapts to drift instead of staying fixed.
    ↪ *Superseded: final model = NB1 + gradual forgetting + Page-Hinkley alarm + LLM controller that boosts the fade rate only
    (Nov 18–19).*
  - **Deviations from the approved abstract (Oct 5), to state in the paper:** ↪ *Superseded: items 2 and 4 describe a design
    that was not kept; the current list is the Nov 23 entry "Current deviations from the approved abstract" below.*
    1. NeuralUCB is no longer the base learner.
    2. "Uncertainty-aware exploration" becomes **drift-adaptive exploration**: the controller changes one global γ.
       This is not a per-context uncertainty bonus.
    3. The near-√T regret guarantee is no longer claimed. It covered stationary data only anyway (entry above).
    4. Ablation "−UCB" becomes **"−adaptive exploration"**: the controller is not allowed to change γ.
  - Unchanged: the sliding window, the LLM controller with its agents, the rule-based counterpart, MIND, E1–E4,
    the metrics, the main goal (faster adaptation after drift), and the baselines (NB1/2/3, LinUCB; Random and
    Popularity as sanity lines).
  - **Ablations now (leave one out of the full model):** −LLM controller (NB1 + window); LLM → rule-based
    controller; −adaptive exploration; −sliding window.
  - ⚖️ *(user, Nov 18)* NeuralUCB's Forest tuning was **stopped** at 67 of 128 runs, which stay saved in results/raw.
    Forest Cover adds nothing to the main claim (adaptation on MIND). In the paper NeuralUCB is the method we tried
    and replaced, reported with the MIND tuning numbers. **Phase 6a is closed (user, Nov 18):** no NeuralUCB full runs
    on any dataset. The code, tests and tuning results stay in the repo as the record.
  - ❓ For 6b planning: NB1 learns online and stores no past data, so "a sliding window on NB1" needs new design
    work (noted Nov 17). Also: −LLM = the 6b runs and LLM → rules = the 6c runs, so only −adaptive exploration
    and −window may need new runs (to confirm in 6e planning). ↪ *Superseded: −controller = the 6b part 2 slow fade;
    −forgetting and −adaptive exploration were run as new versions in 6e.*
- ⚖️ *(Nov 18, Phase 6b plan approved; `paper/plans/phase-6b.md`)* **NB1 + sliding window.**
  - **Mechanism (Q1, Q2, Q3):** reset + retrain (abrupt forgetting). NB1 stores its logged Eq. 1 updates. Every R = W/5 steps,
    once t > W, a fresh network learns them once, oldest first. Gradual forgetting and reset-only-on-drift were
    rejected for 6b (↪ *gradual forgetting was then tested in 6b part 2 and adopted*). Sources: Gama et al. 2014 §3.1.1–3.1.2, §3.3.1–3.3.2 (fixed sliding window = standard baseline;
    blind vs informed adaptation).
  - **W tuning (Q4, R2):** grid 10k/20k/50k/100k on MIND-small, seeds 100–102, no shifts. Pick the smallest windowed W within
    2 × combined SE of the best (bigger windows stay identical to NB1 longer, so they are favoured mechanically).
    Converted to MIND-large by time span × 9.868 (total rows 2,270,815 / 230,117).
  - **E3 + E4 runs (Q6, R1):** 7 sizes, 10k/20k/50k (count) + 99k/197k/493k/987k (time span), 10 seeds, 140 runs.
    Why both scales: every time-span size except the smallest (99k) is longer than NB1's own recovery (14k–114k), and W ≥ 250k doesn't reset
    before shift 1. Pre-registered: "the window hurts at shifts" is a possible result, read as a property of blind
    windows (a rebuild from old-world rows) and the motivation for 6c/6d's triggered reset.
  - MIND only (Q5); checkpoint before the full runs (Q7); gradual forgetting gets its own plan later (Q3b).
  - 🔍 Literature, all papers read in full: SW-UCB (Garivier & Moulines 2011) and SW-UCB for linear bandits (Cheung et al.
    2019) set the window from the horizon and the amount of change, which we can't know, so W is tuned. Cheung's
    Bandit-over-Bandit (EXP3 picks the window per block, with a fresh learner each block) is the published precedent for
    a higher-level learner choosing W (6c/6d; ↪ *the 6c/6d controllers ended up choosing fade boosts, not W*). Dohare et al. 2024: small networks also lose plasticity, but a full
    reinitialisation is only their (weaker) baseline. This motivates testing a reset; it doesn't show one helps NB1.
- ⚖️ *(Nov 18, Phase 6b part 2 plan approved; `paper/plans/phase-6b2.md` rev. 3; this entry also pre-registers the decision rule, before any E3/E4 fade run)* **NB1 + gradual forgetting.**
  - **Mechanism:** after NB1's update, at every step, every category's network (both layers) does θ ← θ − ρ(θ − θ₀) toward its
    own initial draw. This is "L2 Init" [kumar2024 §3, App. A.3] up to an O(αρ) term. Rejected: toward zero, toward fresh
    weights (both worse in kumar2024 §5.3), and fading only the arm that learned (scored lower on MIND-small at 1/50k, seeds 100 /
    101: 0.4335 / 0.4376 vs 0.4425 / 0.4437 for fading every arm; phase-6b2.md).
  - **Tuning:** ρ ∈ {1/10k, 1/20k, 1/50k, 1/100k} on MIND-small, seeds 100–102, no shifts; headline = best mean (the paper's
    rule; expected to pick the slowest fade, stated).
  - **E3 + E4 runs:** 8 rates (the 4 as tuned, plus ÷ 9.868 = 1/99k, 1/197k, 1/493k, 1/987k), 10 seeds, 160 runs.
  - **Decision rule (pre-registered):** each setting is a point (E3 click rate, mean clicks lost per shift). A fade beats a window
    if it is not worse on either and better on one (2 × unpaired SE, ddof 1). **6c/6d's controller sets a fade rate if some fade beats ≥ 2 of
    the windows 10k / 20k / 50k**; otherwise the window stays. The larger windows' clicks-lost values are distorted by the trap
    in their no-shift twins (−2.5k to −12k per shift), so they are reported but don't decide. Placebo: plain NB1 must beat < 2 small
    windows (on the 6b numbers it beats 0). Traps and post-shift clicks are reported, not deciding. The rule was set after seeing 6b's window
    results and the MIND-small fade prototype, never any E4 fade result.
  - How the rule got here: a first pair rule was too strict (a tie on E3 clicks failed). The revision was too lenient (plain NB1 would have won
    most pairs). The trade-off rule, restricted to trustworthy windows, came out of two fresh-context reviews and the user's decisions.
- ⚖️ *(Nov 18, user, after the 6b part 2 results)* **Gradual forgetting becomes NeuralBandit++'s forgetting method; the
  sliding window is the method tried and rejected.**
  - **Judged against the paper's goal** (adapt faster after drift than NB1 without losing clicks; abstract, README §1) — **on
    MIND-large; decided Nov 18, before the Forest runs.** On Forest (Nov 23) the "without losing" half fails: the slow fade is
    −1.14 ± 0.13 points whole run (−1.92 last 100k) vs NB1 on stationary data, and only clearly better than NB1 at drifts 2–3
    (§8 Forest RESULTS). The choice of fading over the window stands (the window was never run on Forest).
    - The slow fade (1/987k) adapts better than NB1 at all 3 shifts (recovery 10k / 15k / 42k vs 11k / 45k / 113k) and keeps
      NB1's clicks on the real week (45.96% vs 45.97%). It gets **more** total clicks on the drift data (E4 45.47% vs 45.18%) and
      never traps.
    - The windows adapt fast but cost 1–3 points of clicks, hit the dead-arm trap, and depend on rebuild timing (493k check).
  - **New full model:** NB1 + gradual forgetting (fade toward θ₀) + a controller that sets the **fade rate** and the
    exploration rate γ (6c rule-based, 6d LLM).
    ↪ *Superseded: the final controller sets the fade rate only (6c R2, Nov 18). γ control was tested in 6e and not adopted.*
  - **The pre-registered window-vs-fade rule** (which favoured the smallest windows; they give up 2–3 points of clicks) is reported
    as one honest line in the methods, not a headline:
    "a pre-registered pairwise rule favoured the smallest windows, which give up 2–3 points of clicks; we chose fading because it
    meets the paper's goal [on MIND]". The rule was a planning tool for the knob choice; the data answering the primary question
    decide. The paper must add "on MIND" and the Forest cost.
  - **Another deviation from the abstract** (after the NB1 switch): "sliding window memory" → **gradual forgetting**. The idea
    (forget old data so the model can follow drift) is unchanged.
  - **Ablations** (each removes one piece of the final model):
    - **−controller** = NB1 + fixed fade (already run: 6b part 2);
    - **LLM → rule-based** (6c);
    - **−adaptive exploration** (the controller sets the fade only);
    - **−forgetting** (the controller sets γ only, no fade; replaces "−sliding window").
    ↪ *Superseded (Nov 19): the ablations as actually run are listed under "Phase 6e results" in §8 (component table): no forgetting
      (`NB1-LLM_NoForget`), adding exploration (`NB1-LLM_Explore`), the alarm (LLM on a schedule), the LLM's judgement (wait-and-recheck
      rule), the controller as a whole (slow fade alone).*
    The window is **not** re-tested in the ablations, because it is not part of the final model. It appears as a design comparison
    (6b vs 6b part 2: 7 window sizes vs 8 fade rates, E3 + E4, 10 seeds each).
  - The user has questions about the LLM and rule-based controllers to raise in a separate 6c planning session.
- ⚖️ *(Nov 18, Phase 6c design discussion + plan approved; `paper/plans/phase-6c.md` rev. 2)* **The controller design.**
  - 🔍 **Two findings that shaped it** (MIND-small, seed 100, checked Nov 18):
    - **γ is close to a dead knob in NB1 as published.** Random exploration plays are 0.41% of steps, and under Eq. 1 as printed
      they never train a network. Raising γ after a drift costs clicks and teaches NB1 nothing.
    - **Forgetting is NB1's real re-try mechanism.** Arms start at an estimate of ≈ 0.49 (0.42–0.58). Trained arms sit far lower
      (mean of shown arms 0.23 with plain NB1). Fading lifts them toward the start (0.35 at fade 1/20k), so arms nothing has
      reinforced lately outrank the favourite and get re-tried. Same mechanism as the dead-arm trap (a stuck arm at ≈ 0.5).
  - **Design:**
    - **Three layers:** NB1 always fades slowly; Page-Hinkley (PH) watches NB1's **surprise** (reward − its estimate for the played
      arm) for a drop; on an alarm a decision-maker boosts the fade rate for a while, then returns to the slow rate.
    - **Event-triggered:** this replaces README's "every N rounds", and the LLM is called only on alarms (cost).
    - **PH, not ADWIN:** PH detects drops only. ADWIN's natural output is a window, and windows mean rebuilds and the dead-arm trap.
      Our design is the gradual-forgetting counterpart of ADWIN's adaptive idea, with no rebuild (paper line).
  - **Versions:**
    - **A** = rules with sparse PH (boosts ≤ 10% of a calm MIND-small run);
    - **B** = rules with sensitive PH (≤ 30%);
    - **C** = sensitive PH + LLM (6d);
    - **D** = Jev (optional);
    - **−detector** = LLM on a schedule with matched calls, **required**;
    - **−adaptive exploration**;
    - **−forgetting**.
  - **Rules:** boost 1/20k for 20k steps on both datasets (= MIND-small and MIND-large; Forest kept the same boost by its own
    decision, plan F4); alarms ignored during a boost; PH reset after it.
  - **LLM's menu:** {1/10k, 1/20k, 1/50k}, each for one memory length. Disclosure: fixed after the fixed-fade E4 results were known.
  - **PH settings:** river defaults (δ = 0.005, min_instances 30) except mode "down", alpha = 1 (Gama et al.'s formula has no
    fading), and λ from the boosted-share budget. Gama et al. (§3.2.1, App. A Alg. 1) give no value for δ; river's docs give no
    source for their defaults.
  - **The LLM never changes PH's settings** (the LLM controller and the sensitive rule use the same detector and threshold; their
    alarms after the first differ, because a boost or a recheck pauses PH and a boost resets it). LLM-tuned detection is future
    work.
  - **Judging (no new pass/fail gate; lesson from 6b part 2):** every version is reported on E3 clicks, clicks lost per shift and
    adaptation time vs NB1 and the slow fade. Claims written in advance:
    - "the controller helps" if a version loses clearly fewer clicks per shift than the slow fade (2 × SE) with no clear click drop;
    - "the LLM helps" if C does so better than both rules versions;
    - otherwise "matched".
  - **Dropped:** headlines/topics as LLM input (clashes with R6: no category names). Jev (TypeSafe, Sept 2026) reviewed: cheap and
    typed, but its vendor says it is weak at arithmetic, it is not deterministic, and it has no paper. So it is an optional extra
    controller; a text LLM is the main one (6d).
  - **Why per-step budgets:** a MIND-small day is ≈ 30k steps, so per-day budgets with 20k-step boosts would have made A and B
    near-constant fast fades (found by the fresh-context review).
- ⚖️ *(Nov 19, Phase 6d design discussion; to resolve in 6e planning)* **Two ablations need redefining because γ left C (6c R2).**
  ↪ *Resolved by the 6e plan (Nov 19, below): "explore more" = γ 0.005 → 0.2 for the action's length, in both new versions.*
  User, Nov 19: all four ablations stay in, as the professor asked.
  - **−adaptive exploration** ("C with γ locked at 0.005"): C never changes γ, so as defined this run *is* C. 6c R2 said the
    fixed-γ check is the −adaptive-exploration evidence. 6e must decide whether that check counts as the ablation, or whether a
    full model with a γ option is needed for the ablation to remove something.
  - **−forgetting** ("controller sets γ only, no fade"): a real run, but it brings back a γ menu that R2 removed from C. It needs its
    own prompt variant: the "always forgets slowly" sentence goes, and the menu offers γ values (e.g. 6c's grid {0, 0.005, 0.02,
    0.05}) instead of fade boosts. 6e decides the menu.
  - **−detector:** same prompt as C except two lines ("A drift alarm has just fired" → "This is a scheduled check", and the
    `history` field's "previous alarm" → "previous check").
  - **LLM → rules:** done (6c A and B). −controller: done (6b part 2).
- ⚖️ *(Nov 19, Phase 6d plan approved; `paper/plans/phase-6d.md` rev. 3)* **The LLM controller design.**
  - **Alarms:** the LLM controller answers the sensitive alarm (λ 90.9), the only one that detects the planted shifts (§6, Nov 19).
  - **One call per look, two roles:** a label (lasting / short-lived / unsure) plus an action from a fixed menu: no change; fade
    1/10k for 10k, 1/20k for 20k, or 1/50k for 50k steps; or look again in 3k steps (once). Plain `anthropic` SDK, structured output,
    no framework. The exploration-tuner agent is dropped (raising γ never helps NB1; see the Nov 20 γ disclosure under "Phase 6c" in §8).
  - **Inputs:** breadth and size of the drop, a per-arm table (recent 3k vs the 20k before) and the previous alarm. Never shown: the
    step number, category names, dataset name, shift times or construction, or the scoring rule. Prompt: neutral, zero-shot, fixed by
    format fixes only (calm MIND-small would reward "never boost"), every version shown to the user.
  - **New version: rule + recheck** (no LLM: wait 3k steps, boost 1/20k for 20k only if the drop persists by 2 SE), so the LLM's
    judgement is tested apart from the recheck.
  - **−detector:** the LLM on an even schedule with a random offset per seed, matched to the LLM controller's call count.
  - **Claims written in advance:** "the LLM helps" if, against the best of the three rules, it loses clearly fewer clicks per shift
    with no clear real-week drop, **or** keeps clearly more real-week clicks with no clear rise in clicks lost per shift (replaces 6c
    R3's LLM clause). Power stated in advance: with 10 seeds, per-shift differences under ≈ 700 clicks read "matched".
  - **Cost decision (user):** Claude Haiku 5.5 for every LLM version (estimated ≈ $4–10 for all required remaining work on high
    effort; Sonnet 5.5 at medium was ≈ $32–100). High vs medium effort is picked from measured cost and time per call. Project-wide
    spending stop $15. A ≈ $1 Sonnet 5.5 agreement check on 50 saved questions. The small model is a stated limitation. No
    temperature setting exists for these models, so reproducibility comes from committed, cached answers plus a 20-question repeat
    check.
  - **Disclosure:** choosing the sensitive alarm and the 15k "shift alarm" window used MIND-large planted-shift alarm positions.
  - Forest Cover for the full model: after 6e if time. Jev: dropped.
- ⚖️ *(Nov 20, professor on Slack, replying to the user's update)* **Both extra experiments approved:** "testing on Forest Cover
  will strengthen the comparison with the original paper, and exploring whether the LLM can trigger temporary exploration could be
  an interesting extension." Also: "I think these results will make the work publishable!" So: (1) the full model on Forest Cover
  (E1 stationary, E2 class rotation), compared with the original paper's recovery times; (2) the improved LLM ("the LLM with category check"): it can
  deliberately trigger a temporary exploration burst to check other categories before deciding, reported as a disclosed
  follow-up on fresh seeds, with the 6d result kept as the main finding. Each gets its own plan (phase loop).
- ⚖️ *(Nov 20, user)* **Order of the remaining work (current):**
  1. **Full model on Forest Cover** (E1 stationary, E2 class rotation), compared with the original paper's recovery times.
     **DONE Nov 23** (results §8 "Forest Cover full model RESULTS"; paper checklist §5, Nov 23).
  2. **The LLM with category check** (the improved LLM: it may trigger a temporary exploration burst to see other categories before
     deciding), reported as a disclosed follow-up on fresh seeds, with the 6d result kept as the main finding.
  3. **6f statistics and figures**, then the paper.
  Steps 1 and 2 were both approved by the professor (Nov 20, entry above). Each is planned by the user in its own separate session
  (phase loop). References are checked while the paper is written.
- ⚖️ *(Nov 22, Forest Cover plan approved; `paper/plans/forest-full-model.md` rev. 4, after three fresh-context reviews, each
  finding checked against the code and data)* **The full model on Forest Cover (stationary E1, class rotation E2).** Main decisions
  (user, Nov 21–22; full reasons in the plan §2, §7):
  - Settings re-fitted only on stationary Forest with held-out seeds (100–109), never on drift data; boost sizes, LLM menu and
    windows kept from MIND (6c menu disclosure carries over).
  - Base fade by MIND's own rule (best whole-run stationary accuracy) on 1/100k–1/1M, all slower than the boosts (a boost replaces
    the base rate). Alarm thresholds by 6c's procedure in full (10% / 30% budgets, offline replay, real-run confirmation);
    disclosed that the 30% budget may make the alarm busier than on MIND-large.
  - Five versions, as MIND's: slow fade; boost on every alarm (strict, sensitive); wait-and-recheck; the LLM controller.
    Baselines reused from the saved Forest runs.
  - Forest prompt = a domain swap of v3 that hides the dataset and the experiment's design; [N] and the "already over" sentence
    set by pre-stated rules from a saved spike check, validated first by re-running MIND's calm spike check; a dataset-name search
    over the LLM's reasons; disclosed that play shares roughly track Covertype's class mix.
  - Claims pre-registered, seed-paired, each at drifts 1–3; "beats the paper's methods" carries the Phase 5d guard (fewer answers
    lost and no clear drop in total correct answers). Plus the rough Phase 4 measure for the side-by-side with the paper's
    75k–350k (which is about NB2/NB3). 6f's test choice changes tables only, never these claims.
  - Facts checked for the plan: NB1 stalls on Forest drift (end-of-segment accuracy 75.5 / 61.2 / 53.3 / 54.3% vs stationary
    79.7 / 81.0 / 81.7 / 82.0%; `phase3_*`), i.e. loss of plasticity; fading costs ≈ 2.5× per step on Forest (100 hidden units).
  - Correction recorded: the 6c plan's "boost 1/20k for 20k on both datasets" meant MIND-small and MIND-large, not Forest.
- ⚖️ *(Nov 23, after the Forest results; checklist of Forest decisions the PAPER must state — collected from the plan, the
  build notes and the results; each is sourced in the entries named; corrected the same day after a full audit of the log)*
  1. **What runs where:** the full model and its controller variants run on Forest E1/E2 (5 versions, 10 seeds), with baselines
     reused from Phases 2–4 (same seeds, same data order). The ablations (−detector, −adaptive exploration, −forgetting) are
     MIND-only (user, Nov 21–22; plan F5).
  2. **No tuning on drift data:** every Forest setting was fitted on stationary Forest with held-out seeds (100–102 for the fade
     and the thresholds, 100–109 for the spike check; calibration entry, §8):
     - base fade 1/1M by MIND's rule (essentially MIND-large's 1/987k; only the grid differs);
     - thresholds strict λ 37.6 and sensitive λ 30.2 by 6c's 10% / 30% boosted-share budgets;
     - [N] = 5,000 and the "already over" sentence by the pre-stated spike-check rule.
     Kept from MIND unchanged: boost 1/20k × 20k, the LLM menu, the 3k / 20k windows and `min_plays` 30.
  3. **Deviations from MIND, disclosed:**
     - the 23k PH warm-up (F3b, user, Nov 22: NB1's start-up learning set off one alarm in every run's first 3k steps; MIND had
       none);
     - the fade grid 1/100k–1/1M, slower than on MIND (a boost replaces the base rate, so the base must be slower than every boost);
     - the pre-run caveat that the 30% budget might make the sensitive alarm busier than on MIND-large did not come true: the
       grid has a cliff at λ 24.2, so the sensitive λ 30.2 boosted at most 10.7% in the replay, 3.6–4.4% in the confirmation runs
       and at most 6.2% (2–7 boosts) in the main stationary runs (MIND-large: 7–10%). Strict 37.6 and sensitive 30.2 are adjacent
       grid values;
     - every fade has a clear stationary cost on Forest (1/1M: −1.14 points whole run and −1.92 last 100k vs NB1 in the main runs;
       MIND: −0.009), most likely because NB1 keeps improving on stationary Forest for the whole run (72.6% → 81.9% per 250k).
  4. **The prompt:** `controller_forest_v1` = v3 with the domain words swapped, [N] set to 5,000 (MIND: 10,000) by the spike-check
     rule, and the short-lived cause reworded ("an unusual stretch of incoming items briefly makes the learner's predictions less
     accurate"; plan rev. 4, Appendix A). It hides the dataset name and the experiment
     design (no "planted", no "rotation"); a search of all 305 reasons found 0 dataset terms. Disclosed: per-arm play shares
     roughly track Covertype's class mix, so a model could in principle guess the domain; Covertype is a known drift benchmark.
  5. **Statistics:** claims pre-registered before any main run (Nov 22 entry, §8), seed-paired, 2 × SE, each at drifts 1, 2, 3
     separately; drift 4 (250k) reported only.
     - "The controller helps" is a disclosed multiple comparison (any of four controllers).
     - Verdicts within ≈ 1.25× of the 2 × SE line, to be reported as marginal:
       - strict alarm vs slow fade, stationary (−0.35 ± 0.30). The same number decides the LLM's route-(b) "helps" vs the strict
         rule;
       - strict alarm vs slow fade at d3 (−38.3k ± 37.0k, 1.04×);
       - LLM vs sensitive boost-every-alarm at d2 / d3 (+27.9k ± 25.7k, +31.4k ± 30.0k);
       - the full model vs NB2 at d1 (−7.7k ± 6.4k, 1.21×), its only "better" against NB2 at d1–3.
     - Note for the stationary numbers: the recheck rule and the LLM never boosted on calm Forest, so their stationary accuracy
       equals the slow fade's by construction (controller cost 0.00).
  6. **Post-hoc results are labelled post-hoc:** the no-LLM controllers vs NB2 / NB3 were not in the pre-registration
     (only the full model was).
  7. **Two measures, kept apart:**
     - the pre-registered answers-lost measure decides the claims;
     - the rough Phase 4 measure is ours, used only for the side-by-side with the paper's 75k–350k (which is about NB2 / NB3), and
       labelled as ours.
     The 95% stopwatch has two kinds (from the dip / from the drift); the paper picks one (as for MIND).
     - **The side-by-side result (the professor's reason for the Forest run):**
       - our NB2/NB3 recover in 167k–349k, inside the paper's 75k–350k;
       - the two boost-every-alarm rules take 160k–236k, inside it at all three drifts;
       - the full model takes 216k / 397k / not back, so it is outside the range at d2 and d3. Say this plainly.
  8. **Headline wording, honest to the pre-registration:**
     - "The full model beats NB1 and LinUCB on Forest drift; it does not beat NB2 or NB3 after the first drift, and it is below
       NB2 in normal times (−0.20 ± 0.16 points)."
     - "The LLM does not help on Forest (matched vs recheck; worse, marginally, vs boosting on every sensitive alarm; better vs the
       strict rule only through stationary accuracy, marginally, and only because it never boosted on calm data)."
     - "Forgetting alone fixes NB1's stall at drifts 2–3, not 1."
     - **Against the primary question:** on Forest the "adapt faster" half is met, the "without losing answers in normal times"
       half is **not**. Every forgetting version is clearly below plain NB1 on stationary Forest (−1.14 to −2.72 points whole
       run; −1.92 to −5.28 on the paper's last-100k metric). The
       paper must say so plainly and must not carry MIND's "costs nothing" over to Forest. The full model's whole cost comes from
       the slow fade (controller cost vs the slow fade: 0.00).
  9. **Limitation (from the results, not fixed):** the LLM's first look comes ≈ 40 steps after a drift, when its 3k window is
     almost all pre-drift data. 17 of 40 first looks said "no change"; 15 of those drifts got no boost at all. Changing this would be a new
     version fitted on these results, so it is left for future work and as input to the "LLM with category check" plan. (decided Nov 23, user)
  10. **Cross-dataset reading** (corrected after the audit; the first version said "react at once on Forest, wait on MIND", which
      the MIND numbers don't support):
      - The controllers trade the same way on both datasets. Boosting on every alarm loses the fewest answers after a real change
        (Forest ≈ 19k per drift; MIND 2,123–2,337 clicks per shift vs the LLM's 2,604) and costs the most in normal times.
        Waiting and rechecking sits in between.
      - What differs is the size of the costs:
        - a missed drift costs up to ≈ 185k answers on Forest, against a few thousand clicks on MIND;
        - forgetting itself costs ≈ 0 on MIND but 1.1–2.7 points on Forest;
        - Forest also has ≈ 10 false alarms per calm run, so it is not that real alarms dominate.
      - The paper should present this as the main lesson of running both datasets, not as a contradiction.
  11. **The primary question was worded two ways** (README "without sacrificing cumulative reward" vs CLAUDE.md / this log
      "without losing clicks [in normal times]"). **Decided Nov 23 (user): gain + cost + break-even**, next entry.
- ⚖️ *(Nov 23, user decision, after weighing both wordings)* **How the paper states and judges the primary question.**
  - **Goal:** NeuralBandit++ should adapt faster after concept drift than the original NeuralBandit. Every method is reported on
    two numbers:
    1. **the gain:** correct answers / clicks lost after each drift, vs the same method's no-drift twin (Phase 5d measure);
    2. **the cost:** accuracy / click rate on a stream with no drift (Forest E1 stationary run, MIND E3 real week) vs plain NB1.
       The cost is paid on every step; the gain only when a drift happens.
  - **Plus one break-even line** tying them together: how often drifts must happen for the method to come out ahead.
    - Simple model: net per run = Σ (gain per drift) − (cost per run).
    - It reproduces the measured drift-run totals exactly. Forest, full model vs NB1: −25.6k + 14.9k + 62.5k + 102.4k + 46.5k =
      +200.7k answers = +8.92 points over 2.25M steps (measured +8.92 ± 3.89).
  - **Why this and not one wording** (discussed with the user):
    - "Cumulative reward" on the drift run is the net effect, and it is close to the base paper's own measure (cumulative regret).
      But it depends on how often we plant drifts (every 500k steps is our choice), and it is ambiguous about which stream.
    - "No loss in normal times" separates benefit from cost and doesn't depend on the drift schedule. But on its own it is strict:
      any always-on forgetting fails it a little, which would make a method that is useful under drift read as a failure.
    - Gain + cost + break-even keeps both, and states the Forest result honestly without calling it a plain failure.
  - **The numbers** (10 seeds, seed-paired; Forest from `forest_full_e2_paired.csv` and the raw stationary runs, MIND from
    `phase5c/6b2/6d_mind_e3` and `phase6e_mind_e4_recovery.csv`):

    | Comparison | Cost per no-drift run | Gain per drift (d1 / d2 / d3) | Break-even |
    |---|---|---|---|
    | Forest, full model vs NB1 | −25.6k ± 3.0k answers per 2.25M steps (−1.14 points) | 14.9k / 62.5k / 102.4k | ≈ 1 drift per 5.3M steps at the d1–3 average (59.9k); ≈ 1 per 1.3M if every drift were like d1 (NB1 not yet stalled). Our runs have 4 per 2.25M |
    | Forest, full model vs NB2 | −4.5k ± 3.6k (−0.20 points) | 7.7k / −1.3k / −3.1k (only d1 clear; d4 9.7k) | about a wash: +8.5k net over our 4 drifts = +0.38 ± 1.81 points, not clear |
    | Forest, slow fade vs NB1 | −25.6k ± 3.0k (identical to the full model: neither boosts on calm data) | 3.9k / 57.2k / 87.9k | ≈ 1 drift per 4.4M steps at the d1–3 average (49.7k) |
    | MIND, full model vs NB1 | −1,908 ± 669 clicks per real week (≈ 2.04M steps, −0.093 points) | 2,452 per shift on average (NB1 5,056 vs 2,604) | ≈ 0.8 shifts per week |
    | MIND, slow fade vs NB1 | −185 ± 398 (not clear) | 1,884 per shift (5,056 vs 3,172) | ≈ 0.1 shifts per week |
    | MIND, full model vs NB2 | **+5,378 ± 1,233** (better in normal times too) | 2,616 per shift (5,220 vs 2,604) | none needed: better on both |

  - **Caveats to state with it:**
    - The break-even assumes future drifts are like ours: total class relabellings on Forest, planted relabellings on MIND. Real
      drifts may be smaller, so it is an illustration, not a forecast.
    - Gains are 10-seed means; the d2–d3 gains vs NB1 on Forest have wide error bars (± 45k).
    - The model is linear (it adds per-drift gains and a constant cost). It fits our runs exactly, by construction of the measures.
  - **Paper wording (suggested):** "NeuralBandit++ adapts faster than NB1 after every drift. Its forgetting has a cost when
    nothing changes: ≈ 0.1 points on MIND and 1.1 points on Forest Cover. On our streams it comes out ahead of NB1 if a drift
    like ours happens at least about once a week on MIND, or once every 1.3M–5.3M steps on Forest Cover. Against NB2 it is ahead
    on MIND in both respects and about even on Forest Cover."
- ⚖️ *(Nov 23, user, after the Forest results and the audit)* **Three follow-ups settled.**
  1. **Fading on NB2: future work**, not run. Reason: time (Nov 29 target); stated in the paper as future work.
  2. **Boost-size follow-up on Forest: skipped.** Boost size was never what limited the results; timing and whether to boost
     were (§8 Forest RESULTS). Every Forest boost stays 1/20k × 20k, as on MIND.
  3. **The LLM's too-early first look: a design input for the "LLM with category check" plan**, not a fix to the Forest runs.
     - Forest's results stay as run.
     - The next plan should consider looking later or always rechecking the first look. Any such change is a new version, run on
       fresh seeds and disclosed (it was seen on these results, so it cannot be tuned on them).
     - In the Forest paper text it is a limitation (checklist item 9).
- ⚖️ *(Nov 23, after the audit)* **Current deviations from the approved abstract (Oct 5), to state in the paper.** This replaces
  the Nov 18 list (which still describes adaptive exploration and the window). Abstract text read from the PDF.
  1. **Base learner:** NeuralUCB → NB1 (Nov 18, instructor-approved; 6a closed, NeuralUCB is the method tried and replaced).
  2. **Exploration stays fixed (γ = 0.005).**
     - The abstract's first stated limitation, "the fixed exploration rate", is **not addressed by the final model**. Its LLM
       agents were also meant to "adjust exploration settings".
     - Adaptive γ was tested twice and not adopted: the 6c γ check (more exploration only costs clicks) and the 6e ablation
       `NB1-LLM_Explore` (no gain, clearly worse at shift 2). The reason: under Eq. 1 exploration plays never train NB1.
     - The paper should say so plainly, and note that the base paper itself presents a constant γ as a choice for
       non-stationary data (p. 3).
  3. **No regret guarantee:** the near-√T guarantee came with NeuralUCB and is not claimed.
  4. **Sliding-window memory → gradual forgetting** (fade toward the initial weights, L2 Init; Nov 18). The window was built,
     tested (6b) and rejected.
  5. **The LLM workflow → one structured LLM call per alarm look**, with two roles: label the change, and pick a fade boost or a
     recheck. It is triggered by a Page-Hinkley alarm, which is a component the abstract does not mention. There are no separate
     task-specific agents and no exploration role.
  6. **Ablations as run:** −controller, LLM → rules (two kinds), −detector (new), −adaptive exploration (was "−UCB"), −forgetting
     (was "−sliding window"); MIND only.
  7. **Datasets:** the abstract evaluates on MIND only; the full model also ran on Forest Cover E1/E2 (the base paper's own
     drift), professor-approved Nov 20.
  8. **Metrics:** the abstract names cumulative reward, dynamic regret and adaptation time. The deciding measure is clicks /
     correct answers lost per drift window (Phase 5d), with adaptation time and normal-time accuracy reported. See checklist
     item 11 for the two wordings of the goal.
- ⚖️ *(Nov 19, after 6e, user; corrects the entry below; superseded by the Nov 20 order above)* **New order:** first update the professor (MIND work and all ablations
  done), offer the full model on Forest Cover (E1/E2) rather than run it unasked, and propose the improved LLM ("v2": a deliberate
  "check other categories" step). Forest Cover runs only if the professor wants them; otherwise the weekend goes to 6f and writing.
- ⚖️ *(Nov 19, after 6d, user; superseded by the Nov 20 order above)* **Order of the remaining work:** 6e ablations first. Then the full model on Forest Cover (E1/E2)
  over the weekend after 6e: our own Nov 13 scope promise, and the direct link to the base paper's 75k–350k recovery times. Then ask
  the professor whether Forest is needed, whether an improved LLM ("v2") is worth adding, and how to handle the exploration
  ablations. The improved LLM comes after the professor's answer.
- ⚖️ *(Nov 19, Phase 6e plan approved; `paper/plans/phase-6e.md` rev. 2, prompts v2)* **The two exploration ablations, tested
  for real** (user chose this over reframing).
  - **New versions:**
    - **Full model + exploration:** the LLM controller may also set "explore more" (γ 0.005 → 0.2) for as long as its chosen
      action lasts.
    - **Exploration only, no forgetting:** no fade at all; the LLM can explore more for 10k/20k/50k steps or recheck.
  - **Controls:** while exploring, NB1's learning-step weight is held at its normal value (otherwise 1/P would grow 21% at γ 0.2:
    measured 8.4 available arms per step on MIND-large). Every exploration period pauses the alarm. The new versions see an
    `explored_share` field. 10 seeds; λ 90.9 unchanged; the final model stays the 6d LLM controller.
  - **Claims (to be logged verbatim before the runs):** a component "contributes" if, without it, clearly more clicks are lost
    at ≥ 1 shift or the real week has clearly fewer clicks, and nothing is clearly better. Forgetting headline = full model +
    exploration vs exploration only. Expected in advance: the no-forgetting version loses (exploration never trains NB1).
  - **The 6d claim's "better of the three rules":** reported against each rule; the headline is against the wait-and-recheck rule
    (same setup minus the LLM's judgement). A clarification made after the 6d results; disclosed.
- ⚖️ *(Nov 16, Phase 5c Q3)* If NB3's lock-on reappeared on MIND it would be reported, not fixed (the
  baseline is NB3 as published) — it did reappear (69%).
- ⚖️ *(Nov 16, Phase 5 Q17)* Because regret = steps − reward on MIND, the **independent** MIND evidence of
  adaptation is adaptation time (E4) and reward around drifts (E3). (↪ *Superseded by Phase 5d R2: clicks lost per shift
  decides. The three Nov 16 / Nov 19 entries at the end of §5 are out of date order.*)

## 6. Results

> **Where to find the Phase 6 results.** The detailed Phase 6 result entries (tables, per-shift numbers, verdicts) are in
> **§8 Engineering notes**, not here. Search this file for:
> - "Phase 6b results" (sliding window), "Phase 6b part 2 results" (gradual forgetting);
> - "Phase 6c results" (rule-based controller), "Phase 6d step 9" (LLM controller + wait-and-recheck rule),
>   "Phase 6d step 10" (LLM on a schedule), "Phase 6e results" (exploration ablations + component table).
> - "Forest Cover full model RESULTS" (Nov 23: the full model and its controllers on Forest E1/E2, claim verdicts).
> This section holds the Phase 1–5 results and the plain-language summary just below.

- 📝 *(Nov 19, after 6e; plain-language summary for the paper and the presentation, written for the user)*
  - **What the paper tries to solve.** A news recommender learns what users like, but tastes change, sometimes suddenly. The
    original method (NeuralBandit, 2014) is slow to notice: after a big change it keeps recommending the old favourites for a long
    time and loses clicks. Goal: make it adapt faster after a change, without losing clicks in normal times.
  - **What we built.** Three layers on top of the original method:
    1. slow forgetting (it always forgets old habits a little, so it can't get stuck on the past);
    2. an alarm that goes off when its predictions suddenly start going wrong;
    3. a decision-maker that decides whether to forget much faster for a while when the alarm goes off (an LLM, or simple fixed
       rules).
  - **Findings in plain terms — MIND** (written Nov 19 from MIND-large; qualified Nov 23 after the Forest runs; Forest below).
    1. **On MIND, forgetting is what makes it adapt.** Slow forgetting alone already recovers much faster than the original method
       and costs almost nothing in normal times (−0.009 points). Take forgetting away (the no-forgetting ablation, MIND only) and
       recovery gets far worse.
    2. **Most alarms are false alarms.** Normal news events set the alarm off all the time; reacting to them throws away good
       knowledge and costs clicks. (True by count on Forest too: ≈ 10 false alarms per calm run.)
    3. **There's a trade-off, and no version wins everything** (MIND):
       - react immediately to every alarm (simple rule): fewest clicks lost after real changes, but loses clicks in normal times
         because of the false alarms;
       - only slow forgetting: best in normal times, slowest at handling real changes;
       - wait a moment and check again before reacting (the LLM, or a simple rule): in between. It skips most false alarms and
         still reacts to real changes, a bit later.
    4. **On MIND, the LLM didn't clearly beat a simple rule on the first 10 seeds; on 10 fresh seeds it did, by a little.** It ended
       up doing "wait and check again", which a few lines of code do almost as well. *(Updated Nov 23, Phase 6g: on fresh seeds 10–19
       the same LLM kept ≈ 760 more clicks per normal week and lost ≈ 330 fewer at the third shift than the rule, by skipping more
       false alarms; seeds 0–9 pointed the same way but within noise. A small advantage, see §8 "Phase 6g MIND-large RESULTS".)* It couldn't tell a news spike from a real change: the recommender only shows a few news categories at a time, so
       the LLM can't see whether everything changed or just one topic.
    5. **The alarm matters, because of timing** (MIND; the −detector ablation was not run on Forest). Without it, an LLM checking
       at fixed times mostly looked during calm moments and rarely acted.
    6. **More exploring doesn't help** (MIND; not run on Forest). Showing more random categories never teaches this recommender
       anything, so it only costs clicks; it can't replace forgetting.
  - **One-line takeaway, MIND.** Gradual forgetting is the key to adapting after a change; an alarm plus "wait and check before
    acting" speeds recovery further at a small cost; and an LLM making that call does at most a little better than a simple rule (tied on the first 10 seeds, slightly ahead on 10
    fresh seeds, by skipping more false alarms), because it can't see enough to tell a passing news spike from a real change.
  - **The LLM with category check (Phase 6g, MIND, fresh seeds 10–19; added Nov 23).** We let the LLM order a short burst of random
    showings so it could see ≈ 10 categories instead of ≈ 5 before deciding.
    1. It used the check on a third of its looks, and it helped it **recognise real shifts** (it called the third shift "lasting"
       in 10 of 10 seeds, vs 7 for the original LLM). It had the largest gain per shift of any version.
    2. It did **not** get better at ignoring false alarms (it still acted on ≈ 20% of them), and each check costs ≈ 130 clicks. False
       alarms are most of the alarms, so overall it was **worse than the original LLM in normal weeks** (≈ 680 clicks per week) and
       not clearly better at shifts.
    3. Waiting 3,000 steps before the LLM's first look made it cheaper in normal weeks but slower at the second shift (a trade).
    4. Re-running the original LLM on the fresh seeds showed it **slightly but clearly ahead of the simple wait-and-recheck rule**
       (tied on the first seeds; see point 4 above).
    - Takeaway: more information made the LLM better at spotting real changes, not at ignoring false ones; on MIND the cost of
      looking outweighs the benefit.
  - **The same two ideas on Forest (Phase 6g, fresh seeds 10–19; added Nov 24).** Here the original LLM's problem was looking too
    soon after a drift and saying "no change" (14 of 40 drifts on these seeds).
    1. Looking 3,000 steps later **fixed that**: "no change" at 0 of 40 drifts, and no drift cost it more than ≈ 63k answers (the
       original LLM had one 163k loss, the simple rule two ≈ 173k losses). It lost the fewest answers per drift on average.
    2. The LLM used the check only where it mattered: at 30 of 40 drifts and never on calm data, so it cost nothing in calm runs.
       It did not beat simply looking later.
    3. On calm data every version with forgetting scored exactly the same, so the LLM adds no cost there.
    4. But the pre-registered paired tests show **no clear effect** for any of the four claims: with 10 seeds, one or two very bad
       drifts dominate the averages. The fewer-catastrophes result is descriptive.
    - Takeaway: looking later is the right fix for Forest's too-early decisions; the extra check adds little there.
  - **Forest Cover, the base paper's own experiment (added Nov 23, corrected after the audit the same day; details in §8 "Forest Cover full model
    RESULTS").** The classifier's correct answers are rotated permanently every 500k steps.
    1. **Faster adaptation than NB1: yes.** After each change the full model loses 2–3× fewer correct answers than plain NB1 at
       drifts 2–3 and far fewer than LinUCB. Against NB2/NB3 it is clearly better at drift 1 (and than NB2 at drift 4) but ties
       them at drifts 2–3.
    2. **"Without losing answers in normal times": NOT met on Forest.** Every forgetting version is clearly worse than plain NB1
       when nothing changes:
       - whole-run accuracy: the slow fade, the LLM and wait-and-recheck −1.14 points (78.05% vs 79.19%); boost-every-alarm
         −1.48 (strict) and −2.72 (sensitive);
       - on the paper's own metric (last 100k steps) the cost is larger, because NB1 keeps improving all run and forgetting slows
         that down: −1.92 (slow fade, LLM, recheck; 80.06% vs 81.97%), −2.40 (strict), −5.28 (sensitive).
       The full model is also clearly below NB2 in normal times (−0.20 ± 0.16 whole run; −0.75 ± 0.38 last 100k). So on Forest
       NB2 is at least as good as the full model: about level after drifts 2–3 and better in normal times. MIND's "costs nothing"
       does **not** carry over.
    3. **The same trade-off as on MIND, with bigger stakes.** Boosting on every sensitive alarm loses the fewest answers (≈ 19k
       per drift vs NB1's 38k–153k) and is the only version that beats NB2 and NB3 at every drift (post-hoc). It also costs the most
       in normal times (−2.72 whole run, −5.28 last 100k): its false alarms are rare but not cheap.
    4. **The LLM doesn't help here either, for a different reason than on MIND.** Its first look comes ~40 steps after the change,
       before its 3k-step window shows anything. On 17 of 40 drifts it said "no change" instead of "check again"; 15 of those drifts
       got no boost at all.
    - **Takeaway across both datasets:**
      - Forgetting is what makes adaptation possible.
      - On both datasets the controllers trade the same way: reacting to every alarm loses the fewest answers after a real change
        and costs the most in normal times; waiting and rechecking sits in between.
      - What differs is the size of the two costs:
        - a missed Forest drift costs up to ≈ 185k answers (a few thousand clicks on MIND);
        - forgetting itself costs ≈ 0 on MIND but 1.1–2.7 points (whole run; 1.9–5.3 last 100k) on Forest.
      - Stated as the paper will state it (user decision Nov 23: gain + cost + break-even, §5): on MIND the full model pays off vs NB1
    at ≈ 0.8 planted shifts per week and beats NB2 on both counts; on Forest it pays off vs NB1 at ≈ 1 drift per 1.3M–5.3M steps
    and is about even with NB2.
  - **Which version is best at what** (MIND-large, 10 seeds):
    - fewest clicks lost after a real change, among the controllers (all built on the slow fade): the rule that boosts on every alarm (less sensitive alarm, 2,123 per shift on average).
      ⚠️ Caveat for the paper: its alarm never detected shifts 1 and 2; its gains there came from boosts at natural news events
      that happened to fall near the shifts (see the Nov 19 correction under "Phase 6c results" in §8). Only shift 3 was detected;
    - fastest recovery at the third shift, among the controllers: the same rule with the sensitive alarm (28.7k steps from the start of the dip; 31.0k from
      the shift);
    - most clicks in normal times while still beating NB1 at shifts: slow fading alone (45.965%, essentially plain NB1's 45.974%);
    - best balance among the controllers: the LLM controller, tied with the wait-and-recheck rule (−0.08 to −0.09 points in normal times vs the slow fade, ≈ −0.1 vs plain NB1,
      ≈ 2.6–2.7k clicks lost per shift);
    - worst: exploration only, no forgetting (≈ 7.0k clicks lost per shift: 6,214 / 7,168 / 7,555; worse than plain NB1's 5,056).
    - ⚠️ Correction (Nov 20, checked against `results/phase6e_mind_e4_recovery.csv`): an earlier version of this list said
      "6.3k" and "45.97%"; both were wrong.
  - **Two kinds of recovery time** (both from `make_recovery.py`, same runs): "duration" = steps from the start of the dip until
    back to normal (e.g. plain NB1 10.7k / 45.4k / 113k); "since shift" = steps from the planted shift (13.8k / 46.5k / 114.2k).
    Phase 5d quoted the second kind ("14k → 47k → 114k"); from Phase 6b on the log quotes the first. The paper must pick one
    and say which. Forest adds a third measure, the rough Phase 4 measure (§8 Forest RESULTS), used only for the side-by-side
    with the paper's 75k–350k.
  - **Which version is best at what — Forest Cover** (10 seeds; §8 Forest RESULTS):
    - fewest answers lost after a drift: boost on every sensitive alarm (18.7k / 19.5k / 19.1k), at the largest normal-time
      cost (−2.72 points vs NB1 whole run);
    - most correct answers in normal times: plain NB1 (79.19%); among the forgetting versions, the slow fade, wait-and-recheck and
      the LLM tie (78.05%; the last two never boosted on calm data);
    - paper-style recovery inside the paper's 75k–350k at every drift: only the two boost-every-alarm rules (and NB2/NB3); the
      full model takes 216k / 397k / not back;
    - worst after drifts: LinUCB (163k–201k answers lost per drift), then plain NB1 at drifts 2–3.

- 📊 *(Nov 15)* **NB1 tuning** (Eq. 1 as printed; stationary, 500k steps, tuning seeds 100–102;
  `results/phase3_tune_nb1_summary.csv`). Last-100k accuracy, mean over 3 seeds:

  | C \ λ | 0.01 | 0.1 | 1 |
  |---|---|---|---|
  | 1 | 58.2% (± 8.6) | 60.0% (± 9.6) | 60.8% (± 10.6) |
  | 5 | 69.0% | 72.4% | 73.8% |
  | 25 | 69.6% | 73.6% | 77.0% |
  | 50 | 69.8% | 74.0% | 77.5% |
  | 100 | 70.2% | 74.1% | **77.5%** |

  ⚖️ C = 100, λ = 1 chosen (best mean, per D5; C = 50, λ = 1 within 0.1 points). 🔍 Clear pattern:
  **larger λ is always better** (the paper's largest grid value wins every row), and accuracy rises
  with C up to ~25–50 then flattens. C = 1 is unstable across seeds (± 9–11 points). Even at 500k
  steps NB1 is already ~5.6 points above tuned LinUCB (71.9%) and above the paper's NB2 (76%).
  Compute: 45 runs × 500k in 8 min on 8 cores.
- 📊 *(Nov 15)* **NB1 main runs** (Eq. 1 as printed, C = 100, λ = 1, γ = 0.005; 2.25M steps, seeds 0–9;
  `results/phase3_*_summary.csv`, Figure 1). Last-100k accuracy, mean ± std:

  | | Stationary | Drift | Final cum. regret (stat. / drift) |
  |---|---|---|---|
  | Random | 14.3% | 14.3% | 1.771M / 1.771M |
  | LinUCB | 71.9% ± 0.1 | 27.7% ± 10.6 | 0.475M / 1.157M |
  | **NB1** | **82.0% ± 0.2** | 54.0% ± 21.5 | **0.311M / 0.689M** |

  ✅ NB1 passes D7 (finite weights in all runs, far above 48.8%, far below Random's regret) and
  **beats LinUCB on cumulative regret in both panels** (−35% stationary, −40% drift) — the
  instructor's criterion, already met by NB1 alone.
- 🔍 *(Nov 15)* **NB1 vs. the paper:** our NB1 (82.0%) is above the paper's best number (NB2 76%);
  the paper reports no NB1 number. Possible reasons: tuning NB1 on its own (the paper's NB2 must pick
  among 15 models online, which costs learning time), the update reading, or details the paper
  leaves out. ❓ Worth a careful sentence; don't claim "we beat the paper" — different protocol.
- 📊 *(Nov 15)* **NB1 under drift gets worse with every drift.** Regret per 500k segment: 91k (before)
  → 109k → 173k → 211k after the 1st/2nd/3rd drift (LinUCB: 106k → 307k → 294k → 268k). NB1 recovers
  much better than LinUCB at first but degrades with each drift, and seeds diverge (± 21.5 points at
  the end). Fits the paper's gap (fixed γ; networks don't "unlearn") and motivates our proposal.
  Hypothesis to check later: under Eq. 1 the networks only learn from greedy plays, so after a drift a
  network that is no longer greedy never gets corrected unless exploration makes it greedy again.
  (↪ *Consistent with 6c/6e: raising γ never helps NB1, because exploration plays never train it.*)

- 📊 *(Nov 15)* **LinUCB α tuning** (stationary, 500k steps, tuning seeds 100–102; `results/phase2_tune_alpha_summary.csv`):
  last-100k accuracy (mean ± std over 3 seeds):

  | α | 0.01 | 0.05 | 0.1 | 0.25 | 0.5 | 1 | 2 |
  |---|---|---|---|---|---|---|---|
  | acc | 71.80 ± 0.14 | 71.81 ± 0.20 | **71.88 ± 0.07** | 71.83 ± 0.15 | 71.87 ± 0.06 | 71.81 ± 0.12 | 71.74 ± 0.06 |

  🔍 LinUCB is **almost insensitive to α** on Forest Cover: all values within 0.15 points, inside seed
  noise. No inverted U as in Li et al.'s Fig. 2. ⚖️ α = 0.1 chosen (best mean, per D2). Even untuned,
  LinUCB already lands at ~71.8% — right at the paper's 72%. Likely reason (to discuss): with
  binary one-hot features and 7 fixed arms, the ridge estimate converges quickly and exploration
  bonuses shrink fast, so the exploration scale matters little after the first few thousand steps.
- 📊 *(Nov 15)* **Phase 2 main runs** (2.25M steps, seeds 0–9, LinUCB α = 0.1; `results/phase2_*_summary.csv`,
  `results/figures/figure1.png`). Last-100k accuracy, mean ± std over 10 seeds:

  | | Stationary | Drift (every 500k) | Paper (stationary) |
  |---|---|---|---|
  | Random | 14.25% ± 0.12 | 14.28% ± 0.08 | — (1/7 = 14.3%) |
  | LinUCB | **71.94% ± 0.14** | 27.69% ± 10.64 | 72% |

  ✅ LinUCB reproduces the paper's 72% (inside the ±3-point target). Final cumulative regret at 2.25M
  (mean): Random 1.771M (stationary) / 1.771M (drift); LinUCB 0.475M / 1.157M.
- 📊 *(Nov 15)* **Drift hurts LinUCB, as the paper says.** LinUCB regret per 500k-step segment:
  106k (before drift) → 307k → 294k → 268k after the 1st/2nd/3rd drifts — ~3× steeper and it never
  recovers to the pre-drift rate (it never forgets old data). Random is flat at ~394k per segment.
  Its drift accuracy also varies a lot across seeds (± 10.6 points). This is exactly the gap our
  proposal targets.
- 🔍 *(Nov 15)* Rough comparison with Figure 1 (read by eye): Random's line matches (~1.8M at 2.25M).
  Our stationary LinUCB (~0.48M) is close to or slightly below the paper's LinUCB line (~0.5M). Our
  drift LinUCB (~1.16M at 2.25M) looks lower than the paper's (~1.4M+ near the end of its axis) —
  same qualitative behaviour, less severe. Possible reasons: different α (unreported in the paper),
  bias/normalisation choices, or how exactly classes were swapped. ❓ Worth a sentence in the paper;
  not blocking.
- 📊 *(Nov 15)* **Phase 4 main runs: NB2 and NB3** (committee of 15 models, C ∈ {1,5,25,50,100} ×
  λ ∈ {0.01,0.1,1}, γ = 0.005, γ_model = 0.1; 2.25M steps, seeds 0–9; `results/phase4_*_summary.csv`,
  `results/figures/figure1.png`). Mean ± std over 10 seeds:

  | | Last-100k acc. (stat.) | Last-100k acc. (drift) | Final cum. regret (stat. / drift) | Paper (stat.) |
  |---|---|---|---|---|
  | Random | 14.3% | 14.3% | 1.771M / 1.771M | — |
  | LinUCB | 71.9% ± 0.1 | 27.7% ± 10.6 | 0.475M / 1.157M | 72% |
  | NB1 | 82.0% ± 0.2 | 54.0% ± 21.5 | 0.311M / 0.689M | — |
  | **NB2** | **80.8% ± 0.6** | **69.3% ± 0.9** | **0.332M ± 0.005 / 0.497M ± 0.022** | 76% |
  | NB3 | 72.5% ± 1.4 | 64.4% ± 1.7 | 0.525M ± 0.013 / 0.696M ± 0.023 | 73% |

  ✅ **Instructor check (D4) passes:** NB2's regret is below LinUCB's in both panels: −30% stationary
  (0.332M vs. 0.475M) and −57% drift (0.497M vs. 1.157M). NB2 is below LinUCB in every seed (worst
  seed 0.340M / 0.532M). No NaN/inf in any run (D7).
  🔍 NB2 is above the paper's 76% (80.8%); NB3 is near the paper's 73% (72.5%), and its last-100k
  accuracy ties LinUCB's (72.5% vs. 71.9%), but its regret is 11% higher because it learns slower
  early on (regret per 500k: NB3 134k vs. LinUCB 106k in the first segment). This fits the paper's
  ordering NB2 > NB3 ≈ LinUCB.
- 📊 *(Nov 15)* **The committee vs. a single tuned NB1.** Stationary: NB2 is slightly worse than our
  tuned NB1 (80.8% vs. 82.0%; 0.332M vs. 0.311M regret), because EXP3 spends time on weak models
  before it finds the good ones. **Drift: NB2 is much better than NB1** (0.497M vs. 0.689M regret;
  69.3% ± 0.9 vs. 54.0% ± 21.5 at the end). NB1 gets worse with each drift and seeds diverge; NB2's
  regret per 500k segment stays flat after drifts (95k → 106k → 114k → 111k; NB1: 91k → 109k → 173k →
  211k). The committee is what makes the method robust to drift, and the seed spread drops 20×.
  ❓ Paper sentence: the paper never reports NB1, so "NB2 < tuned NB1 on stationary data" is our finding.
- 📊 *(Nov 15)* **Which models EXP3 picks (final probabilities, argmax per seed).** Model index = 3·(C
  position) + λ position.
  - NB2 stationary: C = 100, λ = 1 in 6 seeds and C = 50, λ = 1 in 4. This agrees with NB1's tuning
    (largest λ, large C).
  - NB2 drift: C = 50, λ = 1 in 7 seeds; C = 25, λ = 1 in 2; C = 100, λ = 1 in 1. Still always λ = 1.
  - NB3 stationary: the EXP3s for actions 0, 1 (1 = the 48.8% majority class) and 2 end on model 0
    (C = 1, λ = 0.01, the weakest model) in 10/10, 9/10 and 10/10 seeds; the EXP3 for action 5 also
    does in 9/10. Action 6 picks larger models (C = 25–100); actions 3–4 vary. **The toy lock-on (D3
    limitation) shows up on real data in every seed.** Likely reason (inference): under D3 only the
    played action's EXP3 is rewarded, and a weak model that scores high on common classes gets played
    and rewarded often, so its weight keeps growing.
  - NB3 drift: less lock-on on actions 1–2 (they move to C = 5 models), but actions 0 and 5 still end
    on model 0 in 9/10 and 10/10 seeds.
- 📊 *(Nov 15)* **Drift recovery (paper p. 7: "between 75.000 and 350.000 in the worst case").** Our
  rough measure: steps until the 10k-step moving average of accuracy (mean over seeds) gets back
  within 2 points of the 100k steps before the drift. NB2: ~249k, ~294k and ~166k after the 1st/2nd/3rd
  drift; NB3: ~349k, ~240k, ~169k. The 4th drift (at 2M) has only 250k steps left, and neither gets
  back in that time. Both are inside the paper's 75k–350k range. By eye, Figure 1's drift panel shows
  the same: NB2's slope goes back to its pre-drift slope within a few hundred thousand steps.
  ⚠️ The paper gives no criterion; this measure is ours.
- 📊 *(Nov 16)* **MIND results so far** — full tables and findings are in §4 under "MIND"; summary here:
  - **Sanity / tuning on MIND-small** (Phase 5b, 5c): LinUCB best α = 0.5 (43.7% clicks); NB1 best
    C = 1, λ = 1 (44.6%); popularity 36.0%; Random 19.9% = analytic.
  - **E3 on MIND-large, baselines** (Phase 5c, 10 seeds): NB1 46.0% > NB2 45.6% > LinUCB 44.7% > NB3
    43.6% > popularity 37.2% > Random 20.4%. Figures: `mind_e3_regret.png`, `mind_e3_daily.png`,
    `mind_daily_categories.png` (day starts ≈ 151k, 316k, 679k, 1.05M, 1.41M, 1.74M steps). Key findings: NB beats LinUCB on MIND too; NB2's EXP3 prefers mid-size
    networks (C = 25) on long runs (MIND not purely linear, modest gain); NB3 locks onto the weakest model
    (69%); the fixed popularity rule decays 41% → 31% across the week (natural drift).
  - **E4 (planted shifts):** Phase 5d, results below. **New method:** Phase 6.
- 📊 *(Nov 17, Phase 5d)* **E4 on MIND-large, baselines** (10 seeds, shifts at 300k / 1M / 1.5M, each a cyclic
  relabelling of the 16 category arms; measured against the same seed's E3 run; plan `phase-5d.md`).
  Outputs: `results/phase5d_mind_e4_{recovery,verdicts,table}.csv`, `figures/mind_e4_{recovery,regret}.png`.
  - **Done-checks all pass:** E4 = E3 bit-for-bit for the first 300,000 steps in all 60 (algorithm × seed)
    pairs; all 60 runs complete and finite; Random never dips (worst 2%, adaptation time 0 at every shift);
    every learner dips below 95% after shift 1 (worst loss LinUCB 27%, NB3 22%, NB2 12%, NB1 10%).
  - **Overall E4 click rate:** NB1 45.2% > NB2 44.8% > LinUCB 42.1% ≈ NB3 42.0% > Popularity 23.9% > Random
    20.4% (E3: 46.0 / 45.6 / 44.7 / 43.6 / 37.2 / 20.4). The shifts cost NB1/NB2 under 1 point, LinUCB 2.6,
    NB3 1.6; same ranking as E3 except LinUCB falls to NB3's level.
  - **Clicks lost per shift** (500k-step window, mean ± std over seeds — the pre-registered deciding number):

    | | Shift 1 (300k) | Shift 2 (1M) | Shift 3 (1.5M) |
    |---|---|---|---|
    | NB1 | 3,443 ± 659 | **5,544 ± 221** | **6,180 ± 253** |
    | NB2 | 3,129 ± 655 | 6,017 ± 770 | 6,515 ± 686 |
    | NB3 | 3,186 ± 2,051 | 14,238 ± 2,468 | 13,894 ± 2,521 |
    | LinUCB | −2,546 ± 1,011 ⚠️ | 24,288 ± 795 | 29,487 ± 713 |
    | Popularity | 79,987 | 86,950 | 67,499 |
    | Random | −109 | −99 | −53 |

    ⚠️ LinUCB's negative number at shift 1 is the 500k "tv" spike (see §7), not robustness.
  - **Adaptation time** (R10 stopwatch on the 10-seed mean curves; steps from the shift until back ≥ 95% of
    E3 for 10k straight steps): NB1 14k → 47k → 114k; NB2 18k → 51k → 116k; NB3 23k → 178k → 127k;
    LinUCB 20k → 219k → 236k. **Every learner recovers from every shift** (unlike Forest Cover E2).
  - **Verdicts (pre-registered rule):** shifts 2 and 3 — NB1 and NB2 adapt better than LinUCB and NB3, NB3
    better than LinUCB, NB1 vs NB2 no clear difference. Shift 1 — NB1/NB2/NB3 mutually no clear difference;
    vs LinUCB the rule says "LinUCB trades performance for robustness" (vs NB1, NB2) and "LinUCB better" (vs
    NB3), but this is driven by the 500k spike (§7) — report with that caveat.
  - **Main findings for the paper:** (1) the NB committee/MLPs lose 4–5× fewer clicks than LinUCB after a
    shift once the run is long (shifts 2–3); (2) **adaptation gets slower with every shift for NB1, NB2 and
    LinUCB** (NB1 14k → 114k; NB3 is slowest at shift 2: 23k → 178k → 127k) — consistent with learners that lose plasticity as they accumulate data
    (LinUCB's A matrix only grows; the MLPs never forget). ⚠️ Inference: later shifts also fall on
    different days with lower click rates, so this design can't separate plasticity from timing. This is the
    gap the proposal's sliding window targets — Phase 6 should test whether it flattens this trend
    (↪ *the window was rejected for gradual forgetting; the slow fade flattens it: 13.8k / 17.6k / 44.2k steps since the shift
    vs NB1's 13.8k / 46.5k / 114.2k, still rising*);
    (3) NB3 is the least stable NB variant (seed std 3–4× NB2's, and up to 11× NB1's), matching its lock-on (§6, Phase 4).
  - **vs the paper's "between 75.000 and 350.000 in the worst case" (p. 7, Forest Cover):** on MIND the NB
    methods recover in 14k–178k steps — faster, but not like-for-like (S8: a shift on MIND can make an arm
    nearly unplayable; Forest Cover's arms are always available).
- 📊 *(Nov 17, Phase 5d R9)* **Forest Cover E2 under the new measure** (`results/forest_e2_{recovery,
  verdicts}.csv`, `figures/forest_e2_recovery.png`; same stopwatch, vs the stationary run): only NB2 (drift 1,
  221k steps) and NB3 (drifts 1–3: 340k, 369k, 443k) ever get back to 95%; LinUCB and NB1 never do before
  the next drift. Clicks lost per 500k window: LinUCB 129k–201k, NB1 38k–153k (grows over drifts 1–3), NB2 31k–47k,
  NB3 34k–49k. Verdicts: NB2 and NB3 adapt better than NB1 and LinUCB from drift 2 on; at drift 1 every NB
  beats LinUCB. **Compared with Phase 4's ad-hoc measure** (NB2 ~249k/294k/166k, NB3 ~348k/239k/169k, all
  "inside 75k–350k"): the new measure is stricter because the stationary reference keeps improving, so most
  drifts count as "never recovered", and NB3's 443k after drift 3 falls **outside** the paper's range. The
  paper should report the new measure and say why the numbers differ.
- 📊 *(Nov 17, Phase 5d S5)* **MIND-small rehearsal** (seed 100, shifts 50k/100k/150k, 3.5 min): every check
  passed (pairs identical before shift 1, every output produced). Shift 1 bit weakly on small (NB1 stayed
  above 95%) and Random showed one single-seed noise blip at shift 3 — both expected with one seed; the
  10-seed large run shows neither.

## 7. Failures, surprises & dead ends

> **Phase 6 MIND failures are logged in §8** (with their result entries), not here. Search §8 for: the dead-arm trap (Phase 6b
> results), the window rejected and the 493k timing check (6b), NeuralUCB tried and replaced (6a, Nov 18), the strict alarm
> missing MIND shifts 1–2 (Nov 19 correction under "Phase 6c results"), the LLM unable to tell a spike from a real change (6d
> step 9), and exploration never helping (6c γ check, 6e). This section holds Phase 1–5 failures and the Forest ones.

- 🔍 *(Nov 17, Phase 5d)* **The 500k "tv" spike leaks into shift 1's window.** S1 moved shift 1 to 300k so the
  shift itself avoids the spike, but the 500k-step measurement window [300k, 800k) still contains it. Around
  500k the shifted run's click rate jumps to ~1.5× the no-shift run for LinUCB and Popularity (figure
  `mind_e4_recovery.png`). Split of LinUCB's clicks lost: [300k, 480k) +1,014; [480k, 560k) **−3,537**;
  [560k, 800k) −24. The NB methods lose clicks in all three parts (NB1 +1,352 / +910 / +1,181). So LinUCB's
  −2,546 at shift 1 comes from its no-shift twin doing badly during the spike, not from robustness. The
  pre-registered rule is kept as is (not changed after seeing results); the paper reports shift 1 with this
  caveat and leans on shifts 2–3. ⚖️ *(user, Nov 17)* The paper shows the split as **one sentence with the
  numbers** (not a figure/table), e.g. "LinUCB's negative value at shift 1 comes entirely from steps
  480k–560k (−3,537 clicks), where its no-shift run drops during a news-event spike; outside it, it loses
  ≈ 1,000 clicks." Why: without the numbers our own rule appears to call LinUCB more robust; with them the
  claim is checkable, and keeping the pre-registered rule while explaining it reads as honest.
- 🔍 *(Nov 17, Phase 5d)* LinUCB recovers from shift 3 (236k) and then falls below 95% again at ~1.96M; the
  stopwatch counts only the first recovery (R10 definition), so this second dip shows only in the figure.
  It lines up with the natural jump at ≈ 1.94–1.96M listed under S1 (§5) — inference: a real news event
  hits the relabelled LinUCB harder than its no-shift twin.
- 📝 *(Nov 17, user)* **Paper framing — natural vs planted drift (E3 vs E4):** E3 has real, short news-event
  spikes (music Nov 10, finance Nov 12, sports Nov 15, the tv spike at ≈ 460k–540k steps; §4 and S1 in §5)
  with no clean start moment; E4 adds planted shifts with exact start times on top of them. The two
  interact: the tv spike distorts shift 1's measurement (above) and the 1.94M jump gives LinUCB a second dip.
  Talking points: (1) on natural spikes NB1/2 rise and LinUCB stays flat (Nov 15: LinUCB 41.8% vs NB 45–46%);
  (2) planted shifts confirm the same order with a precise clock; (3) real drift can't be fully separated
  from planted drift on real data — a limitation and the reason E4 shift times avoid natural jumps.

- ❌ *(Nov 15)* **NB1 with the ×1/P update on the played action collapses to the majority class.**
  Last-100k accuracy after 300k steps (C = 25, tuning seeds 100/101): **48.4–48.6% for every λ in
  {0.01, 0.1, 1}** — exactly "always guess class 2". Final network outputs ≈ [0, 1, 0, 0, 0, 0, 0].
  Mechanism: with γ = 0.005 an explored action has P = γ/7 ≈ 0.0007, so its update is ×1,400. The
  first explored action with reward 0 gets its sigmoid output driven to ≈ 0; then o(1 − o) ≈ 0, its
  gradient vanishes and it never recovers. Six of seven networks die this way. Weights stay finite,
  so it's silent (no NaN). Found by the Phase 3 build agent; reproduced independently.
- 🔍 *(Nov 15)* **Re-reading the paper's notation (PDF p. 4):** Eq. 1 and the proof of Theorem 1 both
  write the indicator as **1[k̂_t = k]** (k̂ = the *greedy* action); Algorithm 1 writes **1[k_t = k]**
  with an unmarked k_t (it uses k̃_t for the played action elsewhere). Our Nov 12 "played action"
  reading came from the unbiasedness argument of Theorem 1, not from the symbols. Read literally,
  Eq. 1 updates network k only when k is the greedy action **and** was played (its reward is only
  known then), with weight 1/P(k̂) ≈ 1.004.
- 📊 *(Nov 15)* Same 300k-step diagnostic, three readings (C = 25; seeds 100/101):

  | Reading | λ = 0.01 | λ = 0.1 | λ = 1 |
  |---|---|---|---|
  | Played action × 1/P (our Nov 12 reading of Alg. 1) | 48.5% | 48.5% | 48.5% |
  | Eq. 1 as printed (greedy-and-played only, × 1/P(k̂)) | 69.0% | 72.3% | **75.8%** |
  | Played action, no weight (not in the paper) | 69.0% | 72.1% | 75.5% |

  The literal Eq. 1 reading works and reaches the paper's NB2 level (76%) in one config. It never
  learns from exploration steps (0.43% of steps), which is why it behaves like the unweighted variant.
  ⚖️ *(Nov 15, user)* **NB1 uses Eq. 1 as printed.** Reasoning for the paper: the paper's own settings
  (γ = 0.005, K = 7) force ×1,400 steps under the "played action" reading, which provably saturates
  sigmoid networks in any implementation (our numpy matched torch autograd to 1e-15 including ×1,400
  steps), yet the paper reports NB2 76% / NB3 73% — so the authors cannot have run that reading.
  Eq. 1 as printed is consistent with the text (Eq. 1; Alg. 2 says "update each network
  corresponding to the action k̃_t for each model with (1)", and (1) contains the k̂ gate) and with
  the results. Theorem 1 (p. 4) is only partly consistent: under this reading the update is unbiased for the greedy network
  (it learns with probability P(k̂) and weight 1/P(k̂)), while every other network's expected update is 0, so the paper must
  say Theorem 1 holds for the greedy network only. Unstated details on the authors' side (e.g. weight clipping) can't be ruled out; the
  paper mentions none. Supersedes the Nov 12 "played action" decision in §3.
- ❌ *(Nov 23, Forest full model)* **The LLM answers too early to see a Forest drift.** In the LLM runs the sensitive alarm fires
  15–90 steps (median 41) after each class rotation. The LLM's first look then summarises a 3k window that is ≈ 99% pre-drift, and on 17 of
  40 drift windows (3 / 5 / 5 / 4 at drifts 1–4) it answered "no change" rather than "recheck"; 15 of those drifts got no boost at all and 2 were answered late (seed 0 drift
  2: 148.5k answers lost; seed 7 drift 3: 184.9k). The wait-and-recheck rule always waits 3k and boosted in 39 of 40 windows (its
  one miss, seed 5 drift 3, cost 177.6k). Not fixed (it would
  be tuned on the results); a limitation, and an input for the next LLM plan (look later, or always recheck the first look).
- ❌ *(Nov 23, Forest full model)* **Forgetting has a real normal-time cost on Forest.** Expected from calibration and confirmed: the
  slow fade is −1.14 ± 0.13 points whole run (−1.92 ± 0.07 on the last 100k) vs plain NB1 on stationary Forest (MIND: −0.009),
  and the full model is also below NB2 in normal times (−0.20 ± 0.16). Pre-registered claim 1 ("forgetting alone fixes
  NB1's stalling") also failed at drift 1 (no clear difference: NB1 has not stalled yet at the first drift).
- 🔍 *(Nov 23, Forest full model)* **The strict alarm detects every Forest drift.** Unlike MIND, where the strict alarm missed
  shifts 1–2, the strict alarm (λ 37.6) caught 39 of 40 Forest drifts within 7–67 steps (the 40th 6.6k steps late, while an earlier boost
  paused the alarm) and fired only 0–3 times per stationary run.
  Forest's drifts are total (every class relabelled), so the surprise collapses at once.

## 8. Engineering notes (cost, speed, reproducibility)

- 📊 *(Nov 13)* `algorithms/base.py` contract: 12 tests pass (same seed → identical run; `reset()`
  replays exactly).
- 📊 *(Nov 13)* First `fetch_covtype` load ≈ 1.5 min (one-time conversion); cached afterwards.
- 📊 *(Nov 15)* Environment streams 2.25M steps in ~1.0 s (uint8 view) → ~4.2 s with the float32
  copy per step (~1.4 µs/step). Negligible next to neural-network steps; the stream is not a bottleneck.
- 📊 *(Nov 15)* Test suite: 18 tests pass in ~9.5 s.
- 📊 *(Nov 15)* First LinUCB timing (batched, Sherman–Morrison): ~0.2 ms/step → ~8 min per 2.25M-step
  run on one core.
- 📊 *(Nov 15)* Actual compute: α tuning (21 runs × 500k) took 4 min 50 s; each full config
  (20 runs × 2.25M) took ~10.5 min on 8 cores (4 performance + 4 efficiency). LinUCB alone runs at
  ~18.6k steps/s (54 µs/step) after a review speed-up; inside 8 parallel jobs the summary CSV shows
  ~7k steps/s per job — ⚠️ the CSV's `steps_per_sec` is measured under contention, so don't quote it
  as LinUCB's speed.
- 🔍 *(Nov 15, Phase 2 reviews)* Fixes: runs are saved as each finishes and reused on rerun only if
  algorithm, params, steps and drift all match (a crash no longer loses hours of NB runs); LinUCB skips
  the random tie-break when there is no tie (verified bit-identical results on 300k steps); LinUCB's
  confidence term is floored at 0 (guards against a NaN from rounding); the figure script now plots
  every `*_stationary`/`*_drift` result file, so Phase 3 NB runs join the same Figure 1.
- 📊 *(Nov 15)* NB step-cost benchmark (numpy, real data, one core): NB1 C=50 66 µs → **36 µs** and
  C=100 167 µs → **43 µs**; NB2-size committee (15 models) 634 µs → **243 µs**, by using only the 12
  active inputs of each row in the first layer (identical maths). ⇒ NB1 run ≈ 1.5 min, NB2/NB3 run
  ≈ 9–10 min alone. torch not benchmarked (not installed); estimated 0.3–1+ ms/step.
- 📊 *(Nov 15)* NB1 compute: tuning 8 min; each full config (10 runs × 2.25M) ~8–10 min on 8 cores.
  Torch cross-check of the hand-written backprop: max |diff| 1.8e-15 (W1), 8.0e-15 (w2) after 1,000
  updates incl. ×1,400-weighted ones. Review refactors verified bit-identical on saved runs.
- 📊 *(Nov 15, Phase 4 short check)* NB2 and NB3, 200k steps, stationary, seed 0. Both ran in
  parallel: 67 s and 74 s, about 330–370 µs/step. No NaN/inf.

  | Seed 0, first 200k steps | Regret at 200k | Accuracy, steps 150–200k |
  |---|---|---|
  | LinUCB | 42,645 | 72.2% |
  | NB1 | 42,704 | 74.9% |
  | NB2 | 42,764 | 74.1% |
  | NB3 | **59,410** | **66.2%** |

  - **NB2 is still climbing:** accuracy per 50k block was 67.7 → 71.8 → 72.9 → 74.1%.
  - **NB2's EXP3** favours the λ = 1 models: C = 25 at 0.43, C = 50 at 0.39, C = 100 at 0.10. This
    matches NB1 tuning, where λ = 1 was best in every row.
  - **NB3** is behind but still learning: 60.1 → 66.2%.
  - **NB3's per-action EXP3s:**
    - Action 1, the 48.8% majority class, put 0.91 on model 0 (C = 1, λ = 0.01), the smallest and
      slowest model. This looks like the toy-problem lock-on (D3 limitation) showing up on real data.
    - Actions 3–6 are rare classes. Their EXP3s are still near uniform, because they are rarely played.
  - One seed only: indicative, not a result.
- ⚠️ *(Nov 15, Phase 3 review → Phase 4)* `MLPStack.update` applies to network `action` of *every*
  model; Eq. 1's gate must be applied **per model** in NB2/NB3 (each model has its own k̂), otherwise
  NB2 reintroduces the collapse. Also `check_finite` only looks one level deep — make it see the
  committee's stacks.
- ⚠️ *(Nov 15)* For Phase 3 (only if torch is used): torch must be limited to 1 thread per parallel job
  (`torch.set_num_threads(1)`), otherwise 8 jobs oversubscribe the cores. Reviewer estimate for NB:
  0.3–1 ms/step → 10–40 min per 2.25M-step run.
- 🔍 *(Nov 15)* Review workflow (`/simplify` + `/code-review`) caught two latent bugs before any
  algorithm existed: uint8 contexts (would wrap around / break torch) and shared RNG stream between
  environment and policy (seeds would not be independent).
- 📊 *(Nov 15)* **Phase 4 compute:** 40 runs × 2.25M steps (NB2 + NB3, 10 seeds, 2 settings), 8 parallel
  jobs. Stationary 1 h 50 min, drift 2 h 0 min. Per run inside 8 parallel jobs: NB2 ≈ 39–54 min
  (~700–950 steps/s), NB3 ≈ 21–46 min. That's faster than the 2.5 h-per-setting estimate.
- 🔍 *(Nov 16, Phase 5b build)* **Masking without touching Forest Cover:** every `select` takes an optional
  `avail` mask; with `avail=None` the code path and the order of random draws are exactly the old ones
  (egreedy draws over `arange(K)`, Random's single `rng.integers`), so all saved Forest Cover runs reproduce
  step for step (verified: all algorithms, both panels, 2 seeds × 50k steps; a 5k-step version is a
  permanent test). NB1/2/3's Eq. 1 weight uses P(k̂) over the available arms (documented adaptation).
- ⚖️ *(Nov 16, Phase 5b)* **Deviation from the plan's wording (accepted):** the runner keeps Forest Cover's
  (context, correct class) items and branches on item length, instead of Forest Cover yielding one-hot
  reward vectors like MIND — avoids rewriting the verified Forest Cover stream and its tests for a
  cosmetic gain. Cost: 5 lines; a third environment would have to pick one of the two formats.
- 🔍 *(Nov 16, Phase 5b review)* `/simplify` (4 reviewers): processing script shortened (plain tables
  instead of bit masks, vectorised per-user history update) — output **byte-identical** on small and large.
  `/code-review` (6 findings): fixed (1) the runner now **refuses a MIND config without `d: 19`** — NB would
  otherwise run silently with the default 94 inputs; (2) preprocessing asserts every impression has ≥ 1
  available arm (masking would crash otherwise). Skipped, with reasons: hash-only dedup (collision
  ≈ 4e-7), loading unused arrays (≈ 38 MB/job), the runner's two formats (above).
- ❌ *(Nov 16, Phase 5a)* **Memory lesson:** the first MIND facts script kept every impression's article
  list in Python lists → 22 GB on a 16 GB Mac, stalled in swap; rewritten line-by-line with a few numbers
  per impression → 90 s, 2.3 GB. Same compact design used for `preprocess_mind.py` (large: 2 min).
- 📊 *(Nov 16)* **Measured per-step cost on MIND** (one job alone, 20k steps): LinUCB 29 µs, NB1 C = 1
  32 µs, NB1 C = 100 67 µs, NB2 408 µs, NB3 492 µs (NB2 on Forest Cover: 325 µs). Machine: Apple M2,
  4 performance + 4 efficiency cores, 16 GB; with 8 parallel jobs each runs ≈ 4× slower than alone.
  **Phase 5c compute:** NB1 tuning 45 runs in 4 min; E3 60 runs on MIND-large in **2 h 29 min**.
  (Two earlier estimates were wrong and corrected by measuring: "40–50 min per NB2 run" ignored the arm
  count; "7–8 h for 5c" wrongly assumed NB1 costs as much as NB2.)
- 🔍 *(Nov 16)* Practicalities: closing the laptop lid pauses runs (sleep), it doesn't kill them;
  `run_experiment.py` saves each run as it finishes and reuses it if the settings match, so an interrupted
  batch only redoes unfinished runs.
- 📊 *(Nov 17, Phase 5d)* **E4 compute:** 60 runs on MIND-large in **2 h 32 min** (Random/Popularity/LinUCB/NB1
  done in 12 min; NB2/NB3 ≈ 50 min per wave of 8). `make_recovery.py e4` takes 47 s. Lesson: other apps
  (Docker's VM, Chrome) had filled RAM and swap, and the workers ran at ~30% CPU until they were closed —
  check free memory before a long batch.
- 📊 *(Nov 18, Phase 6a build)* **NeuralUCB built** (`models/relu_net.py`, `exploration/ucb.py`,
  `algorithms/neuralucb.py`; numpy, hand-written backprop). Checks: hand gradients = finite differences, and =
  torch autograd to ≤ 1.7e-16 on a MIND-sized net (K 16, d 19, m 100; one-time `uv run --with torch`, torch not
  added to requirements); the paired init = the paper's literal doubled-input form step for step (f, bonus,
  several SGD steps) in a test. Speed after round 2000 (one job alone, MIND-small): ≈ 160–180 µs/step (the first
  2,000 rounds train every round: ≈ 17 s per run). Sanity (MIND-small seed 100, steps 2k–32k, J 10, λ 10⁻², η 2·10⁻²):
  γ = 0.01 → 42.5% clicks, exploration rate 0.6%; **γ = 0.1 → 45.4% in steps 22–32k** (LinUCB's whole-pass rate on
  small: 43.7%), 7.9%; γ = 1 → 34.7%, 45% — the bonus must be tuned (as planned).
- 🔍 *(Nov 18, Phase 6a review)* `/simplify` (4 reviewers): one diagnostics helper, LinUCB-style masking in select
  (same RNG draws), batch grouped by arm once (≈ 17% faster SGD step), `.take` gathers, int16 arm buffer; divergence
  handling made general (`diverged` column only when something diverged → earlier CSVs keep their shape;
  `make_recovery` drops an algorithm with any diverged run; `make_mind_figures.py` takes result-set names).
  Phase 5 CSVs re-generated byte-identical. `/code-review` (5 findings): fixed — J, batch, m written into every 6a
  config so the saved-run key records them (else a changed code default could reuse stale runs); assert even m
  (paired init). Skipped with reasons: test writes into `results/` (cleaned in `finally`); diverged runs' seconds
  include data loading; UCB score in the algorithm (bonus is in `exploration/`, as LinUCB's precedent).
- 📊 *(Nov 18, Phase 6a rehearsal, `results/phase6a_rehearsal_jcheck.log`)* MIND-small seed 100 no-shift vs shifts
  50k/100k/150k: rewards identical before 50k, differ after; Forest 50k stationary vs rotation at 25k: identical before
  25k; `make_recovery.py trial_6a` wrote every output. Mechanics only (γ = 1 setting; nothing tuned from it).
- 📊 *(Nov 18, Phase 6a J check — pre-registered rule, R3)* γ 1, λ 10⁻², η 2·10⁻², seeds 100–102, 6 jobs in parallel:

  | | J = 10 | J = 50 | diff | 2 × SE | s/run (J 10 / 50) |
  |---|---|---|---|---|---|
  | MIND-small click rate | 0.3594 | 0.3644 | +0.0051 | 0.0041 | 130 / 258 |
  | Forest 500k accuracy | 0.5949 | 0.6079 | +0.0130 | 0.0052 | 330 / 647 |

  → **J = 50 is clearly better on both** (more training per retrain pays). User's rule (Nov 18, at approval): take the
  clearly better J unless "mega slow" (tuning > ≈ 12 h); measured J = 50 tuning ≈ 5.5 h → **J = 50 used** for tuning
  and the full runs (paper: J = 1000; still a cost deviation). Full runs at J = 50 ≈ 4.5–5 h (vs 2.5 h planned). (↪ *Never run:
  6a closed Nov 18.*)
- 📊 *(Nov 18, Phase 6a MIND tuning stage 1)* 128 settings, seed 100, J 50, 8 jobs in parallel: **0 of 128 diverged**
  (the η/m step, R1, holds across the full paper grid). ≈ 570 s/run with 8 jobs in parallel (vs 258 s with 6 jobs at the J check),
  128 runs in ≈ 2.5 h. Top 5 by mean reward (seed 100): γ 0.1 λ 0.1 η 0.2 = 0.4186; γ 0.1 λ 1e-4 η 0.05 = 0.4162;
  γ 0.01 λ 0.01 η 0.2 = 0.4158; γ 0.01 λ 0.1 η 0.2 = 0.4157; γ 0.1 λ 0.1 η 0.05 = 0.4156. These are near-ties
  (spread 0.003). Small γ (≤ 0.1) clearly beats γ ≥ 1: γ 10 gives ≈ 0.17–0.20, so heavy exploration is costly on MIND.
  Stage 2 (seeds 101–102) has started: `configs/phase6a_tune_mind_top5.yaml`.
- 📊 *(Nov 18, Phase 6a MIND tuning stage 2, seeds 100–102)* 3-seed means: **γ 0.1 λ 0.1 η 0.2 = 0.4175 (SD 0.0010) → MIND
  setting**; γ 0.1 λ 0.1 η 0.05 = 0.4158; γ 0.01 λ 0.1 η 0.2 = 0.4156; γ 0.1 λ 1e-4 η 0.05 = 0.4145; γ 0.01 λ 0.01 η 0.2 = 0.4115.
  The seed-100 winner holds up on the other seeds.
  ⚠️ **Finding:** tuned NeuralUCB is *below* the tuned baselines on MIND-small in the same tuning protocol: LinUCB
  α 0.5 = 0.4367 (Phase 5), NB1 C 1 λ 1 = 0.4460 (Phase 5c), against NeuralUCB 0.4175. γ 0.01 and γ 0.1 score about the same,
  so the gap points to the network fit rather than to exploration. Candidate causes: J = 50 instead of the paper's 1000, and
  retraining only every 100 steps after round 2000. For the user at the checkpoint. (↪ *6a closed Nov 18, no full runs.*)
- 🔍 *(Nov 18, Phase 6a Forest tuning bug)* Forest stage 1 crashed at once (ZeroDivisionError in `select`). With η = 0.5,
  the grid's largest step, Forest's 94 inputs (vs 19 on MIND) drive the weights so high that they stay finite while f or Z
  overflow, so u = NaN. The weight check in `_train` missed this. Reproduced at 3,000 steps: every η = 0.5 setting
  fails within the first steps (4 are caught by the weight check, 11 by NaN u; *Nov 20 audit: the grid has 16 η = 0.5 settings, so one is unaccounted for — not re-run*). Smaller η is fine. Fix, under the approved R2 fail-fast rule:
  `select` raises `Diverged` if any u is non-finite. Added test `test_nonfinite_scores_raise_diverged`, so 91 tests now.
  MIND results are unaffected: a NaN u always crashed the run, and every MIND run completed. Forest stage 1 has been relaunched. *(Nov 20 audit: it was later stopped at 67 of 128 runs, see §5.)*
- 📊 *(Nov 18, Phase 6b planning)* **Measured cost of a window on NB1** (throwaway prototype: every R steps a fresh
  network is trained by one pass, in time order, over the stored Eq. 1 updates of the last W steps; one job alone, seed 100).
  One replayed update ≈ 23 µs (MIND, C 1) / ≈ 49 µs (Forest, C 100); extra cost per step = W/R replayed updates.
  MIND-small: plain NB1 0.4448 in 7 s; W 20k/R 5k 0.4345; W 50k/R 10k 0.4416 (24 s); W 100k/R 25k 0.4279.
  Forest 200k: 0.7127 → 0.6972 (W 50k/R 10k; 12 s → 48 s). Estimate with W/R = 5: ≈ 12–15 min per MIND-large run in
  parallel, so E3 + E4 × 10 seeds ≈ 45–60 min.
  🔍 Every window lost to plain NB1 on MIND-small (one seed). Expected: a window pays off only where old data misleads.
  The tuning rule for W is therefore the central 6b question.
- 📊 *(Nov 18, Phase 6b build)* `nonstationary/window.py` (Notebook: arrays, trim keeps step > t − W) and
  `NeuralBandit1SW` (logs NB1's Eq. 1 updates; retrain at the end of update when t % (W//5) = 0 and t > W; fresh
  `MLPStack` from self.rng; one in-order replay with the forward pass recomputed). 8 new tests, 99 in total. /simplify:
  simpler Notebook (trim moves the kept rows to the front) and a bulk read during replay. /code-review: 7 findings,
  1 fixed (W < 5 raises), 6 skipped with reasons. **Rehearsal (MIND-small seed 100, W 20k):** shifted/unshifted pair
  identical before 50k, first retrain at 24k as planned, 46 retrains, `make_recovery.py trial_6b` produced every
  output. Click rate 0.4344 (no shift) vs plain NB1's 0.4448 on the same seed. **Largest window (synthetic, W 987k):**
  one retrain of 987k rows takes 22.8 s alone (23 µs/row, as measured in planning); peak RSS 630 MB with the notebook's
  capacity at 2.1M rows.
- 📊 *(Nov 18, Phase 6b tuning, MIND-small, seeds 100–102, no shifts)* 3-seed mean click rate (SD):
  NB1 (no window) 0.4460 (0.0010); W 10k 0.4257 (0.0015); W 20k 0.4342 (0.0002); W 50k 0.4392 (0.0021); W 100k 0.4400 (0.0010).
  Every window is below plain NB1, more so the smaller it is (expected on shift-free data). Rule (Q4/R2): the best windowed W is 100k.
  50k is within 2 × combined SE (diff 0.0008 < 0.0027) and 20k is not (0.0058 > 0.0012) → **W = 50k → MIND-large 493k** (× 9.868).
- 🔍 *(Nov 18, Phase 6b, found before the checkpoint)* **A dead-arm trap after a reset.** A real MIND-large run (seed 0,
  W 987k, alone) is identical to NB1 until its first reset (1.18M), then averages 0.360 / **0.206** (Random level) /
  0.402 / 0.459 over the next four reset intervals, vs NB1's 0.437 / 0.444 / 0.401 / 0.461. Whole run: 0.428 vs 0.460.
  - A control run that resets at the same steps but replays **all** history matches NB1 exactly (0.4600 vs 0.4600), so
    the replay is correct and the loss comes from forgetting.
  - Mechanism, from inspecting the weights: after the reset at 1,381,800 some arms' 1-hidden-unit nets end with output
    weight ≈ 0 and hidden unit ≈ 0. Their output is then stuck near sigmoid(0) = 0.5, above every other arm (≈ 0.43), so
    they are picked whenever shown, and their gradients (∝ h, ∝ w2) are ≈ 0, so they never correct. The run stays stuck
    until the next reset. Online NB1, trained from the start of the week, had those arms' w2 at −2 to −3.
  - MIND-small tuning runs show no stuck stretch (no 10k block below 0.25). The trap was seen on MIND-large only.
  - Memory: one MIND-large job at W 987k peaks at 1.04 GB RSS (183 s alone); 8 parallel ≈ 8 GB on a 16 GB Mac.
- ❓ *(Nov 18, user idea, optional, not decided)* **Window on NB2 as a small extra at the end.** Reasoning (untested):
  NB2's committee holds slow learners (λ 0.01, 0.1) and big networks (C up to 100) that keep old data far more than NB1
  (λ = 1), so a reset could restore more plasticity. EXP3 could also steer around a model stuck in the dead-arm trap.
  Cost (estimate, not measured): replay through 15 models makes one windowed NB2 MIND-large run ≈ 4–5 h, so one W × E3 + E4
  × 10 seeds ≈ 18 h. Cheaper variants: 5 seeds (≈ 9 h), reset every W instead of W/5 (≈ 6–7 h), or both (≈ 3–4 h).
  It would use NB1's tuned W (not tuned for NB2, to be stated) and needs its own short plan with a timing run first. To be
  decided only after 6c/6d, if time allows. Otherwise it goes in the paper as a limitation / future work: "the window was
  tested on NB1, the fastest-adapting learner; slower committees like NB2 may benefit more."
  **Update (Nov 19, noted with the user):** since the window was rejected for fading, the natural version of this extra is now
  **fading on NB2**. It needs no rebuilds and costs about as much as plain NB2 (≈ 50 min per MIND-large run, Phase 5c). It stays
  optional, to raise with the other extras after 6d/6e. (↪ *Decided Nov 23 (user): future work, not run.*)
- 📊 *(Nov 18, Phase 6b results: MIND-large, 10 seeds, E3 + E4, 140 runs, 6 jobs, ≈ 3.5 h)* Outputs:
  `results/phase6b_mind_{e3,e4}_*.csv`, `phase6b_mind_e4_{recovery,verdicts,table}.csv`,
  `figures/mind_e4_6b_{recovery,regret}.png`, `figures/mind_e3_6b_{daily,regret}.png`. The Phase 5c figures are kept unchanged.
  - **Done-checks pass:** all 140 runs are full length and finite; E4 = E3 bit-for-bit for the first 300k steps in all 70 pairs.
  - **E3 click rate** (NB1 46.0%): W 10k 43.3, 20k 43.9, 50k 43.9, 99k 43.8, 197k 44.0, **493k 45.1**, 987k 43.3.
    Every fixed window costs click rate on the real week. Around E3's natural jumps the windows mostly fall *further*
    behind NB1 (e.g. W 50k: −1.3 → −8.4 points around ≈ 370k). The exception is the TV spike, where small windows close part of the gap.
  - **Clicks lost per planted shift** (vs the same seed's E3 run; NB1 3,443 / 5,544 / 6,180): W 10k −26 / 68 / 303,
    W 20k 33 / 337 / 392, W 50k −1,000 / −561 / 455. Small windows make the planted shifts nearly free.
  - **Adaptation time** (R10 stopwatch; NB1 10.7k → 45.4k → 113k, slower with every shift): W 10k 0 / 0 / 3k,
    20k 4k / 0 / 10k, 50k 10k / 8k / 10k, 99k 1k / 9k / 9k, 197k 10k / 9k / 29k, 493k 11k / 11k / 56k, 987k 11k / 45k / 51k.
    **Windows ≤ 99k flatten NB1's slowdown**: they recover within ≈ 10k at every shift. This is evidence for the plasticity
    explanation (Phase 5d), although the timing confound (later, weaker days) still applies.
  - **Verdicts (pre-registered rule) vs NB1:** W 10k–99k "trade performance for robustness" at every shift; W 197k trades at
    shifts 1–2 and "adapts better" at shift 3 (+230 post-shift E4 clicks; corrected Nov 23 audit) (fewer clicks lost, but fewer
    total E4 clicks: up to −10.4k per window, smaller for the larger windows at shift 3). W 987k: no clear difference at shift 1. **The headline W 493k "adapts
    better" than NB1, NB2 and NB3 at all 3 shifts**, and than LinUCB at shifts 2–3 (shift 1 vs LinUCB = the 500k TV-spike
    caveat, §7). Independent check that needs no twin: W 493k's E4 clicks per post-shift window vs NB1's are
    +74 ± 441 / **+2,229 ± 213 / +2,368 ± 271** (2 × SE, unpaired; seed-paired ± 101 / 141 / 151), i.e. level at shift 1 (no reset before 591.6k) and more at shifts 2–3.
    Its overall E4 click rate equals NB1's (45.2%).
  - 🔍 **The dead-arm trap is systematic, not random.** It hits the same reset point in (nearly) every seed, because it
    is tied to the data slice the network is rebuilt from:
    - **W 987k:** stuck in all 10 E3 runs (135 blocks of 10k steps): ≈ 1.28M in most seeds and from ≈ 1.38M for 10–20 blocks
      (e.g. seed 0 1.38–1.56M); never in E4.
    - **W 197k:** 14 blocks in 9/10 E3 runs vs 3 in E4.
    - **W 493k:** one 10k block at ≈ 890k (just after the reset at 887,400) in all 10 E4 runs; 2 in E3.
    - **W 50k:** 2–3 blocks. **10k, 20k and 99k:** none.
    - Plain NB1: none.
    Because the planted relabelling changes which arms the slice favours, the trap can hit an E3 run and not its E4
    twin, which makes "clicks lost" negative (W 197k shift 1 −10,906; W 987k shift 2 −34,097). For the large windows,
    clicks lost is therefore confounded by the trap. The twin-free E4-clicks comparison above is the cleaner check.
  - **Reading (as pre-registered):** a fixed blind window buys near-free recovery at the planted shifts, but loses clicks
    the rest of the time. Small windows pay too much, large windows risk the trap. The tuned 493k is the one fixed size
    that comes out ahead of NB1 after shifts while matching it overall on E4 (but 45.1% vs 46.0% on E3; 197k also at shift 3
    only). This motivates 6c/6d: reset when a change is detected, keeping the window's recovery without its constant cost and
    without needless resets. (↪ *Superseded: the timing check below overturned the 493k result, and 6c/6d boost the fade rate
    rather than reset a window, 6b part 2.*)
- ⚠️ *(Nov 18, side-agent note, agreed)* **The W 493k "adapts better" result may partly be reset timing.** Resets
  follow a fixed schedule (every 98,600 steps) that never lines up with the shifts, and the dead-arm trap hits specific
  resets in almost every seed. So which size comes out ahead depends partly on where its resets happen to fall on the
  data, which may be why 493k beats NB1 while 197k and 987k don't. **For the paper:** report it as one window size on one reset
  schedule, not as a general property of W ≈ 493k. A check is possible but not run: the same W with the schedule offset
  (e.g. the first reset shifted by R/2), E3 + E4, 10 seeds, ≈ 40 min. **Run (user, Nov 18):** `NeuralBandit1SW(offset=…)`
  resets when (t − offset) % R == 0 (default 0, so earlier saved runs are unchanged; 1 new test, 100 in total; *Nov 20 audit: the 6b total was 99, see the test-count list below*).
  Configs `phase6b_offset_mind_{e3,e4}` use W 493k with offset 49,300 = R/2, label `NB1-SW_W493k_off`; outputs via
  `make_recovery.py e4_6b_off` (vs NB1-SW_W493k and every baseline). Same rule, seeds and shifts.
  📊 **Result (17:02, 20 runs): the 493k win depends on reset timing.**
  - **Original schedule:** E3 45.1%, E4 45.2%; post-shift E4 clicks vs NB1 +74 / +2,229 / +2,368; trap blocks E3/E4 2 / 10;
    verdicts vs NB1 better / better / better.
  - **Schedule moved by R/2:** E3 **42.6%**, E4 44.1%; post-shift E4 clicks vs NB1 −9 (±438) / **−14,312 (±3,639)** / +2,638 (±246) (unpaired 2 × SE; seed-paired ±195 / 3,641 / 194);
    trap blocks E3/E4 **94 / 69**; verdicts trades / trades / better.
  - Same window size and data, rebuilds at different moments: the trap hits far more often and the result flips at shift 2.
  - ⇒ The paper must **not** claim "a 493k window adapts better". Correct statement: a fixed blind window's outcome is
    dominated by where its rebuilds land, through the dead-arm trap.
  - The robust 6b findings are the small-window ones (10k–50k: near-zero clicks lost, recovery ≤ 10k, never or rarely trapped,
    1–3 points lower click rate).
  - This strengthens the case for 6b part 2 (gradual forgetting, no rebuilds).
- 📊 *(Nov 18)* New figure `figures/mind_e4_6b_nb1_vs_windows.png`: one row per window size, NB1 (black) vs that window
  (orange) at each shift. The all-lines `mind_e4_6b_recovery.png` is unreadable with 13 lines. Values above 1.0 are the
  no-shift twin falling into the trap, not real gains.
- ⚖️ *(Nov 18, user)* **No fix for the dead-arm trap inside the window.** Options weighed: a validation check that keeps
  the old net unless the rebuilt one predicts recent held-out data better; several rebuilds keeping the best; pessimistic
  init; re-initialising a stuck arm. All were rejected because they overlap with the controllers' job (deciding when and
  whether to reset). The trap is reported as a 6b finding. The only related option kept is gradual forgetting (pull the
  weights toward their initial values; Shrink and Perturb (Ash & Adams 2020, C53) instead shrinks toward zero, plus noise). It is already Q3b: its
  own short plan after 6b, done only if time allows.
  **Update (user, Nov 18): gradual forgetting becomes Phase 6b, part 2, and will definitely be done before 6c**, right after the
  493k reset-timing check, with its own short plan (`paper/plans/phase-6b2.md`). Why it belongs in 6b: it is the other way to
  forget old data (Gama et al. §3.1.2: abrupt vs gradual). If it wins, the 6c/6d controller sets a fade rate instead of W
  (a documented deviation from the abstract's "sliding window"; ablation "−sliding window" → "−forgetting"). Estimated cost ≈ 2–3 h of work, < 1 h of compute (runs cost about as much as plain NB1). (Actual: the 160-run batch took 1 h
  17 min, `phase6b2_full.log`.)
- 📊 *(Nov 18, Phase 6b part 2 build + rehearsal + tuning)*
  - **Build:** `nonstationary/forgetting.py` (`fade_toward_init`, rejects ρ ∉ [0, 1)), `NeuralBandit1Fade`, and in
    `evaluation/metrics.py` `trap_blocks`, `two_se`, `tradeoff_beats`, `beaten_windows` (the pre-registered rule, now tested).
    Tests: 111 (logged as 12 new; with 6b's 99 + the offset test that would be 112 — the per-phase counts were not re-run, so
    treat them as approximate; the current suite is 150 tests, Nov 23).
  - **/simplify:** shared test helpers, a simpler update-then-fade test, `two_se`. Skipped: moving the figure code and the label tables.
    **/code-review:** 6 findings; 3 fixed (decision rule moved into a tested function, ρ validated, test added), 3 skipped (minor).
  - **Rehearsal** (MIND-small seed 100, ρ = 1/20k): pair identical before 50k, traces saved (207 blocks), every output produced.
    One MIND-large run alone: 88 s (43 µs/step), peak RSS 450 MB, so 8 parallel jobs are fine.
  - **Tuning** (MIND-small, seeds 100–102, 3-seed mean ± SD):
    - plain NB1 0.4460 ± 0.0010 (reference);
    - fade 1/100k 0.4451 ± 0.0006; 1/50k 0.4432 ± 0.0006; 1/20k 0.4384 ± 0.0009; 1/10k 0.4307 ± 0.0020.
    - As stated in advance, the paper's rule picks the slowest fade: **headline 1/100k → 1/987k on MIND-large**.
    - At the same *nominal* memory each fade beats the matching window on calm data (window 10k 0.4257, 20k 0.4342, 50k 0.4392, 100k 0.4400).
      This is consistent with R6 (a fade keeps more old data than a window of the same nominal memory). The trade-off rule decides, not this.
- 📊 *(Nov 18, Phase 6b part 2 results: MIND-large, 8 fade rates × E3 + E4 × 10 seeds, 160 runs, 8 jobs, ≈ 1.3 h)* Outputs:
  `results/phase6b2_{tradeoff,decision}.csv`, `phase6b2_mind_e4_{recovery,verdicts,table}.csv`,
  `figures/mind_6b2_tradeoff.png`, `figures/mind_e4_6b2_fade_vs_windows.png`.
  - **Done-checks pass:** all 160 runs are full length and finite; E4 = E3 bit-for-bit for the first 300k steps in all 80 pairs; Phase 5 / 6b
    tracked outputs are unchanged.
  - **Trade-off points** (E3 click rate; mean clicks lost per shift):
    - NB1 45.97%, 5,056.
    - Fades: 1/10k 43.33%, 44; 1/20k 44.25%, 504; 1/50k 45.01%, 858; 1/100k 45.45%, 1,367; 1/99k 45.45%, 1,341;
      1/197k 45.71%, 1,769; 1/493k 45.91%, 2,564; **1/987k 45.96%, 3,172**.
    - Windows: see the 6b entries.
  - **Pre-registered decision: "window".** Fading beats only 1 of the 3 small windows (W 20k, by fade 1/20k: +0.32 points of E3
    clicks, clicks lost a tie). W 10k: tie on both axes (fade 1/10k). W 50k: the fades with more clicks also lose more at shifts.
    **Placebo OK:** plain NB1 beats 0 windows. So 6c/6d's controller sets the **window size**, as pre-registered.
  - **The trap never fired for any fade:** 0 trap blocks in all 160 runs (windows: up to 135).
  - **Fading vs plain NB1** (descriptive, Q11):
    - Fades 1/197k, 1/493k and 1/987k "adapt better" than NB1 at **all 3 shifts** (pre-registered adapts-better rule).
    - **On MIND-large**, the headline 1/987k keeps NB1's E3 click rate (45.96% vs 45.97%) and loses **37% fewer clicks per shift**
      (3,172 vs 5,056). Under the trade-off rule it **beats plain NB1**: equal clicks, fewer lost. (↪ *Not on Forest: there the
      slow fade costs −1.14 points whole run vs NB1 and is only clearly better at drifts 2–3; §8 Forest RESULTS.*)
    - Adaptation time (NB1 10.7k → 45.4k → 113k): 1/987k 10.1k / 15.5k / 42.3k; 1/99k 8.4k / 8.6k / 15.6k;
      1/20k 3.1k / 6.8k / 10.5k. Every fade flattens NB1's slowdown, smoothly with its rate.
  - **Reading (MIND-large):** the fades form a smooth curve from NB1 (no forgetting) to the small windows. They give up very little
    normal-time performance for large gains at shifts, with no trap and no timing sensitivity. Against the *small* windows (which lose almost nothing at
    shifts) fading does not dominate, so the pre-registered rule keeps the window for 6c/6d. Fading is, however, the **first component
    that beats plain NB1 robustly** on MIND (no schedule luck; on Forest it has a clear normal-time cost). To raise in 6c planning (user decision): the pre-registered answer stands, but
    whether 6c/6d should also offer the fade rate as a knob is a fair new question. **Resolved (user, Nov 18): fading is the
  forgetting method and the controller sets the fade rate (§5 decision entry).**
- 📊 *(Nov 18, Phase 6c step 1)* **Fixed-γ check** (`results/phase6c_gamma_check_summary.csv`; MIND-small, seeds 100–102,
  NB1 + fade 1/100k, no shifts). 3-seed mean click rate ± SD:
  - γ = 0: 0.4456 ± 0.0007;
  - γ = 0.005 (paper): 0.4451 ± 0.0006;
  - γ = 0.02: 0.4409 ± 0.0005;
  - γ = 0.05: 0.4333 ± 0.0002.

  Reading:
  - **More exploration only costs clicks** (on MIND-small, NB1 + fade 1/100k), as expected: exploration plays never train NB1.
  - **γ = 0 vs 0.005: no clear difference.** The gap is +0.0005 (2 × combined SE ≈ 0.0011), though γ = 0 is ahead on every one
    of the 3 seeds.
    ⚠️ *(Nov 20 audit, disclosure: that 2 × SE is unpaired. Seed-paired, the convention adopted from 6d on, the per-seed gaps are
    +0.054 / +0.066 / +0.048 points (2 × SE ≈ 0.0001), so γ = 0 is clearly better by ≈ 0.05 points on MIND-small. Not rerun: γ
    stays 0.005, the paper's value; raising γ still only costs clicks. The paper states both error bars.)*
  - Under plan rule R2, no γ clearly beats 0.005, so **γ leaves the LLM's action menu**. A and C then have the same dials, and this
    check is the "−adaptive exploration" evidence: in NB1 as published, the controller has nothing to gain from γ.
    (↪ *Superseded as the ablation: −adaptive exploration was run as `NB1-LLM_Explore` in 6e; this check is supporting
    evidence.*)
- 🔍 *(Nov 18, Phase 6c build)* **river's Page-Hinkley equals Gama et al.'s Alg. 1 exactly** (drops version: mode "down",
  alpha = 1). The first alarm step is identical at every λ tried on a synthetic drop (5, 10, 20, 30, 50, 80). The test is permanent *(Nov 20 audit: the permanent test checks λ = 5, 20, 50, 80)*
  (`tests/test_page_hinkley.py`). On noise of ±0.5 per step, λ ≤ 20 already raises false alarms, so λ must be set by the budget.
- 📊 *(Nov 18, Phase 6c steps 4–5)* **PH measurement and thresholds, PRE-REGISTERED before any MIND-large controller run**
  (`scripts/measure_ph.py` → `results/phase6c_measure.csv`; `configs/phase6c_confirm_small.yaml`). MIND-small, seeds 100–102,
  NB1 + fade 1/100k, no planted shifts.
  - **Offline simulation over 25 λ values (10–2000):**
    - **Rule:** the smallest λ with boosted share ≤ 10% / ≤ 30% on every seed.
    - **Result:** **λ_A = 219.9** (the strict alarm), 1 alarm per run (at ≈ 48k); **λ_S = 90.9** (the sensitive alarm, rule B), 3 alarms (≈ 18k, 65k, 105k).
  - **Confirmed by real controller runs** (boosts change NB1's path):
    - **Boosted share:** A 9.6–9.7%, B 28.9–29.0%. Alarms land at the same steps as the offline simulation (A: all; B: the first alarm exactly, later ones within ≈ 650 steps).
    - **Calm-data cost vs the slow fade (0.4451):** A 0.4442 (−0.09 points), B 0.4429 (−0.22 points).
  - 🔍 **Alarms track the week's real events:** at a given λ they fire at nearly the same step in all 3 seeds (≈ 17–18k, 48k, 65k,
    88k, 105k, 127k, 148k), so they follow MIND's natural drift, not noise.
  - 🔍 **Alarm count is not monotonic in λ** (λ 219.9 gives 1 alarm, 274.2 gives 2): an early alarm's 20k-step boost can swallow a
    later one. The pre-stated "smallest λ" rule is applied as written.
  - 🔍 **NB1's surprise is slightly positive on average** (+0.00 to +0.06 per 10k block, seed 100): NB1 slightly *under*-estimates
    the arms it plays. The review expected a negative bias; it isn't there.
  - ⚠️ **Open (side-agent note):** the per-step threshold may not carry over to MIND-large unchanged. The same week has ≈ 9.9× the
    steps, and the base fade is 1/987k there. MIND-large must not be used to adjust it, so a fallback must be decided before the runs. *(Nov 20 audit: resolved — thresholds used unchanged, user Nov 18: report as is.)*
- 📄 *(Nov 18, Phase 6c step 2)* **Page 1954 read in full** (published JSTOR version; REFERENCES_VERIFICATION R9, C55–C58).
  - **It supports our threshold rule:** Page measures a detector by its average run length (A.R.L.). On good quality the A.R.L. is
    the cost of false alarms, which are unavoidable ("probability of one"). Page picks a scheme by fixing the A.R.L. on good
    quality and making detection fast on bad quality (§1.2, §5.2). That is our alarm budget on data without planted shifts.
  - **One-sided by design** (§2.1), as our drops-only `mode="down"`.
  - ⚠️ **Citation detail:** the Page-Hinkley form (deviations from a running mean, tolerance δ) is not in Page 1954. Page's CUSUM
    uses fixed scores chosen to drift down when all is well. We cite PH as Gama et al. (§3.2.1, App. A) and Page 1954 as the
    CUSUM origin.
- 📊 *(Nov 19, Phase 6c results: MIND-large, A and B × E3 + E4 × 10 seeds, 40 runs, 8 jobs; compute time not logged — the raw files show E4 finishing ≈ Nov 18 23:52)* Outputs: `results/phase6c_mind_{e3,e4}_*.csv`,
  `phase6c_mind_e4_{recovery,verdicts,table}.csv`, `figures/mind_e4_6c_{recovery,regret}.png`; log `results/phase6c_full.log`.
  - **Done-checks pass:** 40 runs complete and finite; E4 = E3 bit-for-bit for the first 300k steps in all 20 pairs.
  - **Clicks lost per planted shift** (mean ± SD; 2 × SE vs the slow fade):

    | | Shift 1 | Shift 2 | Shift 3 | Mean |
    |---|---|---|---|---|
    | NB1 | 3,443 | 5,544 | 6,180 | 5,056 |
    | Slow fade 1/987k | 2,552 ± 396 | 3,171 ± 214 | 3,794 ± 209 | 3,172 |
    | **A** | 1,910 ± 747 | 2,573 ± 230 | 1,888 ± 369 | **2,123** |
    | **B** | 1,932 ± 1,175 | 3,195 ± 622 | 1,884 ± 310 | 2,337 |

    - A loses **clearly fewer** clicks than the slow fade at all 3 shifts: −33% on average, and −58% vs plain NB1. The
      pre-registered verdicts vs the slow fade are trades / better / better: at shift 1 A has fewer total E4 clicks in the window
      (245,399 vs 245,801), so "trades performance for robustness" (corrected Nov 23 audit).
    - B is clearly better at shift 3 only; shifts 1 and 2 show no clear difference (pre-registered verdicts; corrected Nov 20 audit).
  - **Adaptation time** (R10):
    - NB1: 10.7k / 45.4k / 113k;
    - slow fade: 10.1k / 15.5k / 42.3k;
    - **A: 10.0k / 10.5k / 36.4k**;
    - B: 9.9k / 10.5k / 28.7k.
  - **Click rate:**
    - **E3 (real week):** A 45.79%, B 45.74% vs slow fade 45.965% and NB1 45.974% (mean of per-seed rates; the pooled rate
      45.96% appears elsewhere). That is −0.18 / −0.22 points, both **clear**
      (2 × SE ≈ 0.03).
    - **E4 (drift data):** A 45.47% = slow fade 45.47% (no clear difference); B 45.39% (−0.08, clear).
  - **Alarms on MIND-large** (λ from MIND-small, unchanged, R8):
    - A: 5.4 per E3 run, 5.5 per E4 run; boosted share 5.3% (target 10%).
    - B: 7.3 / 10.1 per run; boosted share 7–10% (target 30%).
    - The MIND-small calibration carried over **conservatively**, with fewer boosts than budgeted.
    - **C's call budget ≈ 7–10 LLM calls per run**, so −detector gets the same. *(Nov 20 audit: superseded — the LLM controller made ≈ 23.5 calls per run, and −detector got k = 13 looks from the rule in step 10.)*
  - **Reading against the pre-written claims (R3):**
    - **"The controller helps" is NOT met as written.** A loses clearly fewer clicks at every shift (verdicts trades / better /
      better) and adapts faster at shifts 2–3 (shift 1: 10.0k vs 10.1k, equal), but costs a
      clear 0.18 points on the real week. It is a **trade**: on the drift data overall it ties the slow fade.
    - The cost on E3 comes from boosts at **natural news events**: ≈ 5 alarms per E3 run, where the week has no planted shift.
    - This is exactly the gap the LLM is meant to close (6d): **keep A's shift gains while skipping the natural-event boosts.**
      (↪ *See the Nov 19 correction below: A's shift 1–2 gains were not from detecting the shifts.*)
      An informal bar for C: E3 clicks within noise of the slow fade (45.97%; 45.965% to 3 decimals, plain NB1 45.974%), and clicks
      lost per shift ≤ A's ≈ 2.1k. The pre-registered claim is R3 (plan phase-6c): "the LLM helps" if C does what "the controller
      helps" requires better than both rules versions, by verdict.
    - On MIND, B is no better than A: more alarms, more cost, same gain. Extra alarm sensitivity alone doesn't help the rules
      there. (↪ *Not on Forest: the sensitive rule loses clearly fewer answers than the strict one at drifts 2–3, at an extra
      normal-time cost of 1.24 points; §8 Forest RESULTS.*)
- 🔍 *(Nov 19, found in 6d planning; correction to the 6c reading above)* **Rule A never detected planted shifts 1 and 2.** The 6c
  done-check (§7 item 4: "alarm positions vs the shifts") was not carried out in 6c; done now from the saved runs
  (`results/raw/phase6c_mind_{e3,e4}/*.npz`, `alarm_steps`; shifts 300k / 1M / 1.5M from `configs/phase6c_mind_e4.yaml`).
  - **Seeds (of 10) with an alarm within 15k steps after each shift:**

    | | Shift 1 (300k) | Shift 2 (1M) | Shift 3 (1.5M) |
    |---|---|---|---|
    | A, E4 | 0 | 0 | 10 |
    | B, E4 | 3 | 7 | 8 (0–1k after) |
    | B, E3 (no planted shift) | 0 | 0 | 3 |

  - **A's E4 alarms sit at the same steps as on E3** (≈ 207k, 493k, 798k, 1277k), so they are natural events. A's first alarm came
    172–197k steps after shift 1 and 271–280k after shift 2. No boost was running at either shift, so none was blocked.
  - **Where A's shift-1/2 gains come from** (clicks lost vs the slow fade 1/987k, split at A's first alarm after the shift; 10-seed
    mean, SD of the per-seed difference):
    - Shift 1: before the alarm −87 (SD 199, noise); from the alarm on −555 (SD 588). The gain comes after the natural-event boost at ≈ 490k.
    - Shift 2: before the alarm −380 (SD 298); from the alarm on −218 (SD 150). About two-thirds of the gain comes before any alarm
      after the shift. Likely cause (not tested): A's natural-event boost at ≈ 798k left NB1 easier to retrain when the shift hit.
    - Totals match the 6c table (1,910 vs 2,551; 2,573 vs 3,171).
  - **Reading:**
    - A's advantage at shifts 1–2 is **not detection**. It comes from extra fading at natural events that happen to fall near the
      shifts. Only shift 3 is detected (3–7k steps after it).
    - The 1.5M shift sits near a natural event: B fires there on E3 in 3/10 seeds (two more just after 15k), so shift 3 is partly confounded.
    - The 6c line "the LLM must keep A's shift gains while skipping the natural-event boosts" partly conflicts with itself: with
      A's alarms, skipping the natural boosts would also remove most of A's shift-1/2 gains.
  - ⚖️ **Decision (user, Nov 19, 6d planning):** C keeps **B's alarms** (as the 6c plan said). B's is the only alarm stream that
    sees shifts 2 and 3 (0–3k steps after them). The LLM's job is to skip B's natural-event alarms. This also strengthens the
    "−detector" ablation: boosts on a fixed schedule may match A, since A's shift gains are mostly not detection.
  - User, Nov 19: "our analysis needs to go deeper." The 6c results are to be audited further in 6d (see `paper/plans/phase-6d.md`).
- 📊 *(Nov 19, Phase 6d step 0: audit of the 6c runs; `scripts/audit_6c.py`, saved runs only. **Paper only**: by plan D3 nothing
  here shapes the LLM's inputs or prompt.)* Totals match the 6c table exactly.
  - **Split at each rule's first alarm after the shift** (clicks lost, rule / slow fade, 10-seed means; SD of the per-seed difference):

    | Rule | Shift | Before the alarm | From the alarm on | Alarm delay |
    |---|---|---|---|---|
    | Sensitive alarm (B) | 1 | 909 / 998 (142) | 1,022 / 1,553 (1,100) | 3 seeds < 11k; 7 at 153–160k (natural event ≈ 455k) |
    | B | 2 | 840 / 1,002 (288) | 2,355 / 2,170 (488) | 7 seeds < 3.1k; 3 at 259–271k |
    | B | 3 | 515 / 866 (729) | 1,369 / 2,929 (797) | 8 seeds fast; 1 at 274k; 1 none |
    | Less sensitive alarm (A) | 1 | 1,294 / 1,380 (199) | 616 / 1,171 (588) | 172–197k (all late) |
    | A | 2 | 2,385 / 2,765 (298) | 188 / 406 (150) | 271–280k (all late) |
    | A | 3 | 399 / 431 (26) | 1,489 / 3,363 (349) | 2.6–7.4k |

  - **Natural alarms on the real week cost clicks almost every time.** Clicks gained (+) or lost (−) vs the slow fade over the 50k
    steps after each alarm:
    - B: 73 alarms, −348 ± 201 each, 0 helped / 73 hurt;
    - A: 54 alarms, −325 ± 176 each, 1 helped / 53 hurt.
    - These windows explain about half of each rule's whole-run deficit vs the slow fade (B ≈ 56%, A ≈ 49%; slight double counting
      where windows overlap). The rest builds up later.
  - **Natural events are shared across seeds:** ≈ 205k, ≈ 450–495k, ≈ 795k, ≈ 1.25–1.28M, ≈ 1.49–1.55M fire on nearly every seed.
  - **Reading:**
    - The rules' real-week cost comes from boosts at natural news events. Skipping them is worth roughly 330 clicks per alarm.
    - Only shift 3 shows a clear payoff from detection (≈ −1,560 to −1,870 after the alarm, both rules).
    - At shift 2, B's fast detections (7 seeds) did **not** help: after the alarm B lost 185 more clicks than the slow fade (10-seed mean; +364 over the 7 fast seeds alone). A
      single 1/20k boost right after the shift is not enough there; detection speed alone is not the bottleneck.
    - B's shift-1 gain comes mostly from late seeds whose boost fell on the natural event at ≈ 455k (diff SD 1,100).
- 📊 *(Nov 19, Phase 6d step 3: spike check, calm MIND-small, seeds 100–109; `configs/phase6d_spike_check.yaml`,
  `scripts/check_spikes.py` → `results/phase6d_spike_check_alarms.csv`. The sensitive alarm (λ 90.9) with a probe that never boosts.
  Descriptive only, D19.)*
  - **5.0 alarms per run with no boosts** (3 with the rule's boosts: boosts hide alarms), as the review predicted.
  - **Natural alarms are narrow.** Only 4.3 arms on average (median 3) are shown ≥ 30 times in the last 3k steps, since NB1
    concentrates on a few arms. Of those, median 0 turned clearly worse (max 2; mean share 14%).
  - **Natural alarms are not click-rate drops.** The recent click rate is not lower than before on average (median difference
    +0.005 in favour of recent; range −0.07 to +0.12). The alarm reflects NB1's surprise (mean drop 0.010), i.e. its estimates
    going wrong, not fewer clicks.
  - **How long natural drops last** (for prompt v3's [N]; steps from the alarm until the trailing 3k-step mean is back within 2 SE
    of before):
    - on the click rate: median 0, 90th percentile ≈ 14.0k, max 14.7k;
    - on the surprise (what the alarm watches; ad-hoc scratch run, same seeds): median 0, 75th percentile 5.3k, 90th 8.3k, max 8.7k;
    - none took longer than 15k.
    - The median of 0 means the drop is usually no longer visible in a 3k window when the cumulative Page-Hinkley test fires.
- ⚖️ *(Nov 19, Phase 6d step 4, user)* **Prompt v3 approved** (`llm/prompts/controller_v3.txt`, `controller_detector_v3.txt`):
  "some or all of what the learner knows"; the short-lived line now reads "It is often already over by the time the alarm fires,
  and usually passes within about 10,000 steps" (calm spike check: median 0; longest 8,671 steps on NB1's surprise, rounded up).
  The scheduled-check version says "Drops in the learner's predictions have two kinds of cause" (no alarm there).
- ⚠️ *(Nov 19, spike check, for the paper's limitations)* The breadth signal is thin: NB1 shows only ≈ 4 arms often enough to judge
  in 3k steps, so even a real shift can show at most a few arms "worse". The LLM will likely lean on the recheck (does the drop
  last?) more than on breadth. Not testable on shifted data under the firewall (D3).
- 📊 *(Nov 19, Phase 6d step 5: format + cost check; `configs/phase6d_format_check.yaml`, calm MIND-small seeds 100–103, Claude
  Haiku 5.5, prompt v3; `scripts/llm_report.py cost phase6d_format_high phase6d_format_medium`)*
  - **78 calls, all valid** (0 refusals, 0 schema misses), so no prompt change: **v3 frozen** (sha256 prefixes: controller
    `f2d35fd76df4`, scheduled `69f99adeef56`). Total $0.05 (plus a $0.0007 smoke call).
  - **Per call:** high effort 1,907 tokens in / 1,084 out, $0.0007, 6.5 s; medium 1,926 / 783, $0.0006, 5.2 s.
  - **Projection** (upper bound ≈ 34 calls per MIND-large run × 60 LLM runs ≈ 2,040 calls): whole project ≈ $3 on high *(Nov 20 audit: at the measured $0.00073 per call this was ≈ $1.50; actual: 1,726 calls over 80 runs, $1.73)*
    (≈ $2.60 on medium), against the $15 stop; ≈ 3–4 min of API waiting per MIND-large run.
  - Calm-data behaviour (descriptive; **not** used to choose, D14): every alarm was first rechecked; final actions were mostly
    no change. Boosts per run: high 1.0, medium 0.25.
  - ⚖️ **Effort = high for every LLM version** (user, Nov 19; D26), chosen on cost and time only.
- ⚖️ *(Nov 19, Phase 6d step 6: CLAIMS PRE-REGISTERED before any MIND-large LLM run; plan phase-6d.md §7.5, D21)*
  Compared with the better of the three rules (A, B, rule + recheck) on 10-seed, seed-paired differences (2 × SE = "clear"):
  - **"The LLM helps"** if the LLM controller (a) loses clearly fewer clicks per planted shift with no clear real-week (E3) drop,
    **or** (b) has clearly more E3 clicks with no clear rise in clicks lost per shift. Otherwise "matched" ("worse" if clearly
    worse on either).
  - **"The controller helps"** (6c R3, unchanged) if any controller loses clearly fewer clicks per shift than the slow fade with
    no clear E3 drop.
  - **Bar (descriptive):** E3 within 2 × SE of the slow fade (45.965%) and ≤ ≈ 2.1k clicks lost per shift.
  - **Power:** with 10 seeds, per-shift differences under ≈ 700 clicks will read "matched".
  - **Reported, not gates:** per-shift results; gains split at each version's first post-shift alarm; the E4 label table (an alarm
    is "natural" if the same seed's E3 run alarmed within ±3k steps); boosts, rechecks, calls per run; −detector vs the LLM
    controller; cost; repeat-check and Sonnet agreement.
- 🔍 *(Nov 19, Phase 6d step 7: rehearsal, MIND-small seed 100, trial shifts 50k/100k/150k; `phase6d_trial(_noshift)`;
  mechanics only, nothing chosen from it)* All outputs work: the shifted runs equal their calm twins bit-for-bit before 50k (the
  LLM's answers replayed from the cache), `make_recovery.py trial_6d`, and the label table. The calm twin was replayed entirely from
  the format-check cache (identical inputs). The LLM rechecked every alarm first, called most of them "unsure", and labelled the
  last shift "lasting" (boost 1/20k for 20k). Logged spend so far: $0.057.
- 🔍 *(Nov 19, Phase 6d build)* **Rules A and B reproduce bit-for-bit** after the 6d changes to `NeuralBandit1Ctrl` (MIND-small,
  seed 100: same rewards and alarm steps as `results/raw/phase6c_confirm_small`).
- 📊 *(Nov 19, Phase 6d step 9: MIND-large, rule + recheck (BR) and the LLM controller (C) × E3 + E4 × seeds 0–9, 40 runs,
  8 jobs; `results/phase6d_mind_{e3,e4}_*.csv`, `phase6d_mind_e4_{recovery,table,labels}.csv`, `figures/mind_e4_6d_*.png`,
  answers in `results/llm_cache/phase6d_C_{e3,e4}/`)*
  - **Done-checks:** 40 runs complete and finite; E4 = E3 bit-for-bit before 300k in all 20 pairs (LLM answers replayed).
  - **Cost:** 471 calls (≈ 23.5 per run), all valid, $0.33; 5.9 s per call. Project spend so far $0.38 of the $15 stop.
  - **E3 click rate** (real week; seed-paired difference vs the slow fade 45.965%, ± 2 SE):
    - A 45.790 (−0.175 ± 0.020); B 45.742 (−0.223 ± 0.028);
    - **BR 45.874 (−0.091 ± 0.013); LLM 45.881 (−0.084 ± 0.028)**: the recheck halves the rules' real-week cost, but it is still clear.
  - **Clicks lost per shift** (10-seed means): slow fade 2,552 / 3,171 / 3,794; A 1,910 / 2,573 / 1,888; B 1,932 / 3,195 / 1,884;
    **BR 2,424 / 2,467 / 3,180; LLM 2,087 / 2,760 / 2,965** (mean per shift: A 2,123, BR 2,690, LLM 2,604).
  - **Seed-paired, LLM minus each** (clicks lost at shifts 1 / 2 / 3; E3 points; "clear" = beyond 2 SE):
    - vs slow fade: −465 / −412 / −829, all clear; E3 −0.084, clear.
    - vs A: +177 / +187 / **+1,077 clear**; E3 **+0.091 clear**.
    - vs B: +155 / −435 / **+1,081 clear**; E3 **+0.139 clear**.
    - vs BR: −337 / +293 / −214, none clear; E3 +0.007, not clear: **the LLM and the no-LLM recheck rule are indistinguishable.**
      ↪ *Update (Nov 23, Phase 6g replication on fresh seeds 10–19): the same LLM was **clearly better** than the rule at shift 3
      (−334 ± 273 clicks lost) and in normal weeks (+763 ± 445 clicks per week); same direction as here. This verdict (tie) stays
      the pre-registered one; see "Phase 6g MIND-large RESULTS" in §8 for the side-by-side table and paper wording.*
  - **Adaptation time** (R10): LLM 9.7k / 10.7k / 37.1k; BR 10.1k / 10.0k / 30.7k; slow fade 10.1k / 15.5k / 42.3k.
  - **What the LLM did** (E4 label table, first looks; "natural" = the same seed's E3 run alarmed within ±3k):
    - Shift 1: 10 alarms, all no change (3 short-lived, 7 unsure).
    - Shift 2: 8 alarms, 4 boosted (3 labelled lasting).
    - Shift 3: 9 alarms, 7 boosted (7 lasting).
    - Natural: 127 alarms, 31 boosted (24%), 96 no change. Labels mostly "unsure" (377 of 471 answers).
    - It rechecked about every first look (228 rechecks), as on calm data.
  - **Reading against the claims written in advance (step 6):**
    - **"The LLM helps": NOT met.** Against BR it is "matched" on every number. Against A and B it is clearly better on the real week
      but clearly worse at shift 3, which by the pre-registered wording is "worse" (clearly worse on one). ⚠️ The plan does not say
      which rule is "the better of the three" when they trade off; reported against each.
    - **"The controller helps": NOT met** by any version: every controller loses fewer clicks per shift than the slow fade on average (clearly at every shift only for A; per the pre-registered verdicts B, BR and the LLM are not clear at shift 1, and B not at shift 2),
      but every one has a clear real-week drop (smallest: the LLM, −0.084, and BR, −0.091).
    - **Bar not met:** E3 is not within noise of the slow fade, and clicks lost per shift (2,604) is above ≈ 2.1k.
    - What the result does show: the **recheck** (waiting 3k steps before boosting) is what halves the rules' real-week cost, and
      the LLM's judgement adds nothing measurable on top of it. The price is shift 3, where the rules' immediate boost after a fast
      detection paid off (the audit: only shift 3 rewarded detection).
- ⚖️ *(Nov 19, after the 6d results; user: "lets do the llm improvements later")* **Deferred: an improved LLM controller ("v2").**
  ↪ *Update (Nov 20): approved by the professor and scheduled after Forest Cover (see §5, Nov 20). Now called "the LLM with category
    check", to avoid a clash with 6e's prompt files, which are also named v2.*
  Diagnosis: the LLM's inputs cannot separate a news spike from a shift (NB1 shows ≈ 4 categories at a time), so it answered
  "unsure" 80% of the time and matched the no-LLM recheck rule. Candidate changes, each from a reason rather than from E4 scores:
  (1) a "check other categories" action: a short exploration burst so the LLM can see whether many arms broke (exploration never
  trains NB1, so it only measures; it costs clicks); (2) the drop's shape over time (e.g. ten 1k-step blocks of surprise);
  (3) feedback on its own earlier decisions in the run; (4) the ≈ $1 Sonnet agreement check, which shows whether a stronger model
  judges differently on the same inputs. Rules if done: the current result stays the pre-registered main finding; v2 is disclosed
  as designed after seeing the results and tested on fresh MIND-large seeds 10–19.
- 📊 *(Nov 19, Phase 6d step 11: repeat and Sonnet agreement checks; `scripts/llm_report.py repeat`, samples drawn with seed 0
  from the LLM controller's E3 answers, i.e. natural alarms only)*
  - **Repeat check (Haiku 5.5, high, 20 saved questions asked again):** same action 19/20. The LLM's decisions are stable even
    though temperature cannot be fixed.
  - **Sonnet 5.5 agreement (same prompt, inputs and effort; 50 questions):** same action 35/50 (70%), $0.34.
    - The disagreements are almost all where Haiku asked to recheck: Sonnet went straight to no change in 13 of those 27.
    - Final boost-or-not decisions agree closely: Haiku boosted 3 of 50, Sonnet 1.
    - Sonnet is more decisive: it labelled 32 of 50 "short-lived" (Haiku mostly "unsure"). On these real-week alarms that is the
      right label, but this sample has no planted shifts, so it says nothing about how Sonnet would treat a real shift.
  - Reading: a stronger model changes the *style* (fewer rechecks, more confident labels) more than the *decision*. Mostly
    consistent with "the bottleneck is the information, not the model" (see the deferred v2 entry).
- ⚖️ *(Nov 19, Phase 6d step 10)* **−detector schedule:** k = 13 looks per run (the LLM controller's mean first looks over its 20
  E3 + E4 runs: 13.15), one look every 2.04M / 13 = 156,923 steps from a per-seed random first look in [3k, 3k + 156,923).
- 📊 *(Nov 19, Phase 6d step 10: −detector = the LLM on a fixed schedule, no alarm; `phase6d_detector_{e3,e4}`, 20 runs,
  ≈ 9 min per batch of 10; answers in `results/llm_cache/phase6d_det_{e3,e4}/`)*
  - **Done-checks:** 20 runs finite; E4 = E3 bit-for-bit before 300k in 10/10; 13 scheduled looks per run, none skipped.
  - **Cost:** 354 calls, all valid, $0.20; 4.9 s per call. Project spend so far $0.94 of the $15 stop.
  - **What it did:** it almost never boosted (0.2 boosts per E3 run, 0.4 per E4 run, counting replayed answers): 236 no change, 113 rechecks, 5 boosts (unique LLM answers); labels
    mostly "unsure" (249) or "short-lived" (101), "lasting" 4.
  - **Results:** E3 45.959% (vs slow fade −0.006 ± 0.008, not clear). Clicks lost per shift 2,484 / 3,088 / 3,698, i.e. close to
    the slow fade (2,552 / 3,171 / 3,794; only shift 3 clearly better, −97 ± 81). Adaptation time 10.0k / 14.8k / 42.2k.
  - **Seed-paired, scheduled minus the LLM controller:** shifts +397 (not clear) / **+328 clear / +732 clear**; E3 **+0.078
    clear**. So without the alarm the LLM behaves like the plain slow fade: it keeps the real week's clicks but loses the shift gains.
  - **Reading (the ablation's answer):** the **alarm is what makes the controller act at the right moments**. At 13 evenly spaced
    looks the LLM rarely saw a reason to boost; the alarm-triggered LLM boosted after shifts 2 and 3 (7 of 9 alarms at shift 3).
    The alarm's cost is the real-week boosts at natural events. Consistent with Liu, Lee & Shroff 2018 (alarm-triggered beats
    always-on forgetting; ⏳ verification pending) and against Poenaru-Olaru et al. 2024 (blind periodic retraining often won; ⏳
    pending) — in our setting the
    scheduled version adds nothing over the base fade.
- 🔍 *(Nov 19, why the scheduled LLM almost never boosted; from its saved inputs and answers)*
  - **Timing:** with 13 looks about 157k steps apart, a look lands soon after a shift only by chance. Of 30 shift instances
    (10 seeds × 3), only 7 had a look within 30k steps after the shift, and 3 within about 10k.
  - **Mostly calm moments:** only about 6% of scheduled first looks showed a surprise drop above 0.02, against 53% of alarm-triggered
    looks. Mean arms worse: 0.14 vs 0.74 (unique answers). The LLM correctly saw "nothing wrong" and did nothing.
  - **Near-miss looks found NB1 already adapting:** e.g. 3.8k steps after shift 1, "no drop: mean surprise near zero"; only one
    look (2k steps after shift 2) saw the stale arm and boosted.
  - So the scheduled LLM wasn't failing to judge; it was usually looking at the wrong moments. The alarm's value is timing.
- 📊 *(Nov 19, Phase 6e build + format check; `configs/phase6e_format_check.yaml`, calm MIND-small seeds 100–103)*
  - **Build:** exploration periods reuse the boost path (alarm paused, PH restarted after); NB1's Eq. 1 weight held at its base-γ
    value while γ is raised (E12); `explored_share` in the new versions' summary. The 6c rules and the 6d LLM controller reproduce
    bit-for-bit (6d replayed from its cache with live calls blocked). Tests: 142.
  - **Format check:** 69 calls, all valid; $0.06; 8.2 s per call (slightly longer prompts and answers than 6d). **Prompts v2 frozen**
    (sha256 prefixes: explore `c70440784148`, no-forgetting `81abf02469d1`). Project spend so far $1.00.
  - Calm-data behaviour (descriptive, not used to choose anything): full model + exploration set "explore more" on 2 of 38 answers
    and boosted forgetting 3 times in 4 runs; exploration only chose an exploration period 8 times in 4 runs. Calm click rate:
    44.40% (+ exploration) and 43.85% (no forgetting), vs ≈ 44.5% for the slow fade on these seeds.
- ⚖️ *(Nov 19, Phase 6e step 4: CLAIMS PRE-REGISTERED before any MIND-large 6e run; plan phase-6e.md §7.4, E8, E13)*
  Seed-paired 2 × SE = "clear"; per shift, never averaged; MIND-large E3 + E4, seeds 0–9.
  - **"A component contributes"** if the version without it, against the full model (the 6d LLM controller), is clearly worse
    (clearly more clicks lost at ≥ 1 shift, or clearly fewer real-week clicks) and clearly better on neither. **"No clear effect"**
    if neither. **"Removing it helps"** if the version without it is clearly better on one and clearly worse on neither.
  - **Adaptive exploration** (the run *with* it is new): "contributes" if full model + exploration is clearly better than the full
    model by the same rule; reported as "adding it helps (not adopted)" (E7).
  - **Forgetting** ("forgetting replaced by exploration"): headline = full model + exploration vs exploration only, no forgetting;
    also full model vs exploration only, and plain NB1 vs slow fade.
  - **Expected in advance:** exploration only, no forgetting should be clearly worse, since exploration never trains NB1 (≈ 140
    clicks per 3k-step look and ≈ 2,400 per 50k-step period at γ 0.2).
  - Power: differences under ≈ 700 clicks per shift read "no clear effect"; about 8 comparisons, so a "clear" result can occasionally
    be chance.
- 🔍 *(Nov 19, Phase 6e step 5: rehearsal, MIND-small seed 100, trial shifts; mechanics only)* All outputs work. Both new versions
  equal their calm twins bit-for-bit before 50k; `make_recovery.py trial_6e` runs. Clicks lost at the 3 trial shifts:
  - full model + exploration: 380 / 162 / 1,500 (the full model: 272 / 230 / 1,561);
  - exploration only, no forgetting: 318 / 2,238 / 3,613, not recovered within the window at shifts 2 and 3, as expected.
  - Spend so far $1.01.
- 📊 *(Nov 19, Phase 6e results: MIND-large, full model + exploration and exploration only (no forgetting) × E3 + E4 × seeds
  0–9, 40 runs; `results/phase6e_components.csv`, `phase6e_mind_e4_{recovery,table}.csv`, `figures/mind_e4_6e_*.png`; answers in
  `results/llm_cache/phase6e_{e3,e4}_{explore,noforget}/`)*
  - **Done-checks:** 40 runs finite; E4 = E3 bit-for-bit before 300k in 20/20. Cost: 901 calls, all valid, $0.73. Project spend
    so far $1.73 ($1.735) of the $15 stop.
  - **E3 click rate:** full model 45.881%; + exploration 45.847%; exploration only 45.833%.
  - **Clicks lost per shift** (1 / 2 / 3): full model 2,087 / 2,760 / 2,965; **+ exploration 2,430 / 3,197 / 3,296**;
    **exploration only, no forgetting 6,214 / 7,168 / 7,555**. That is worse than plain NB1 (3,443 / 5,544 / 6,180): the exploration
    periods cost clicks and teach NB1 nothing. Adaptation time, exploration only: 10.7k / 54.9k / 112.9k.
  - **How often the LLM explored:** + exploration chose "explore more" 0.7 times per E3 run and 3.0 per E4 run (it boosted
    forgetting 2.9 / 4.8 times). Exploration only chose an exploration period 3.6 / 8.0 times per run (per run, counting replayed answers: 67 × 20k, 34 × 10k, 15 × 50k; unique LLM answers: 57 / 32 / 15).
  - **Component table** (seed-paired, A minus B; clicks lost at shifts 1 / 2 / 3 and E3 click rate; "clear" = beyond 2 SE):
    - **Forgetting** (headline: exploration only − full model + exploration): +3,784 / +3,971 / +4,260 clicks lost, all clear;
      E3 −0.0001 (−0.01 points), not clear → **forgetting contributes** (as expected in advance). Against the full model: +4,127 / +4,409 / +4,590,
      all clear, and E3 −0.05 points, clear. Plain NB1 − slow fade: +891 / +2,372 / +2,386, all clear; E3 not clear.
    - **Adaptive exploration** (+ exploration − full model): +343 (not clear) / **+438 clear** / +330 (not clear); E3 −0.03 points,
      not clear → **does not contribute**: adding it is clearly worse at shift 2 and better nowhere. Not adopted.
    - **Alarm** (LLM on a schedule − full model): +397 (n.c.) / +328 clear / +732 clear; E3 +0.08 points clear → the alarm buys
      shift gains at a real-week cost (a trade: neither "contributes" nor "no effect" by the strict rule; reported as a trade).
    - **LLM's judgement** (wait-and-recheck rule − full model): none clear → **no clear effect**.
    - **Controller as a whole** (slow fade − full model): +465 / +412 / +829 all clear; E3 +0.08 points clear → also a trade: the
      controller recovers faster at every shift but costs 0.08 points on the real week.
  - **Reading:** every component of the final model was measured. Forgetting is what makes NB1 adapt, by a wide margin.
    Exploration cannot replace it (NB1 never learns from exploration plays) and does not help on top of it. The alarm and the
    controller trade real-week clicks for faster recovery. The LLM's own judgement adds nothing over a simple recheck rule.
- 📊 **Test counts:** Forest full model (Nov 22–23): 150 (`pytest --collect-only`). Phase 6e build + review: 142. Phase 6d build + review: 134 (summary/recheck/schedule/rule + recheck/cache/refusal/spend stop, fake API client). Phase 6c build + review: 121 (code-review fixes: invalid decisions count as no change; controllers are named
  and the boost is a config param, so both are in the saved-run key; no-change alarms are logged as NaN). Phase 6b part 2: 111 (approximate, see the 6b part 2 build entry). Phase 6b: 99. Phase 6a: 91. Phase 5d: 82. Phase 1: 18; Phase 4: 57; Phase 5b: 73 (incl. the permanent 5k-step Forest Cover
  exact-match test).
- 🔍 *(Phase 3–4)* Overflow-safe sigmoid (`scipy.special.expit`), so even ×1,400 updates can't overflow;
  `check_finite` extended in Phase 4 to look inside the committee's stacks and EXP3s (fixes the Phase 3
  review warning above). Committee layout: NB2/NB3's 15 models live in 5 `MLPStack`s (one per C, 3 λ each);
  one gate applies to all models, so `MLPStack.update` is unchanged.
- ⚖️ *(Nov 15, Phase 2 D8; Phase 5 Q1–Q2)* **Git policy:** commit summary CSVs and figures; per-step rewards
  go to gitignored `results/raw/`; no MIND data (raw or processed) in git (MSR license).
- ⚖️ *(Nov 15, Phase 3 D9)* PyTorch stays out of requirements.txt: the one-time gradient cross-check ran in a
  temporary `uv run --with torch` environment.
- 🔍 **Environment:** Python 3.11.4 in `.venv` (uv), pinned requirements (scikit-learn 1.9.1, numpy 2.4.6,
  pandas 3.0.5 …), pytest with pythonpath=.; folder layout follows course slide 71.
- 📝 **Workflow (methodology slide):** each phase = plan to zero open questions (asked one by one, every
  setting sourced) → build (Sonnet for routine code; Opus for NB1/2/3, EXP3, gating) → verify → `/simplify`
  → `/code-review` → report → user commits. Phase 4 added a stop after the build for the user to read the
  code, then a 200k-step short check before the full runs. Data-dependent plans get a data-review stop
  (Phase 5).

- 🔍 *(Nov 20, final data audit)* Every number in README, CLAUDE.md, this log, the 6c–6e plans, REFERENCES_VERIFICATION and the
  project memory was rechecked against `results/` (≈ 915 claims). All E3 rates, clicks lost per shift, component verdicts, LLM costs and
  the repeat/agreement checks hold. Fixed in place, each marked "Nov 20 audit" where the text is historical: spend $1.73 (not $1.74);
  NeuralUCB 41.7%; B vs the slow fade clear only at shift 3; "best" claims scoped to the controllers; the γ check disclosure (seed-paired,
  γ = 0 is ≈ 0.05 points better; not rerun); about 30 smaller numbers, stale notes and as-built differences in the 6d/6e plans.
  Claims with no saved data (one-off timings, torch checks, the surprise-duration run) are left as written.

- ⚠️ *(Nov 20, open decision for 6f; user asked to record it)* **Two "clearly better" tests give different answers.** Both use
  2 × SE, but the older phases and the `*_verdicts.csv` files (pre-registered in Phase 5d) compare the two groups of 10 runs as a
  whole (unpaired), while 6d/6e compare each seed's run with the same seed's run of the other version (seed-paired), which gives a
  much smaller error bar. They disagree on some results, e.g. the 6c γ check (unpaired: no difference; paired: γ = 0 clearly better)
  and the LLM controller vs the slow fade at shift 1 (verdict file: no clear difference; paired: clearly better).
  **Recommendation (not yet decided):** use the seed-paired test everywhere in 6f and the paper — a seed fixes the data order and the
  starting weights for every version, so paired is the right test, and 6d/6e already pre-registered it. Because Phase 5d
  pre-registered the unpaired rule, the paper states the switch and includes a small table of every verdict that flips. Decide when
  planning 6f.
- ⚠️ *(Nov 23, open items for 6f from the Forest full-model runs)*
  - **Which test:** the paired and unpaired tests agree on every Forest claim verdict (one descriptive row flips), so the choice
    changes no Forest claim (MIND only).
  - **Figure wording:** `forest_full_e2_recovery.png` (and `forest_e2_recovery.png`) label the y-axis "shifted / no-shift click
    rate", MIND's wording. On Forest it is the correct-answer rate; relabel in 6f. The legend's line styles also don't match
    (Random is drawn solid but listed dashed).
  - **Figure 1** (`figure1.png`) now plots all five full-model versions next to the baselines. 6f decides whether the paper's
    Figure 1 shows all of them or only the full model and the slow fade.
  - **Boost-size follow-up on Forest** (plan F4, ≈ half a day, descriptive only): decided Nov 23 (user) — **skipped**. Boost size was
    never varied (every rule boost is 1/20k × 20k, and the LLM chose the 20k boost for 22 of its 25 boosts, 10k for the other 3). The results show that timing,
    and whether to boost at all, matter; they say nothing about size.
  - **The primary question's wording:** decided Nov 23 (user) — gain + cost + break-even (§5, "How the paper states and judges
    the primary question").
  - **Fading on NB2:** decided Nov 23 (user) — **future work**, not run (time; Nov 29 target). Paper line: "forgetting was tested
    on NB1, the fastest-adapting learner; slower committees like NB2 may benefit more".
  - Entry order: this Nov 23 entry sits above the Nov 22 calibration and pre-registration entries below (written later).
  - **Which recovery time to quote** (from the dip or from the drift): as for MIND.

- 📊 *(Nov 22, Forest Cover full model: calibration on STATIONARY Forest only, held-out seeds; plan `forest-full-model.md` steps 2–6.
  No drift run and no LLM call yet.)*
  - **Reproduction check:** the fade class (ρ 0) and the controller class (ρ 0, alarm never fires) reproduce the first 300k steps of
    `phase3_drift/NB1_seed0` bit for bit.
  - **MIND spike re-check (validates the [N] script):** alarm steps identical to `phase6d_spike_check` in 10/10 seeds; all 50 rows of the
    old table identical; surprise dip median 0, 75th 5,305, 90th 8,317, max 8,671 (the logged scratch-run numbers) → [N] 10,000 and
    the "already over" sentence, as in prompt v3.
  - **Base fade (F2, MIND's rule):** whole-run stationary accuracy, 3 seeds: NB1 79.07%; 1/100k 73.68; 1/250k 75.82; 1/500k 77.06;
    **1/1M 78.04 (picked)**. Every fade has a clear stationary cost on Forest (1/1M −1.03 ± 0.43 points seed-paired; last 100k 80.0 vs
    81.9%), unlike MIND (slow fade −0.009 points): NB1 keeps improving on stationary Forest for the whole run.
    (`results/forest_full_fade_cal_summary.csv`)
  - **Start-up alarm → 23k warm-up (user, F3b):** the first replay showed one alarm in the first ~3,000 steps of every run (steps
    520–2,949, every λ from 30.2 to 426.5), NB1's start-up learning; MIND never had one. PH now ignores the first 23,000 steps.
  - **Thresholds (F3, warm-up replay):** strict **λ 37.6** (boosted ≤ 0.9%), sensitive **λ 30.2** (≤ 10.7%), unchanged by the warm-up;
    sharp cliff (λ 24.2: 32–43 alarms). Real-run confirmation with boosts: strict 0/0/1 alarms (0–0.9% boosted), sensitive 4/5/4
    (3.6–4.4%), both within budget. Stationary accuracy of the rules: strict 77.84%, sensitive 76.45% (vs slow fade 78.04%).
    (`results/forest_full_measure.csv`, `forest_full_measure_confirm_runs.log`)
  - **Spike check (F7):** sensitive alarm, warm-up, a probe that never boosts, seeds 100–109: 10 alarms per run (5–15). Surprise dips
    are tiny: median 0, max 343 steps (correct-rate dips max 623), none left unrecovered (5 alarms fell in the last 100k steps and are flagged censored in the CSV, all recovered at 0 steps) → **[N] = 5,000** (the rule's minimum) and the
    "already over" sentence **kept**. Natural alarms are not accuracy drops (median correct-rate change 0.000). NB1 plays only 3–5 of
    the 7 classes ≥ 30 times per 3k window (mean 4.3): the same breadth limit as MIND (input for the "LLM with category check" plan).
    (`results/forest_full_spike_check_alarms.csv`)
  - **Speed (runs per hour, measured):** 2 jobs 14.3, 3 jobs 16.5, 6 jobs 7.6, 8 jobs 12–16 → main runs use **3 parallel jobs**.
    The Desktop folder is iCloud-synced and Spotlight-indexed; probably part of the slowdown (user: leave as is).
  - **Prompt** `llm/prompts/controller_forest_v1.txt` (sha256 78dd2625e415400d…): v3 with domain words swapped only (word diff), [N] =
    5,000, "already over" kept. Cost projection: ≈ 10 alarms × 2 looks × 20 full-model runs + format check + rehearsal ≈ 420 calls
    × $0.0009 ≈ $0.38 (Haiku alone ≈ $0.31); project total ≈ $2.1 of the $15 stop.

- ⚖️ *(Nov 22, Forest Cover full model: claims PRE-REGISTERED before any main run; plan `forest-full-model.md` F9–F10, rev. 4)*
  - **Settings found (stationary Forest only):** base fade 1/1M; warm-up 23,000; strict λ 37.6, sensitive λ 30.2; boost 1/20k × 20k;
    prompt `controller_forest_v1` (sha256 78dd2625e415400d…, user-approved Nov 22). Configs `forest_full_{stationary,drift}.yaml`, seeds 0–9.
  - **Format check + rehearsal:** 9 LLM calls, all valid, 0 dataset-name hits, $0.005; every rehearsal pair identical before its first
    drift; recovery and claims code ran end to end (one seed, not used for anything). Disclosure: the format check itself produced
    only 1 answer (seed 100, alarm at 247,938; seed 101 had no alarm in 500k), the other 8 came from the rehearsal, so the
    pre-run answer check rests on 9 answers.
  - **Test:** 10-seed seed-paired differences, 2 × SE = clear. "Answers lost" = correct answers lost per drift window vs the same
    method's stationary run; "stationary accuracy" = whole-run accuracy. Every drift claim must hold at **each of drifts 1, 2, 3**;
    drift 4 (250k) reported only. Output: `results/forest_full_e2_paired.csv` (make_recovery.py forest_full).
    1. **Forgetting alone fixes NB1's stalling** if the slow fade loses clearly fewer answers than NB1 at each of drifts 1–3.
    2. **The full model beats X** (NB1, NB2, NB3, LinUCB, each) if "better" at each of drifts 1–3: clearly fewer answers lost **and** no
       clear drop in total correct answers in the window; fewer lost but clearly fewer total = "trades performance for robustness".
    3. **Stationary cost:** each version vs plain NB1 and vs the slow fade: clear drop / no clear difference / clear gain.
    4. **"The LLM helps"** if, against each of the three no-LLM rules, (a) clearly fewer answers lost at each of drifts 1–3 with no clear
       stationary drop, or (b) clearly better stationary accuracy with no clearly larger loss at any of drifts 1–3. "Worse" if clearly
       more lost at any of drifts 1–3 or a clear stationary drop; otherwise "matched".
    5. Strict vs sensitive alarm; boost-every-alarm vs wait-and-recheck: descriptive only.
    **"The controller helps"** if any of the four controllers loses clearly fewer answers than the slow fade at each of drifts 1–3 with no
    clear stationary drop (a multiple comparison, disclosed). Also reported: the unpaired Phase 5d verdict file, the 95% stopwatch (both
    kinds), and the rough Phase 4 measure for the side-by-side with the paper's 75k–350k (about NB2/NB3). 6f's test choice changes
    only tables, never these claims.
  - **Power (saved runs):** 2 × SE of answers lost per drift (1 / 2 / 3): NB1 8.9k / 44.6k / 41.5k, NB2 6.1k / 9.4k / 8.5k; a claim
    against NB1 at drifts 2–3 needs ≈ 40k+ fewer answers lost.
  - **Expected in advance:** on stationary Forest every fade costs accuracy (calibration: 1/1M −1.03 points), so the slow fade and every
    controller will likely show a clear stationary drop vs plain NB1; "the controller helps" is judged vs the slow fade, not NB1.

- 📊 *(Nov 23, Forest Cover full model RESULTS: E1 stationary + E2 class rotation, 5 versions × 10 seeds (0–9) × 2 = 100 runs,
  2.25M steps; baselines = the saved Phase 2–4 runs, same seeds and data order. Plan `forest-full-model.md` step 12–13. Files:
  `results/forest_full_e2_{paired,recovery,verdicts,rough}.csv`, `forest_full_{stationary,drift}_summary.csv`,
  `results/forest_full_drift_labels.csv`, figures `forest_full_e2_recovery.png` and `figure1.png` (regenerated, now with the 5 versions).)*
  - **Checks:** all 100 runs complete, rewards finite; every drift run identical to its stationary twin for the first 500k steps
    (50/50); LLM 305 calls (165 stationary, 140 drift), 0 invalid answers, **0** reasons naming a dataset term (F6 search);
    LLM cost $0.159 for the main runs, project total **$1.899** of the $15 stop. Time: 22:22 → 03:50 (≈ 5.5 h, ≈ 18 runs/h,
    3 jobs; 8–10 min per run).
  - **Main table** (10-seed means; "lost" = correct answers lost in the drift window vs the same method's stationary twin;
    windows 500k, drift 4 = 250k):

    | Version | Lost d1 | Lost d2 | Lost d3 | (d4) | Stationary acc. (whole run) | Drift acc. (whole run) | Last-100k stat. / drift |
    |---|---|---|---|---|---|---|---|
    | NB1 | 38.3k | 109.9k | 152.9k | 77.5k | 79.19% | 62.36% | 81.97 / 54.02% |
    | NB2 | 31.2k | 46.0k | 47.4k | 40.7k | 78.25% | 70.90% | 80.81 / 69.28% |
    | NB3 | 40.2k | 48.0k | 48.8k | 33.6k | 69.67% | 62.09% | 72.51 / 64.41% |
    | LinUCB | 201.3k | 188.4k | 163.0k | 129.7k | 71.91% | 41.58% | 71.94 / 27.69% |
    | Slow fade only (1/1M) | 34.5k | 52.6k | 65.0k | 57.5k | 78.05% | 68.74% | 80.06 / 62.24% |
    | Strict alarm, boost every time | 23.2k | 24.9k | 26.6k | 21.8k | 77.71% | 73.42% | 79.57 / 75.24% |
    | Sensitive alarm, boost every time | **18.7k** | **19.5k** | **19.1k** | **19.2k** | 76.47% | 73.08% | 76.69 / 74.87% |
    | Sensitive alarm, wait and recheck | 23.4k | 29.3k | 48.5k | 24.6k | 78.05% | 72.46% | 80.06 / 75.38% |
    | Sensitive alarm, LLM decides (full model) | 23.5k | 47.4k | 50.5k | 31.1k | 78.05% | 71.28% | 80.06 / 74.94% |

    (Whole-run accuracies computed from the raw runs; last-100k = the paper's metric, from the summary files. On stationary Forest the
    recheck rule and the LLM never boosted, so they equal the slow fade exactly.)
  - **Pre-registered claims** (seed-paired, 2 × SE, each at drifts 1, 2, 3; `forest_full_e2_paired.csv`):
    1. **Forgetting alone fixes NB1's stalling: NOT MET.** Slow fade vs NB1, answers lost: d1 −3.9k ± 14.1k (no clear difference),
       d2 −57.2k ± 43.5k (clearly fewer), d3 −87.9k ± 42.6k (clearly fewer); d4 −20.0k ± 38.0k. It fixes the stalling at the later
       drifts (where NB1 stalls) but not at drift 1, where NB1 has not stalled yet.
    2. **The full model beats the paper's methods: beats NB1 and LinUCB; does NOT beat NB2 or NB3.**
       - vs NB1: "better" at d1 / d2 / d3 (−14.9k ± 10.3k, −62.5k ± 45.4k, −102.4k ± 45.0k) and d4.
       - vs LinUCB: "better" at every drift (−178k, −141k, −113k, −99k).
       - vs NB2: "better" at d1 (−7.7k ± 6.4k) and d4; **no clear difference** at d2 (+1.3k ± 25.2k) and d3 (+3.1k ± 27.2k).
       - vs NB3: "better" at d1 (−16.7k ± 4.0k); no clear difference at d2 (−0.7k ± 25.5k), d3 (+1.6k ± 33.3k), d4.
       - The wide error bars at d2–d3 come largely from two outlier seeds of the full model (seed 0 at d2, seed 7 at d3; see "Why
         the LLM falls short" below), plus NB2's/NB3's own bad seeds (seed 6 at d2; NB3 seed 8 at d3). Without the full model's
         outlier, vs NB2: d2 −8.3k ± 18.0k, d3 −10.2k ± 6.2k.
       - Normal times (stationary whole-run accuracy, same table): vs NB1 −1.14 ± 0.13, **vs NB2 −0.20 ± 0.16 (clear drop)**, vs NB3
         +8.38, vs LinUCB +6.14. On the last-100k metric: vs NB1 −1.92 ± 0.07, vs NB2 −0.75 ± 0.38.
       - The d1 win over NB2 is marginal (−7.7k ± 6.4k, 1.2× the margin).
    3. **Stationary cost** (whole-run accuracy, points):
       - vs plain NB1, all clear drops: slow fade, recheck rule and LLM −1.14 ± 0.13; strict −1.48 ± 0.35; sensitive −2.72 ± 0.27.
         On the paper's last-100k metric (not pre-registered, computed from the same runs) the drops are larger: −1.92 ± 0.07,
         −2.40 ± 0.37, −5.28 ± 0.51. NB1 keeps improving on stationary Forest to the end of the run (per-250k accuracy 72.6% → 81.9%),
         and forgetting holds it back more the longer the run.
       - vs the slow fade: LLM and recheck rule 0.00 (identical runs); strict **−0.35 ± 0.30 (clear drop, barely)**; sensitive
         −1.58 ± 0.33 (clear drop).
       - Expected in advance (logged before the runs): every fade costs accuracy on stationary Forest.
    4. **"The LLM helps": NOT MET** (it must hold against each no-LLM rule):
       - vs strict boost-every-alarm: **helps by route (b)** — clearly better stationary accuracy (+0.35 ± 0.30, **marginal**: the
         same number as strict vs slow fade) with no clearly larger loss at any of d1–3 (+0.3k ± 6.6k, +22.5k ± 25.0k,
         +23.9k ± 29.4k). The stationary gain holds by construction: the LLM never boosted on calm data. At d4 (reported only) the LLM
         loses clearly more: +9.2k ± 7.9k.
       - vs sensitive boost-every-alarm: **worse** — clearly more lost at d2 (+27.9k ± 25.7k) and d3 (+31.4k ± 30.0k), both just past
         the line; d1 +4.8k ± 8.0k (no clear). It has clearly better stationary accuracy (+1.58 ± 0.33), but the pre-registered rule
         says "worse" if clearly more is lost at any of d1–3. d4: +11.9k ± 8.5k (also clearly more).
       - vs wait and recheck: **matched** (d1 +0.0k, d2 +18.0k ± 26.6k, d3 +2.0k ± 42.1k; d4 +6.4k ± 7.9k; stationary identical).
    5. **Descriptive** (no verdict):
       - Strict vs sensitive, both boosting on every alarm: sensitive loses fewer (in sensitive's favour: d1 −4.5k ± 5.2k not clear,
         d2 −5.4k ± 4.4k clear, d3 −7.6k ± 4.2k clear) but costs 1.24 ± 0.43 points stationary (clear).
       - Sensitive boost-every-alarm vs wait-and-recheck: boosting every time loses fewer only clearly at d2 (d1 −4.7k ± 6.6k not
         clear, d2 −9.9k ± 4.6k clear, d3 −29.4k ± 30.0k not clear: the recheck rule's one missed drift, below), and costs
         1.58 ± 0.33 points stationary (clear).
    - **"The controller helps": NOT MET.** No controller loses clearly fewer answers than the slow fade at each of d1–3 with no
      clear stationary drop:
      - strict and sensitive boost-every-alarm are clearly better at all three drifts but have a clear stationary drop (strict's
        −0.35 ± 0.30 only just clear; strict's d3 gain −38.3k ± 37.0k is also only just clear, 1.04× the margin);
      - wait-and-recheck is clearly better at d1 (−11.0k ± 8.5k) and d2 (−23.3k ± 17.0k), not d3 (−16.4k ± 24.2k);
      - the LLM is clearly better at d1 only (−11.0k ± 9.1k; d2 −5.3k ± 29.4k, d3 −14.5k ± 49.8k).
  - **Post-hoc, NOT pre-registered (label as such in the paper):** the three no-LLM controllers vs the paper's methods, same paired
    test and guard. Each is clearly "better" than NB1 and LinUCB at every drift. Against NB2 and NB3:
    - sensitive boost-every-alarm is "better" than NB2 and NB3 at **every** drift (vs NB2 −12.5k / −26.6k / −28.3k / −21.6k);
      stationary −1.78 ± 0.40 points vs NB2, +6.80 ± 0.58 vs NB3;
    - strict boost-every-alarm is "better" than NB3 at every drift and than NB2 at d2–d4 (d1 −8.0k ± 8.4k, no clear difference);
      stationary −0.55 ± 0.28 vs NB2;
    - wait-and-recheck is "better" than NB2 and NB3 at d1, d2, d4, not d3; stationary −0.20 ± 0.16 vs NB2.
  - **Why the LLM falls short on Forest (from the saved alarms, `alarm_*` fields of the drift runs):**
    - In the LLM runs the sensitive alarm catches every drift almost at once: the first alarm after a drift fires **15–90 steps**
      after it (median 41) in all 40 seed × drift windows.
    - At that first look the LLM's "recent" window (3,000 steps) holds only ≈ 40 post-drift steps, so its summary looks unchanged
      (e.g. "click rate 0.771 to 0.774 … no arm is worse"). On 17 of 40 first looks (42.5%) it answers `no_change` instead of
      `recheck_in_3k_steps`; 15 of those drifts got no boost at all and 2 (both d4) were answered late.
    - Seeds whose first look said `no_change` (first look / boosted, of 10 seeds): d1 3 / 7 boosted, d2 5 / 5, d3 5 / 5, d4 4 / 8
      (two of d4's boosts came late, after 11k and 44k steps).
    - When it rechecked, it boosted correctly 3,000 steps later with a "lasting" label (e.g. "Arms 2 and 4 collapsed from about 0.81
      and 0.65 click rate to 0.03 and 0.09 …"), as the recheck rule does. The recheck rule boosted in 39 of 40 drift windows; its one
      miss (seed 5, d3: rechecked at 1,503,040, overall surprise not yet 2 SE worse, no boost) cost it 177.6k answers. That single
      seed is why its d3 mean (48.5k; median 32.6k) is close to the LLM's and why it is not clearly better than the slow fade at d3.
    - The misses drive its losses: two seeds lost 148.5k (seed 0, d2) and 184.9k (seed 7, d3), where the next alarms came hundreds of
      thousands of steps later and were also judged short-lived. Its median loss is 27.9k at d2 and 35.0k at d3 (means 47.4k / 50.5k).
    - The LLM's caution is right on false alarms: on stationary Forest it never boosted (165 looks: 104 first looks, 61 rechecks;
      first looks per run 1–23, mean 10.4). In the drift runs, of the 52 first-look alarms more than 15k steps after any drift it
      boosted once, and that one is the late d4 response of seed 0 (44k after the drift): effectively no false-alarm boosts.
      Final labels for the 43 first-look alarms within 15k steps after a drift: 24 lasting, 16 short-lived, 3 unsure.
      (`forest_full_drift_labels.csv` shows 56 "natural" and 39 drift rows instead: it carries over MIND's rule that an alarm is "natural" if the
      stationary twin alarmed within ±3k, which misfiles 4 alarms that came 23–42 steps after a drift.)
    - **Not fixed, deliberately:** making the first look always recheck, or delaying it, would be a new version tuned on these
      results (it would break the firewall). Recorded as a limitation and an input for the next LLM plan.
  - **Strict vs sensitive alarm on Forest:**
    - The strict alarm (λ 37.6) caught 39 of 40 drifts within 7–67 steps (median 52). The 40th (seed 9, d2) fired 6,646 steps
      after: a boost from a false alarm at 984,954 was still running, and the alarm is paused during a boost.
    - The sensitive boost-every-alarm rule caught 37 of 40 within 17–57 steps; seed 2 d4 at 1,073; seed 7 d1 at 13,154; seed 5 d1
      had no alarm in the window because a false-alarm boost from 495,884 ran across the drift (its "gain" there is luck of timing,
      the same caveat as on MIND).
    - On stationary Forest the strict alarm fired 0–3 times per run (5 of 10 seeds had none). The sensitive alarm fired 2–7 times
      in the boost-every-alarm runs, but 1–23 times (mean 10.4) in the LLM runs, where it is not paused by boosts: boosts hide
      alarms.
    - So on Forest the "strict" alarm is already sensitive enough for the planted drifts. This is the opposite of MIND, where the
      strict alarm missed shifts 1–2.
  - **The paper's recovery measure** (rough Phase 4 measure, ours, seed-mean curve; steps from drift until the 10k average is back
    within 2 points after first falling below; "not back" = not before the next drift; `forest_full_e2_rough.csv`):

    | Version | d1 | d2 | d3 |
    |---|---|---|---|
    | NB1 | 425k | not back | not back |
    | NB2 | 249k | 294k | 167k |
    | NB3 | 349k | 240k | 169k |
    | LinUCB | not back | not back | 315k |
    | Slow fade | 314k | 313k | not back |
    | Strict boost-every-alarm | 164k | 187k | 200k |
    | Sensitive boost-every-alarm | 160k | 236k | 167k |
    | Wait and recheck | 194k | 191k | not back |
    | LLM (full model) | 216k | 397k | not back |

    - The paper reports 75k–350k for NB2/NB3; our NB2/NB3 are inside it.
    - Fastest: sensitive boost-every-alarm at d1 (160k) and d3 (167k, on par with NB2 167k / NB3 169k); strict at d2 (187k;
      recheck 191k close). Strict is ≈ 30k slower than NB2/NB3 at d3 (200k).
    - Only the two boost-every-alarm rules are inside the paper's 75k–350k at all three drifts. The full model is outside it at
      d2 (397k) and d3 (not back).
    - "Not back" at d3 comes from single seeds pulling the seed-mean curve down: slow fade seeds 4 and 5 (152.1k, 183.3k lost:
      fading alone stalled, there is no alarm to miss); recheck seed 5 (177.6k, its missed recheck); LLM seed 7 (184.9k).
  - **95% stopwatch** (`forest_full_e2_recovery.csv`, "duration" from the dip; "since shift" is ≈ 0.5k larger):
    - strict 131k / 158k / 189k; sensitive 104k / 126k / 86k; recheck 141k / 190k / not back; LLM 158k / 397k / not back;
      slow fade 247k / 375k / not back;
    - NB2 220k / not back / not back; NB3 339k / 369k / 443k; NB1 and LinUCB never recover to 95%.
  - **Unpaired verdict file** (`forest_full_e2_verdicts.csv`, the Phase 5d rule, for 6f's open decision):
    - On Forest it agrees with the paired test on **every** drift comparison used in the claims (claims 1, 2 and 4, "the
      controller helps", and the post-hoc rows; drifts 1–4): no claim verdict flips, unlike some on MIND. One descriptive row
      does flip: sensitive boost-every-alarm vs wait-and-recheck at d3 (paired: no clear difference, −29.4k ± 30.0k; unpaired:
      "better").
    - The unpaired file has no stationary rows; the stationary-cost verdicts exist only in the paired table.
  - **Overall reading, against the primary question** (adapt faster than NB1 after drift without losing answers in normal times):
    - **Verdict on Forest: half met.** "Adapt faster" is met: 2–3× fewer answers lost than NB1 at d2–d3, far fewer than LinUCB.
      "Without losing answers in normal times" is **not** met: −1.14 points whole run (−1.92 last 100k) vs NB1, all of it from the
      slow fade (controller cost vs the slow fade: 0.00, because it never boosted on calm data).
    - Against the paper's best method, NB2: the full model is tied after drifts 2–3 and clearly below it in normal times (−0.20 ±
      0.16; −0.75 last 100k). On Forest NB2 is at least as good as the full model.
    - Across the whole drift run (the README's "cumulative reward" reading of the goal) the full model is +8.92 ± 3.89 points over
      NB1 (71.28% vs 62.36%) and level with NB2 (+0.38 ± 1.81). Stated as gain + cost + break-even (user decision, §5 Nov 23): it
      pays off vs NB1 at ≈ 1 drift per 1.3M–5.3M steps; vs NB2 it is about a wash.
    - The best adapter is the simplest controller, boost on every sensitive alarm: the only version that beats NB2/NB3 at every drift
      (post-hoc). It also has the largest normal-time cost (−1.58 ± 0.33 vs the slow fade, ≈ 8k answers per false alarm; −2.72 vs
      NB1): its false alarms are rare but not cheap.
    - **Same trade-off as MIND, different sizes.** On MIND too, boosting on every alarm lost the fewest clicks after shifts (2,123 strict
      / 2,337 sensitive vs the LLM's 2,604); waiting won only on normal-time cost. What differs on Forest is the price of a miss
      (up to ≈ 185k answers vs a few thousand clicks), not which kind of alarm is more common (Forest also has ≈ 10 false alarms per
      calm run). The LLM's caution costs little on MIND and a lot on Forest, through the first-look timing above.

- ⚖️ *(Nov 23, Phase 6g plan approved; `paper/plans/phase-6g-category-check.md` rev. 2, after a fresh-context review R1–R16, each
  finding checked against the code and data)* **The LLM with category check (disclosed follow-up, fresh seeds 10–19).** User
  decisions G1–G12:
  - The LLM triggers the check: a 6th action `check_other_arms_in_3k_steps` = γ 0.005 → 0.2 for 3k steps (Eq. 1 weight held at base
    γ, 6e E12), then look 2. Prompt states the mechanism + what the check shows + measured calm-data numbers, never when to use it;
    the breadth sentence ("only on the arms it usually shows or also on the others") was dropped (R5).
  - First LLM look 3k after the alarm (Forest's too-early look; §5 Nov 23). New versions: **LLM looks later** (`NB1-LLM_Wait`: v3
    input and wording except the alarm sentence) and **LLM with category check** (`NB1-LLM_Check`: + the check action + `explored_share`).
  - MIND-large first, then Forest (cut line end of Nov 26; default, the user did not pick one). Six versions on fresh seeds 10–19:
    NB1, slow fade, wait-and-recheck rule, 6d full model, the two new ones. No no-LLM check rule. Claims by the 6e component rule.
  - Found while planning: 6e's "full model + exploration" could already do recheck + explore_more, but the LLM chose it on only 3
    of 234 first looks (runs); after those 3 bursts it saw 7–10 arms instead of ≈ 5.
  - Disclosures: designed after the 6d, 6e and Forest results; γ 0.2 and 3k from 6e; "look later" from the Forest results; both
    planted drifts change every arm, so a breadth signal is favoured on our test drifts; the history field shows the final
    decision only (a check before it is not shown).
- 📊 *(Nov 23, Phase 6g step 2: burst check, calm MIND-small seeds 100–109; `configs/phase6g_burst_check.yaml`,
  `scripts/check_bursts.py` → `results/phase6g_burst_check_{looks,pairs}.csv`. A probe that waits 3k after each sensitive alarm
  (λ 90.9), always checks, never boosts; a twin with γ left at base. Descriptive; fills the prompt numbers by the pre-stated rule.)*
  - 50 checked alarms (5 per run). Arms with ≥ 30 plays: **5** at look 1 (median; range 3–9) → **10.5** after a check (6–14).
    `arms_worse` after a check: median **1** (0–4); at look 1 median 1 (0–1).
  - Paired cost of one check (twin − probe clicks over the 3k steps, alarms at the same step in both runs; 11 pairs, the runs
    diverge after the first check): median **133** (87–195), mean 133 ± 27 → **[C] = 130**. Matches the plan's 140–150 estimate.
  - Prompt numbers: [K] 5, [A] "about 10" (median 10.5; the rule did not fix the rounding of a half; rounded down), [W] 1, [C] 130.
- ⚖️ *(Nov 23, Phase 6g step 3, user)* **Prompts approved and frozen:** `controller_wait_v1` (sha256 d6114a0a83d6…) = v3 with only
  the alarm sentence changed ("A drift alarm fired 3,000 steps ago … covers exactly those 3,000 steps"); `controller_check_v1`
  (sha256 80a87fec56d4…) = that + the check action, the "Checking other arms" paragraph (numbers above), the `explored_share`
  field line ("about 0.16 during a check"), "2 after a recheck or a check", "one of the six above".
- ⚖️ *(Nov 23, Phase 6g step 5: CLAIMS PRE-REGISTERED before any seed-10–19 LLM run; plan §7.4 + §10. The no-LLM seed-10–19 runs
  (NB1, slow fade, wait-and-recheck rule) had already started; none of their results had been looked at.)*
  - **Test:** seed-paired over seeds 10–19, 2 × SE = clear. MIND: clicks lost at shifts 1, 2, 3 (500k windows vs the same seed's
    E3) + real-week (E3) click rate. Forest: answers lost at drifts 1, 2, 3 + stationary whole-run accuracy; drift 4 reported only.
    Each dataset judged on its own. Output: `results/phase6g_mind_components.csv` (`llm_report.py components 6g`).
  - **Rule (6e):** X **helps** over Y if X is clearly better on ≥ 1 of those numbers and clearly worse on none; **hurts** if the
    reverse; **trade** if clearly better on one and clearly worse on another; otherwise **no clear effect**.
  - **C1 "Looking later helps":** LLM looks later vs full model. **C2 "The check helps":** LLM with category check vs LLM looks
    later. **C3 "The improved LLM helps":** LLM with category check vs wait-and-recheck rule. **C4 (headline):** LLM with category
    check vs full model.
  - **Reported, not claims:** full model vs wait-and-recheck rule on seeds 10–19 (replication of 6d; if it differs from seeds 0–9,
    say so; 6d seeds 0–9 stays the main finding); gain + cost + break-even vs NB1 for every version; how often each action was
    chosen (check usage split shift-related vs natural first looks); arms visible at look 2 after a check; labels; share of final
    decisions made 3k vs 6k after the alarm; calls, $, time; NB2/NB3 only unpaired (seeds 0–9).
  - **Expected in advance:**
    - C1 on MIND: no clear effect, or slightly more clicks lost at shifts (the 6d LLM rechecked 247 of 263 first looks, so "looks
      later" will usually decide ≈ 6k after the alarm, 3k later than the full model and the rule).
    - C2/C4 on MIND: a check costs ≈ 130 clicks (burst check); 6d had 10.9 first looks per real week, so checking at most of them
      ≈ 1,400 clicks ≈ 0.07 points, above the real-week 2 × SE (≈ 0.00032 ≈ 650 clicks). Unless the LLM checks rarely on calm
      alarms, C2/C4 will likely read **trade** or **hurts** on MIND.
    - If the LLM checks on < 5% of first looks (per dataset, E3 + E4 together, counted in runs), C2 reads "the LLM rarely chose to
      look"; the prompt is not changed after the runs.
  - **Power:** MIND per-shift 2 × SE between LLM-type versions ≈ 220–720 clicks (`phase6e_components.csv`); real week ≈ 0.00032.
    4 claims × 2 datasets × 4 numbers = 32 tests at 2 × SE → about 1–2 chance "clears" expected.

- 🔍 *(Nov 23, Phase 6g steps 4 + 6: format check and rehearsal)* Format check (calm MIND-small seeds 100–103, both new versions):
  76 calls, **all valid**, $0.067, 7.5 s per call; the LLM chose the check 4 times. Prompts kept as approved. Rehearsal (MIND-small
  seed 100, trial shifts 50k/100k/150k): both new versions equal their calm twins bit-for-bit before 50k; looks at alarm + 3k and
  + 6k; γ raised only during checks. Mechanics only, nothing chosen from it.
- 📊 *(Nov 23, Phase 6g MIND-large RESULTS: 6 versions × E3 + E4 × fresh seeds 10–19 = 120 runs; `results/phase6g_mind_components.csv`
  (`llm_report.py components 6g`), `phase6g_mind_e4_{recovery,verdicts,table}.csv`, `phase6g_mind_e4_<label>_labels.csv`,
  figures `mind_e4_6g_*.png`; answers in `results/llm_cache/phase6g_{e3,e4}_{C,wait,check}/`)*
  - **Done-checks:** 120 runs complete and finite; E4 = E3 bit-for-bit before 300k in 60/60 pairs. Tests 159. LLM: 1,318 calls
    (all three LLM versions, incl. rehearsal), 0 invalid, $1.02, 6.3 s per call. **Project spend $2.99 of the $15 stop.**
  - **Clicks lost per shift** (10-seed means, shifts 1 / 2 / 3): NB1 3,667 / 5,548 / 6,347; slow fade 2,570 / 3,351 / 3,668;
    wait-and-recheck rule 2,213 / 2,658 / 3,299; full model (6d LLM) 2,072 / 2,820 / 2,965; **LLM looks later 2,099 / 3,165 / 3,177;
    LLM with category check 1,962 / 2,878 / 2,760**. Real-week (E3) click rate: NB1 45.972%, slow fade 45.952, rule 45.863, full
    model 45.901, looks later 45.932, check 45.868.
  - **Pre-registered claims** (seed-paired A − B; lost: negative = A better; E3: positive = A better; "clear" = beyond 2 SE):
    - **C1 "Looking later helps": TRADE.** Looks later − full model: shift 1 +27 ± 218, **shift 2 +345 ± 191 (clearly more lost)**,
      shift 3 +212 ± 485; **E3 +0.0003 ± 0.0002 (clearly more clicks, ≈ +650 per week)**. As expected in advance it decides later
      (229 of 271 final decisions 6k after the alarm) and pays at shift 2; it boosts less at natural alarms (11 of 134 first looks vs
      the full model's 24 of 122), which is where its real-week gain comes from.
    - **C2 "The check helps": TRADE** (as expected in advance). Check − looks later: shift 1 −137 ± 354, **shift 2 −287 ± 181,
      shift 3 −417 ± 368 (clearly fewer lost)**; **E3 −0.0006 ± 0.0002 (clearly fewer clicks, ≈ −1,300 per week)**.
    - **C3 "The improved LLM helps" (vs the wait-and-recheck rule): HELPS.** Shift 1 −251 ± 292, shift 2 +219 ± 233 (not clear),
      **shift 3 −539 ± 189 (clear)**; E3 +0.0000 ± 0.0003 (no clear difference).
    - **C4 (headline) "The LLM with category check beats the 6d LLM": HURTS.** Shifts −110 ± 319 / +58 ± 256 / −205 ± 208 (none
      clear); **E3 −0.0003 ± 0.0002 (clearly fewer clicks, ≈ −680 per week)**.
  - **Replication (declared before the runs as a reported row, plan G11): on fresh seeds 10–19 the full model's LLM (the 6d LLM,
    `NB1-LLM_C`, prompt v3: no check, no extra exploration) is clearly better than the wait-and-recheck rule.** On seeds 0–9 (6d) the
    same comparison was a tie. **Important for the paper.**
    - Side by side (rule − full model; clicks lost at shifts 1 / 2 / 3: positive = the rule loses more; real-week clicks per week:
      negative = the rule keeps fewer; ± 2 SE, seed-paired):

      | Seeds | Shift 1 | Shift 2 | Shift 3 | Real week (clicks) | Verdict (6e rule) |
      |---|---|---|---|---|---|
      | 0–9 (6d, pre-registered claim) | +337 ± 418 | −293 ± 423 | +214 ± 222 | −142 ± 649 | tie ("matched") |
      | 10–19 (6g, replication) | +141 ± 218 | −162 ± 326 | **+334 ± 273** | **−763 ± 445** | **the LLM helps** (better on 2, worse on none) |
      | all 20 (post-hoc, pooled after seeing both) | +239 ± 234 | −227 ± 261 | **+274 ± 173** | **−453 ± 409** | the LLM helps |

    - **Both seed sets point the same way** (LLM ahead at shifts 1 and 3 and in normal weeks, behind at shift 2); only on seeds 10–19
      do two of the gaps cross 2 SE. So this is not a contradiction of 6d: it is a small advantage that 10 seeds could not resolve.
    - **Where it comes from: the LLM ignores more false alarms.** On seeds 10–19 the rule kept fewer real-week clicks than the LLM on
      9 of 10 seeds, one tie (corrected Nov 25 from the raw E3 runs; was "8 of 10"); the rule boosted 2.4 times per real week, the LLM 1.9.
    - **Size:** a few hundred clicks per week (≈ 0.02–0.04 points of click rate), out of ≈ 940k clicks per real week.
    - **How the paper states it (user, Nov 23):** the 6d pre-registered verdict (tie, seeds 0–9) is kept and shown; next to it, the
      replication done while extending the LLM (fresh seeds) showed the same LLM clearly ahead of the simple rule. Together: the LLM's
      judgement adds a small benefit over a simple rule, mainly by skipping false alarms, which 10 seeds were too few to detect.
      Suggested text: "In a replication on 10 fresh seeds, declared before the runs, the full model was clearly better than the
      wait-and-recheck rule: it lost fewer clicks at shift 3 (−334 ± 273) and kept more in normal weeks (+763 ± 445 per week). By the
      rule we used for the ablations, that reads 'the LLM helps'. On the original seeds the same comparison was a tie, with the
      differences pointing the same way. So the LLM's judgement seems to add a small benefit, mainly by ignoring some false alarms,
      which 10 seeds were too few to detect." Labels to keep: seeds 0–9 = pre-registered claim; seeds 10–19 = declared replication;
      the 20-seed pooling = post-hoc. ≈ 32 tests ran in this phase, so one chance "clear" is possible (disclosed).
    - Reading for C3: the category-check version "helps" against the rule partly because the rule is weaker on these seeds; against
      the 6d LLM (C4) it does not help.
  - **Gain + cost + break-even vs NB1** (seeds 10–19; cost = real-week clicks vs NB1 over 2,045,145 steps; gain = clicks lost per
    shift saved vs NB1, mean of shifts 1–3):

    | Version | Cost per real week | Gain per shift | Break-even |
    |---|---|---|---|
    | Slow fade | −410 ± 313 | 1,990 | ≈ 0.2 shifts per week |
    | LLM looks later | −808 ± 342 | 2,373 | ≈ 0.34 |
    | Full model (6d LLM) | −1,454 ± 455 | 2,568 | ≈ 0.57 |
    | LLM with category check | −2,131 ± 473 | **2,654 (largest)** | ≈ 0.80 |
    | Wait-and-recheck rule | −2,216 ± 425 | 2,464 | ≈ 0.90 |

  - **What the LLM did with the check** (`phase6g_mind_e4_*_labels.csv`, first looks, alarm step = `alarm_at`):
    - It used it: **checks on 33% of first looks** (E3 3.1 of 9.1 per run, E4 4.6 of 14.1), so the "< 5%" clause does not apply. At
      shift-related first looks 11 of 27 (41%), at natural ones 35 of 114 (31%): only slightly more often at real shifts.
    - After a check it saw a median of **9 arms** with ≥ 30 plays (6–13; unique answers, 66), and a median of 2 worse (calm burst
      check: 1).
    - **It recognised the shifts better:** final label "lasting" at shifts 1 / 2 / 3 on 3 / 6 / 10 alarms (full model 0 / 4 / 7;
      looks later 0 / 1 / 6); boosted at shift 3 on 10 of 10 (full model 7 of 10). Natural first looks still boosted 22 of 114
      (19%; full model 24 of 122, 20%).
    - So the extra information shows up in the labels and in the shift gains, but the checks cost ≈ 130 clicks each at natural
      alarms, and the natural-alarm boosts did not fall. Net: the largest gain per shift of any version, and the second-largest
      real-week cost.
  - **Against the primary question (MIND):** every LLM version adapts clearly faster than NB1 at every shift and costs real-week
    clicks vs NB1 (all clear). The category check buys the largest gain per shift (2,654) but needs ≈ 0.8 shifts per week to break
    even; looking later is the cheapest controller (≈ 0.34) but loses at shift 2. No new version beats the 6d LLM on both counts.
    **Not carried to Forest:** the Forest runs (where the too-early look mattered) have not been run yet.
  - **Multiple comparisons:** 32 pre-registered tests, ≈ 1–2 chance "clears" expected; C1's shift-2 (1.8× its 2 SE) and C3's shift-3
    (2.9×) results are not marginal; C2's shift-3 (1.13×) is.
- 📊 *(Nov 23, Phase 6g Forest step 3: burst check, calm Forest seeds 100–109, full 2.25M steps (F-G2);
  `configs/phase6g_forest_burst_check.yaml`, `scripts/check_bursts.py phase6g_forest_burst_check` →
  `results/phase6g_forest_burst_check_{looks,pairs}.csv`. Same probe/twin design as MIND; warm-up 23k on both. Descriptive; fills the
  prompt numbers by the pre-stated rule.)*
  - 92 checked alarms (≈ 9 per run). Arms with ≥ 30 plays: **4** of 7 at look 1 (median; range 3–5) → **7** after every check.
    `arms_worse` after a check: median **0** (0–1); at look 1 always 0.
  - Paired cost of one check (twin − probe correct answers over the 3k steps after look 1; only each seed's first alarm pairs, since
    the runs diverge after it: 10 pairs, look-1 steps 38k–993k): median **365.5** (325–418), mean 365 (SD 26) → **[C] = 370**. Plan
    estimate was ≈ 390.
  - Prompt numbers: [K] 4, [A] 7 (written "all 7 arms"), [W] 0 (written "usually none … is worse"), [C] 370. The `explored_share`
    figure in the prompt ("about 0.17 during a check") is **computed, not measured**: 0.2 × 6/7 = 0.171 (`exploration/egreedy.py`,
    no masking on Forest).
  - Unlike MIND (median 1 worse arm after a calm check), on calm Forest a check almost never shows a worse arm, so a worse arm
    after a check is strong evidence of a real drift.
- ⚖️ *(Nov 23, Phase 6g Forest step 4, user)* **Forest prompts approved and frozen:** `controller_forest_wait_v1` (sha256
  d4559d40396f…) = `controller_forest_v1` with only the alarm sentence changed (same wording as MIND's `controller_wait_v1`);
  `controller_forest_check_v1` (sha256 e5584d050f63…) = that + the check action, the "Checking other arms" paragraph (numbers above),
  the `explored_share` line, "2 after a recheck or a check", "one of the six above".
- 🔍 *(Nov 23, Phase 6g Forest step 5: format check, calm Forest seeds 100 + 105, 500k; `configs/phase6g_forest_format_check.yaml`)*
  10 calls, **all valid**, $0.005, 5.9 s per call, 0 dataset-name mentions (`forest_checks.py names`). All 10 answers "no change" /
  short-lived; the LLM did **not** choose the check here (MIND's format check: 4 times), so the check action is first exercised in the
  rehearsal. Prompts kept as approved.
  Rehearsal (seed 100, 400k, drift every 100k): both versions equal their calm twins before 100k; looks at alarm + 3k / + 6k; γ
  raised only during checks (`forest_checks_6g.py rehearsal`: all passed). The category-check LLM chose the check on 3 of its first
  looks. Mechanics only, nothing chosen from it.
- ⚖️ *(Nov 23, Phase 6g Forest step 6: Forest CLAIMS restated before any seed-10–19 Forest run; pre-registered in the MIND entry
  above (step 5), unchanged.)*
  - **Test:** seed-paired over seeds 10–19, 2 × SE = clear. Answers lost at drifts 1, 2, 3 (500k windows vs the same seed's E1 run;
    negative = A better) + stationary whole-run accuracy (E1; positive = A better). Drift 4 (250k window) reported only. Judged on
    Forest alone; no MIND conclusion carried over. Output: `results/phase6g_forest_components.csv` (`llm_report.py components
    6g_forest`).
  - **Rule (6e)** and **C1–C4** as for MIND: C1 looks later vs full model; C2 category check vs looks later; C3 category check vs
    wait-and-recheck rule; C4 (headline) category check vs full model. Reported, not claims: full model vs rule on seeds 10–19
    (replication of the Forest full-model result); gain/cost/break-even vs NB1; action counts and check usage; per-drift windows
    (`llm_report.py drift_windows`: first look-1 alarm per drift, "no change at first look", "no boost within 15k"; F-G4, no twin
    exclusion); calls, $, time.
  - **Gain / cost / break-even (Forest):** cost = (NB1 − X) whole-run stationary accuracy × 2.25M answers; gain = mean over drifts 1–3
    of (answers lost by NB1 − answers lost by X); break-even = one drift every 2.25M × gain / cost steps. Seed-paired, seeds 10–19.
  - **Expected in advance:**
    - C1 on Forest: **helps at drifts** — the full model's LLM looked ≈ 40 steps after a drift and said "no change" on 17 of 40
      drifts (seeds 0–9); looking 3k later should cut that.
    - A check costs ≈ 370 answers. ≈ 10.4 first looks per calm Forest run → checking every time ≈ 3.7k answers per run (≈ 0.17
      points of whole-run accuracy); at MIND's 33% check rate ≈ 1.2–1.5k (≈ 0.06 points). Earlier Forest stationary 2 × SE was
      0.13–0.33 points, so the check's calm cost may or may not clear.
    - If the LLM checks on < 5% of first looks (E1 + E2 together), C2 reads "the LLM rarely chose to look".
- 📊 *(Nov 24, Phase 6g Forest RESULTS: 6 versions × E1 + E2 × fresh seeds 10–19 = 120 runs, 23:44–05:20; 60/60 E2 runs equal E1
  before 500k, all finite (`forest_checks_6g.py main`). `results/phase6g_forest_components.csv` (`llm_report.py components
  6g_forest`), `phase6g_forest_drift_drift_windows.csv` (`drift_windows`), `phase6g_forest_e2_{recovery,…}.csv` (`make_recovery.py
  forest_6g`); answers in `results/llm_cache/phase6g_forest_{e1,e2}_{C,wait,check}/`; 725 calls, 0 invalid, $0.46; project $3.46.
  0 reasons mention a dataset-name term.)*
  - **Calm runs (E1): all five forgetting versions are bit-identical** (mean accuracy 0.7809 vs NB1 0.7919). No LLM version ever
    boosted on calm data and the category-check LLM **never chose the check** on calm data (0 of 94 first looks), so the controllers
    cost nothing beyond the slow fade's own 1.1 points.
  - **Pre-registered claims (answers lost at drifts 1–3, seed-paired, 2 × SE; stationary column identical → 0):**

    | Claim | A − B (drift 1 / 2 / 3; 2 × SE) | Verdict |
    |---|---|---|
    | C1 looking later helps (looks later − full model) | −1,066 (7,255) / −2,123 (6,556) / −16,735 (26,469) | **no clear effect** |
    | C2 the check helps (check − looks later) | −1,227 (5,912) / +3,480 (6,792) / +4,446 (5,030) | **no clear effect** |
    | C3 improved LLM vs rule (check − rule) | −34,031 (38,041) / −555 (6,103) / +1,068 (6,734) | **no clear effect** |
    | C4 headline (check − full model) | −2,292 (9,342) / +1,357 (5,119) / −12,290 (24,657) | **no clear effect** |
    | Replication: rule − full model (reported) | +31,739 (40,150) / +1,911 (5,909) / −13,357 (27,185) | no clear effect |

    Drift 4 (reported only): no pair clear. Every version is clearly better than NB1 at drifts 1–3 (slow fade only at drift 3).
  - **Why the claims are noisy: a few catastrophic drifts.** Answers lost per drift window (drifts 1–3, 30 per version) > 100k: rule
    2 (seeds 10 and 14, drift 1, ≈ 173k each: the rule's recheck said "no change"), full model 1 (seed 13, drift 3, 163k), looks later
    **0** (max 63k), check **0** (max 64k). Mean lost per drift: rule 41.2k, full 34.4k, check 30.0k, looks later **27.8k**; spread
    over seeds at drift 3 (`make_recovery`): full 41.7k SD, looks later 3.2k. With 10 seeds, 1–2 catastrophes per version decide the
    paired means, so 2 × SE is large; **descriptive, not a claim**.
  - **Mechanism (drift windows, all 4 drifts, 40 per version; F-G4):** the full model's LLM said "no change" at its first look at
    **14 of 40** drifts (old seeds 0–9: 17 of 40) and boosted within the window at 28; **looking 3k later: 0 of 40 "no change",
    boosted at 39**; check: 0 "no change", checked first at **30 of 40**, boosted 36; final label "lasting" 39/40 for both new
    versions vs 26/40 for the full model. The rule boosted at 38 of 40 but its 2 misses were the catastrophes above.
  - **Check usage:** 40 checks, all in E2: 30 at drift first looks, 10 at natural alarms; 0 on calm runs. (MIND: 33% of all first
    looks.) On Forest a check after a real drift shows every class worse, and the LLM almost only asked for one when the first look
    already looked off.
  - **Gain / cost / break-even vs NB1** (gain = mean over drifts 1–3 of answers saved; cost = 1.1 points × 2.25M = 24,651 answers for
    every forgetting version): slow fade 47.8k → worth it with a drift at least every 4.4M steps; rule 73.2k → 6.7M; full model 79.9k
    → 7.3M; check 84.4k → 7.7M; **looks later 86.6k → 7.9M** (largest gain, same cost).
  - **Against the primary question (Forest):** every controller adapts clearly faster than NB1 (2.3–3.1× fewer answers lost at
    drifts 1–3) at the slow fade's cost. Looking later fixed the known failure (too-early "no change": 14/40 → 0/40) and had no
    catastrophic drift in 30, but the pre-registered paired tests show **no clear effect** for C1–C4. Not carried to MIND, where
    looking later was a trade and the check hurt in normal weeks.
  - **Multiple comparisons:** 16 Forest claim tests, 0 clear; ≈ 1 chance clear expected.
- ⚖️ *(Nov 24, user, for 6f figures)* **Two figures to have:**
  - **Per-drift losses** (Forest E2 and MIND E4, seeds 10–19): answers/clicks lost per drift window, one dot per seed × drift,
    per version, so the rare catastrophic drifts (rule ≈ 173k ×2, full model 163k, looks later / check none > 64k) are visible
    next to the means. Descriptive; makes the "fewer catastrophes" finding readable.
  - **Cumulative regret, base paper Figure 1 style** (instructor, in class, restating the Nov 12 criterion): the benchmark for the
    replication is the shape of cumulative regret, with NB1/NB2/NB3 below Random. Extend the same plot to our versions (full model,
    ablations, 6g) next to the adaptation-after-drift measures.
- ⚖️ *(Nov 24, user, paper outline `paper/OUTLINE.md` rev. 2)* **MIND is the main dataset throughout** (everything was built and
  tested on it first); Forest Cover is the replication benchmark plus a "does it carry over" section. Paper format: ACM WWW, 6–8
  pages. **Figure 1 = baselines only** (Random, LinUCB, NB1/2/3). **Adaptation time = duration from the start of the dip** (the
  6b-on measure), defined once. Figures: at most ~5 lines per panel. Limitations to state: NeuralUCB dropped partly for compute;
  fading on NB2 (the most drift-robust baseline) is future work for compute/time. Citations: full-text verified, full pass at the end.
- 📊 *(Nov 24, Phase 6f build: `scripts/make_paper.py` → `paper/figures/fig1–5 + appendix`, `paper/tables/table1–3.{csv,tex,md}`;
  plan `paper/plans/phase-6f.md` rev. 2, user-approved; `/simplify` (4 reviewers) + fresh-context code review: no bugs; 163 tests)*
  - **V1:** every Table 2 per-change loss equals the saved recovery CSVs; normal-time rates and break-evens reproduce the log
    (MIND full model 0.78 shifts/week = 0.38 per 1M steps; Forest one drift per 5.3M = 0.19 per 1M). Rounding: halves up.
  - **Counts used in the paper (one definition, drifts 1–3):** Forest full model said "no change" at its first look at **10 of 30**
    drifts (the earlier "14 of 40" included drift 4, reported only). Table 3 reports the **final** decision (after any recheck or
    check): "no change" after a real change — full model MIND 17/29, Forest 10/30; looks later 20/28, 1/30; category check 11/27, 4/30.
    (The full model's first look on MIND was mostly "recheck"; its final call at shift 1 was "no change" on all 10 seeds.)
  - Break-even reading (descriptive): vs NB1 the slow fade alone pays off soonest on MIND (0.05 changes per 1M steps; full model
    0.38) because it costs almost nothing in normal weeks; the controllers save more per change. The paper states the trade-off,
    not "the full model is best".
  - `results/figures/figure1.png` (glob over every regret CSV, mixes seeds 0–9 and 10–19) is retired; the paper's Fig 1 is
    `paper/figures/fig1_replication_regret` (phase 2/3/4 only).
- ⚖️ *(Nov 24, user review of the 6f drafts)* **Readability changes:** Fig 4 → one panel, one row per piece (forgetting, alarm,
  controller, LLM instead of the rule, extra exploration), green = clicks saved per shift (mean of shifts 1–3), red = clicks lost
  per normal week, faded = not clear (the duplicate "slow fade vs plain NB1" row dropped). Table 1 headers in plain words
  ("accuracy, no drift", "total regret"). Table 2 split into **Table 2 MIND** and **Table 2 Forest**, gain/cost columns dropped
  (break-even = "pays off at" keeps both). Table 3 rebuilt: one ▲/▼/· per measure + verdict per dataset; the LLM-behaviour counts
  moved to the text (`paper/tables/llm_behaviour.md`). Every measure defined once in the Setup section (OUTLINE §3); captions
  1–2 lines. Appendix figure kept, assuming the appendix does not count toward 8 pages. Fig 5 unchanged.
- ⚖️ *(Nov 24, user)* **Table 3 with numbers:** symbols-only cells were hard to read and hid effect sizes, so Table 3 now shows
  MIND differences (first-named − second, mean ± 2 SE; clicks lost at shifts 1–3, normal-week click rate in points), bold = clear.
  Same tests and same clear cells as the 6e verdicts (checked by a test); helps / hurts / trade move to the text. Forest had nothing
  clear on any comparison → one caption line (asserted in code). `marks()` / symbols removed.
- ⚖️ *(Nov 24, user, after a fresh-reader cold test of the figures/tables)* **Framing: forgetting is the main contribution**
  (the ablation's largest, cost-free piece; slow fade alone pays off at 0.05 shifts per 1M steps on MIND). The alarm + controller
  save more at shifts but cost clicks in normal weeks (full model vs slow fade: ≈ 570 saved per shift, ≈ 1,700 lost per normal
  week → pays off at ≈ 3+ shifts per week): a fit for data with frequent changes (untested). Limitation: if false alarms could be
  told apart reliably, the alarm and the LLM would keep their shift gain at less normal-week cost. OUTLINE §9 + decision 3.
- 🔧 *(Nov 24)* **Clarity fixes from the cold read:** Fig 4 forgetting row now = **slow fade vs plain NB1** (1,883 ± 158 saved per
  shift; normal week +185 ± 397, not clear), replacing "no forgetting vs explore" (≈ 4,000), whose no-forgetting side is worse
  than plain NB1 and so overstated forgetting's gain (side-agent note); every Fig 4 row names its comparison; faded = not clear in
  the legend; dataset + "± 2 SE" on the axis. NB2 drawn dotted (two blues were confused). Plain panel titles (Fig 1 "Forest Cover,
  no drift"), Fig 2 wording ("fade back toward their initial values"; "no change, recheck, or fade faster for a while"), Fig 3
  y-axis "with change ÷ same seed without", Fig 5 "Wait-and-recheck rule" in full, appendix "normal-week", slow fade marked,
  "better: top-left". Tables renamed 2a (MIND) / 2b (Forest). Draft captions with the definitions: `paper/CAPTIONS.md`.
- ⚖️ *(Nov 24, user)* Second cold read (with captions + Setup definitions): caption errors fixed (Fig 1 NB3 vs LinUCB, Fig 3
  "NB1 drops deepest", Fig 4 break-even unit ≈ 1.5 per 1M steps ≈ 3 per week, LLM-vs-rule seed sets, Table 3 caption, Table 1 vs 2b
  NB1 accuracy, recovery definition, appendix). Fig 3 keeps NB2 (not boost every alarm). NB2 nearly matching the full model on
  Forest (0.16 vs 0.19 drifts per 1M steps) goes in the limitations as the reason for "fading on NB2" future work (hypothesis).
- 🔧 *(Nov 24)* Third cold read (grader-style, arithmetic checked: every pays-off value, Fig 4 bar and Table 3 row recomputed and
  consistent). Fixed: LinUCB's negative shift-1 loss explained the right way round (its no-shift run did worse; † = artefact);
  total-regret definition = Σ(0.93 − reward) against the constant 93% reference (was "mistakes"); pays-off definition says
  "per 1M steps of normal time"; recovery counted from the start of the dip in every caption; OUTLINE replication row: NB3 below
  LinUCB only under drift; Fig 4 row "Alarm + controller (full model vs slow fade)"; Table 3 uses the full version names; Fig 3/5
  and appendix caption wording.

- 🔧 *(Nov 25, user: Fig 3 unreadable with 5 lines + a bottom legend)* **Fig 3 = NB1, NB2, full model only**, labelled on the plot
  (no legend; labels where the curves are furthest apart), full model thicker. Slow fade and the rule are §6's (Table 1, Fig 4).
  **NB2 recoloured orange** (#E69F00) and boost every alarm took NB2's old sky blue (boost appears in no figure), so NB1 and NB2
  are no longer two blues (Fig 1 too). Caption updated. Paper order also changed (user): §5 MIND full model · §6 ablations ·
  §7 Forest · §8 LLM follow-up (Forest's too-early first look motivates §8).

- 🔍 *(Nov 25, adversarial review of §3, each finding re-verified from raw data/PDFs)* Fixed in the user's text: one MIND run = a
  random 90% of users ≈ 2.04M steps (not 2.27M); NB1's drift **error rate** 25.2% → 49.2% (×1.95; its regret per 500k is
  ×2.3 — "mistakes more than double" was wrong); NB3 vs LinUCB without drift: +50.3k ± 8.5k regret (clear), behind for the first
  1.5M steps; last-100k accuracy +0.57 ± 0.81 pts (not clear); NB2 "roughly flat, likely because" (no per-drift committee
  record saved); Shaker & Hüllermeier compare with separate unchanged streams (pp. 5–8), so the same-seed pairing is ours
  ("inspired by"); sports example → 13% → 25% (Nov 10 → 11, within the train file; "share" = impressions with a sports click);
  16 categories = those shown (18 in news.tsv). Fig 1 caption: the base paper does not plot NB1.

- 🔍 *(Nov 25, adversarial review of §4, each finding re-verified)* Fixed in the user's text: calm check (MIND-small) — 27/50
  natural alarms had **no click drop**; of the 23 real drops only 3 (size 0.005) were over at the alarm, the rest median ≈ 5.4k
  steps, max 14,744 ("mostly over when noticed" was wrong); NB1's greedy arm *is* trained — what it can't do is notice a neglected
  arm improved; estimates on MIND-small seed 100 (rerun): untrained ≈ 0.487, favourite (played) ≈ 0.433, neglected shown arms
  ≈ 0.196; dead-arm trap = output weight **and** hidden unit ≈ 0 (all-zero weights would not vanish the gradient: h = 0.5);
  W 987k trap on 7/10 seeds (0.206–0.254 over 1,381,800–1,579,200); only the first alarm is shared between controllers
  (seed 0: 201,812); the rule tests NB1's surprise, not clicks; NB1 16.7× / 15.7× faster than NB2 / NB3 (phase5c summary);
  "Eq. 1 as printed". **Repo:** `llm/` (prompts, controller code) and many configs are uncommitted — must be committed for the
  "prompt published in our repository" claim and reproducibility.

- 🔍 *(Nov 25, adversarial review of §5, re-verified)* All §5 numbers correct. Wording fixed: † tests clicks lost, not recovery
  (shift 1 recovery ≈ equal, 9.7k vs 10.7k) → "adapts better, losing clearly fewer clicks"; per-shift recovery full 10k/11k/37k vs
  NB1 11k/45k/113k; NB3 does not get worse at shift 3, NB2's rise is not clear → "NB1 and LinUCB lose more at every shift";
  **on MIND NB2 is not more drift-robust than NB1** (losses not clearly different; recovery 60k vs 56k) — "most drift-robust" was
  carried over from Forest; full model vs NB2 on MIND clear on all four measures (rate +0.26 ± 0.06 pt; lost −1,042 / −3,258 /
  −3,550); saving per shift 1,356 / 2,784 / 3,215 (mean 2,452); full vs NB1 real-week −0.09 ± 0.03 pt (clear).

- 🔍 *(Nov 25, adversarial review of §6, re-verified)* All §6 numbers correct. Fixed: the "no forgetting" version (`NB1-LLM_NoForget`)
  has ρ = 0 **and** an LLM that can only raise exploration (0 boosts/run) — not "the full model without forgetting"; the timer
  version gives 13 evenly spaced looks = the full model's **average** first looks (13.15), and on a timer the LLM almost never
  boosts (0.2 vs 2.0 per real-week run); boost every alarm is clearly lowest only at shift 3 (−1,081 ± 237 vs full; shift 1 not
  clear; shift 2 clearly worse than the rule, +728 ± 444); "1.5 per 1M" is vs slow fade, Table 1's pays-off values vs NB1.

- 🔍 *(Nov 25, adversarial review of §7, re-verified from alarm logs; corrects the Nov 23 entry)* Forest seeds 0–9, drifts 1–4:
  the LLM and the wait-and-recheck rule both faded faster within 3,500 steps of 23/40 drifts; over the whole drift window the rule
  did in 39/40, the LLM in 25/40. The rule's advantage came from **later alarms**, where the LLM kept answering "no change" (also
  on its own 3k rechecks) — not from looking later at the first alarm. The two costly LLM windows (seed 0 drift 2: 148.5k; seed 7
  drift 3: 184.9k) never got a boost (not "answered late"); the rule's one miss (seed 5 drift 3) cost 177.6k. LLM − rule lost per
  drift not clear (+0.0 ± 3.8k, +18.0 ± 26.6k, +2.0 ± 42.1k). No-drift runs of slow fade, rule and full model are identical (no
  boosts without drift). Strict-alarm boost (`NB1-Ctrl_A`, λ 37.6; not in Table 2): lost 23.2/24.9/26.6k, 77.71%, pays off 0.20.

## 9. References & verification (paper references section)

- 📄 *(Nov 19, Phase 6d step 1: literature for −detector and the LLM controller; full texts read by a subagent; second source
  Crossref or the venue page because DBLP blocked automated access. **Listed in REFERENCES_VERIFICATION as pending (⏳; Rauba ⚠️ volume discrepancy, Hartland `[UNVERIFIED]`): not citable
  until verified there; to be checked while writing the paper.**)*
  - **Closest to −detector:** Poenaru-Olaru et al., CAIN 2024 (arXiv:2311.10421). In AIOps anomaly detection, blind periodic
    retraining generally beat drift-detector-triggered retraining (Sec. 6.3.2, Fig. 3, Table 5). So the scheduled version can win,
    and our ablation's outcome is genuinely open.
  - **Detector-triggered vs always-on forgetting in bandits:** Liu, Lee & Shroff, AAAI 2018. Page-Hinkley- and CUSUM-triggered
    restarts beat passively forgetting bandits (D-UCB, SW-UCB) on Yahoo! click data (Sec. 6, Figs. 2–4).
  - **LLM called on drift alarms:** Rauba et al., NeurIPS 2024, "Self-Healing ML" (arXiv:2411.00186; Sec. 5.3, Tables 3 and 5).
    It has no periodic-trigger baseline, which is the gap our −detector fills. The volume number differs between arXiv (38) and
    Crossref (37): to resolve.
  - **LLM on a fixed schedule:** Zhang, Lu & Deng, EMNLP 2025 Demos, "Interactive Training" (arXiv:2510.02297). An LLM adjusts the
    learning rate every step; qualitative, one run (Sec. 3.2, App. B, Figs. 6–7; REFERENCES_VERIFICATION).
  - **Why the LLM gets a control role, not arm choice:** Krishnamurthy et al., NeurIPS 2024 (arXiv:2403.15371). LLMs acting
    directly as bandit agents mostly fail to explore, except GPT-4 with a summarized history (Sec. 3).
  - **Continuous forgetting without a detector:** Pavlidis et al., Pattern Recognition 2011, "λ-Perceptron" (Sec. 4.2.3, Tables 3–4).
  - **Needs user download** (open access but blocked for automated fetches): Hartland et al. 2006/2007 (HAL hal-00113668,
    inria-00164033), Adapt-EvE: a Page-Hinkley alarm triggers "controlled forgetting" in bandits. Highly relevant.

**Reference map — what each source is used for in this project** (full bibliographic records and
checks: `paper/REFERENCES_VERIFICATION.md`; ✅ = verified in ≥ 2 independent sources):

| # | Reference | ✓ | What we use it for / what it inspired |
|---|---|---|---|
| R1 | Allesiardo, Féraud & Bouneffouf 2014, *A Neural Networks Committee for the Contextual Bandit Problem* (arXiv:1409.8191v1; ICONIP 2014) | ✅ | The base paper we reproduce: NB1/2/3, Forest Cover setup, 0.93 reference, drift = class rotation every 500k, "75k–350k to stabilize" — the gap our method targets |
| R2 | Zhou, Li & Gu 2020, *Neural Contextual Bandits with UCB-based Exploration* (NeuralUCB), ICML 2020 | ✅ | The abstract's original base learner; tried in Phase 6a and replaced by NB1 (Nov 18). In the paper: the method tried and replaced. Its regret guarantee assumes no drift |
| R3 | Li, Chu, Langford & Schapire 2010, *A Contextual-Bandit Approach to Personalized News Article Recommendation* (LinUCB), WWW 2010 | ✅ | The classical baseline (instructor's "beat LinUCB"); also justifies MIND **masking** (per-trial arm set A_t, C23) and the **constant-1** context feature (C24) |
| R4 | Agrawal & Goyal 2013, *Thompson Sampling for Contextual Bandits with Linear Payoffs* (CTS), ICML 2013 | ✅ | Appears in the base paper's Figure 1; **not reproduced** (scope: one classical baseline) |
| R5 | Kakade, Shalev-Shwartz & Tewari 2008, *Efficient Bandit Algorithms for Online Multiclass Prediction* (Banditron), ICML 2008 | ✅ | Appears in the base paper's Figure 1 (57%); **not reproduced** |
| R6 | Auer, Cesa-Bianchi, Freund & Schapire 2002, *The Nonstochastic Multiarmed Bandit Problem* (EXP3), SIAM J. Comput. | ✅ | EXP3 inside NB2/NB3 (model selection over the committee) |
| R7 | Wu et al. 2020, *MIND: A Large-scale Dataset for News Recommendation*, ACL 2020 | ✅ | The real-world dataset (E3/E4); facts, splits, license |
| R8 | Bifet & Gavaldà 2007, *Learning from Time-Changing Data with Adaptive Windowing* (ADWIN), SIAM SDM 2007 | ✅ | Considered as the drift detector and not used: we chose Page-Hinkley (drops only; ADWIN's natural output is a window, i.e. rebuilds). Cited only as that contrast |
| R9 | Page 1954, *Continuous Inspection Schemes* (Page-Hinkley test origin), Biometrika | ✅ | The CUSUM origin of our Page-Hinkley drift alarm (the PH form itself is cited from Gama et al. 2014, R13) |
| R10 | Shaker & Hüllermeier 2015, *Recovery analysis for adaptive learning from non-stationary data streams: Experimental design and case study*, Neurocomputing 150:250–264 | ✅ | **Defines how we measure adaptation** (Phase 5d): reference-curve comparison, "duration" with 95% thresholds, maximum performance loss (C30); supports the **cyclic label shift** used for E4 (C31) and semi-synthetic drift on real data (C29). Read Nov 17 (authors' draft) |
| R11 | Garivier & Moulines 2011, *On Upper-Confidence Bound Policies for Switching Bandit Problems*, ALT 2011 (LNCS) | ✅ (author manuscript, accepted Nov 18) | Classic sliding-window / discounted UCB for abruptly changing bandits: background for the sliding window we tried in 6b and rejected for gradual forgetting |
| R12 | Cheung, Simchi-Levi & Zhu 2019, *Learning to Optimize under Non-Stationarity*, AISTATS 2019 (PMLR 89) | ✅ (⚠️ see REFERENCES_VERIFICATION) | Related work: sliding-window bandits for non-stationary rewards |
| R13 | Gama, Žliobaitė, Bifet, Pechenizkiy & Bouchachia 2014, *A survey on concept drift adaptation*, ACM Computing Surveys 46(4) | ✅ | Abrupt vs gradual forgetting; the Page-Hinkley formula we use (§3.2.1, App. A) |
| R14 | Dohare et al. 2024, *Loss of plasticity in deep continual learning*, Nature 632 | ✅ | Background: networks lose plasticity over long runs (why later shifts recover more slowly) |
| R15 | Ash & Adams 2020, *On Warm-Starting Neural Network Training*, NeurIPS 2020 | ✅ | Shrink and Perturb: shrinks toward zero plus noise (C53); our fade (L2 Init) pulls toward the start point instead |
| R16 | Kumar, Marklund & Van Roy 2024, *Maintaining Plasticity in Continual Learning via Regenerative Regularization*, CoLLAs 2024 (PMLR 274) | ✅ | L2 Init: the gradual forgetting we use (weights fade toward their initial values) |
| — | Course slides (Intro-Deep Learning for Data Science.pptx) | — | Requirements: baselines (slide 69), ablations (68), evaluation metrics incl. "adaptation time after drift" (67), concept drift (60), report questions (73), repo layout (71) |
| — | Approved abstract (Oct 5) | — | Our promised method, datasets and metrics |

- 📄 *(Nov 12, user decision)* **Base paper authors:** the provided PDF (arXiv:1409.8191v1) prints "Robin
  Allesiardo, Raphaël Féraud, Djallel Bouneffouf"; current arXiv/Springer/Crossref metadata say "Elys
  Allesiardo" (and drop the accent in Féraud). We cite as printed in the PDF; discrepancy recorded.
- 📄 **Published version:** *Neural Information Processing* (ICONIP 2014), LNCS, Springer, pp. 374–381,
  DOI 10.1007/978-3-319-12637-1_47 — LNCS volume and editors `[UNVERIFIED]` (Springer page needs login).
- 📄 **CTS:** the base paper cites the 2012 CoRR version (its ref. [19]); we cite ICML 2013 (PMLR 28(3),
  pp. 127–135).
- ⏳ **ADWIN (R8)** has only one independent source (Crossref; SIAM and DBLP blocked automated access on
  Nov 12) → not in references.bib yet. *(Superseded Nov 18: second and third sources found, R8 ✅; references.bib is created when writing the paper.)* Page–Hinkley (R9) verified.
- 📝 **Corrections the audit triggered (Part 3):** README had NeuralUCB's bound as Õ(√T) (→ Õ(d̃√T)); "MIND-
  small ~230k impressions" unverified (now counted: 230,117); base paper cited as ICONIP without the arXiv
  v1 we used; README reference list was written from memory.
- 📝 **Citation rule:** never cite from memory; bibliographic fields need ≥ 2 primary sources; references.bib
  holds only ✅ entries; anything unverified is marked `[UNVERIFIED]`; discrepancies go to the user.
- 📄 *(Nov 15)* **MIND license** (MSR License Terms): allowed — teaching, academic research, public
  demonstrations, personal experimentation, publishing results without "material portion of the
  Dataset"; forbidden — distributing it, altering copyright notices, implying Microsoft endorsement,
  malicious use; accepted by use; §7 US binding arbitration; §11–12 "as is", liability capped at $5; no
  citation requirement (the site asks for one; we cite R7). **User agreed Nov 15.**
- 📄 **LinUCB versions:** the §3 LinUCB notes come from the arXiv **v2** PDF (user copy, read Nov 15); C23/C24
  (arm set A_t, constant feature) were read in **v1** (Nov 16). Same content for these passages; cite one
  version in the paper (decide when writing references).

- 🔍 *(Nov 25, §9 adversarial review, each finding re-verified)* Facts for the Discussion:
  - **Slow fade on fresh MIND seeds 10–19 has a small clear normal-week cost:** slow fade − NB1 = −0.020 ± 0.015 points (≈ −410
    clicks per week; `phase6g_mind_components.csv` slow_fade_vs_nb1). Seeds 0–9: +0.009 ± 0.019 (not clear). So "no clear cost" is
    seeds 0–9 only.
  - **Forest, seeds 0–9: the controller's gain over the slow fade is not clear** (full model − slow fade: −11.0k ± 9.1k, −5.3k ± 29.4k,
    −14.5k ± 49.8k); most of the full model's gain over NB1 is the fade's. NB2 − full model: no drift +0.20 ± 0.16 points (NB2 clearly
    better), drift 1 +7.7k ± 6.4k (NB2 clearly worse), drifts 2–3 not clear.
  - **NeuralUCB short Forest tuning runs** (`phase6a_jcheck_forest`, seeds 100–102, 500k): last-100k accuracy 67.5–68.9% vs NB1
    77.5% at 400–500k (phase3_stationary, seeds 0–9). Tuning runs only, not a full comparison.
  - Run time NB2/NB1 ≈ 16.7× on MIND, ≈ 7× on Forest. The Sonnet agreement check used 50 real-week (natural) alarms only.

- 📊 *(Nov 26, §4.2 numbers re-measured; swarm review, data agent: the old "0.49 / 0.43 / 0.20" had no saved source)* Plain NB1
  on MIND-large, real week, `phase5c_mind_e3` settings (C = 1, λ = 1, γ = 0.005, d = 19), seeds 0–2, replayed exactly (click rates
  0.4600 / 0.4602 / 0.4602 = the saved runs). Untrained network output on shown arms (fresh net, no updates): mean 0.505 / 0.508 /
  0.520. After 100k steps, sampled every 500 steps: favorite (greedy arm) median 0.464 / 0.462 / 0.463 (IQR ≈ 0.39–0.49); other
  shown arms median 0.187 / 0.185 / 0.185 (IQR ≈ 0.15–0.23). §4.2 now says about 0.51 / 0.46 / 0.19. Script:
  `scripts/nb1_estimates.py` (re-run Nov 28: untrained 0.506 / 0.507 / 0.520, favorite 0.464 / 0.462 / 0.463, other
  0.187 / 0.185 / 0.185, click rates = the saved runs).
- 🔍 *(Nov 30, final paper pass)* **Correction: Forest seeds 0–9 final "no change" after a drift = 14 of 30, not 13.** The 13
  was the first-look count. `llm_report.py drift_windows` pairs a recheck (look 2) with its look 1 only when both share
  `alarm_at`; runs before 6g have no `alarm_at` (the fallback is the decision step, which differs by 3k for a recheck), so for
  `forest_full_drift` the final answer silently equals the first. Recount with look 2 = the next entry when it is a look 2:
  `NB1-LLM_C` seeds 0–9, drifts 1–3: 14 no change, 15 fade 1/20k, 1 fade 1/10k (first look: 13 no change, 17 recheck). The
  6g runs carry `alarm_at` and are unchanged (full model 10/30, looks later 1/30, check 4/30). No other paper number uses this
  path: `labels()` pairs looks without the `alarm_at` test, and the §7 counts (17 of 40 first-look no change; 23, 39, 25 of 40
  boosts; 15 drifts, 148.5k / 184.9k / 177.6k) use first actions or boost steps. **Fixed (user, Nov 30):** new `llm_report.final_look()` = look 2 is the next entry when it is a look 2, no step match;
  test `test_final_look_pairs_recheck_without_alarm_at` (163 pass). Re-run: `phase6g_forest_drift_drift_windows.csv` byte-identical;
  new `results/forest_full_drift_drift_windows.csv` (seeds 0–9) gives 14 of 30. Paper §8 now says 14 of 30. Same pass: "both faded faster … in 23 of the 40 drifts" → "each" (they share
  only 12 of those drifts); §8 category check: at shift 2 it lost slightly more than the full model (+58 ± 256), so "its edge
  at every shift" was reworded.
