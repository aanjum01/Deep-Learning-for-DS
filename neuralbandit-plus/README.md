# NeuralBandit++: Drift-Adaptive Neural Contextual Bandits with Gradual Forgetting and an LLM Controller

Final project for **Deep Learning for Data Science** (Columbia University, Fall 2026).
Author: Ahad Anjum Sadaqat

**Paper:** [`paper/NeuralBandit++.pdf`](paper/NeuralBandit%2B%2B.pdf) (ACM format; LaTeX source in [`paper/latex/`](paper/latex/))

---

## 1. Overview

A contextual bandit picks an action for each visitor (here, a news category) and only learns whether that action was rewarded. What users click also changes over time, so a bandit must recover quickly after a change (concept drift).

This project:

1. **Reproduces** *A Neural Networks Committee for the Contextual Bandit Problem* (Elys Allesiardo, Raphaël Féraud & Djallel Bouneffouf, [arXiv:1409.8191v1](https://arxiv.org/abs/1409.8191), 2014), which introduced **NeuralBandit1/2/3** (NB1–NB3), on the Forest Cover benchmark, and adds NB1 under drift.
2. **Identifies the gap:** NB1 adapts only by continuing to learn. It has no way to detect a change, and in our replication it recovers more slowly after each successive change.
3. **Proposes NeuralBandit++** (the *full model*): NB1 plus
   - **gradual forgetting:** NB1's weights fade slowly back toward their initial values ("L2 Init", Kumar, Marklund & Van Roy, CoLLAs 2024);
   - **a Page-Hinkley alarm** on NB1's surprise (reward minus NB1's own estimate);
   - **an LLM controller** (Claude Haiku 5.5): at each alarm it decides whether NB1 should forget faster for a while, or look again in 3k steps. NB1 still chooses every action.
4. **Evaluates** it against NB1, NB2, NB3 and LinUCB on Forest Cover and Microsoft **MIND** (a real week of news clicks, and the same week with shifts planted at known times), with ablations of each piece.

**Research question:** can NB1 lose fewer clicks after a change, and recover sooner, without losing clicks when nothing changes?

---

## 2. Key results

From the paper (seeds 0–9 unless stated; "clear" = the mean of 10 seed-paired differences is more than 2 standard errors from zero):

- **Replication (Forest Cover, accuracy over the last 100k steps):** LinUCB 71.9% (paper: 72%), NB3 72.5% (73%), NB2 80.8% (76%), NB1 82.0% (not reported). NB1 and NB2 end with lower cumulative regret than LinUCB, with and without drift.
- **MIND, planted shifts:** the full model loses 2,087, 2,760 and 2,965 clicks at shifts 1–3, against NB1's 3,443, 5,544 and 6,180, about half of NB1's at shifts 2 and 3. It recovers in 10k, 11k and 37k steps, against NB1's 11k, 45k and 113k.
- **MIND, real week:** the full model gives up 0.09 points of click rate (45.88% vs. 45.97%, clear). Against NB1 it pays off if shifts happen more often than once every 1.29 weeks.
- **Forgetting does most of the work:** the slow fade alone saves 1,883 clicks per shift over NB1 with no clear normal-week cost. Over the slow fade, the alarm and controller pay off only at about three shifts a week.
- **Forest Cover:** NB1 loses 2.3× and 3.0× as many correct answers as the full model at drifts 2 and 3, but forgetting costs 1.14 points of accuracy without drift (78.05% vs. 79.19%).
- **The LLM controller** matched a simple wait-and-recheck rule on seeds 0–9. On new seeds 10–19 it was clearly, but slightly, ahead at shift 3 and in normal weeks.
- **Cost:** all LLM calls together cost $3.46.

---

## 3. Method

![NeuralBandit++](paper/figures/fig2_architecture.png)

- **NB1** has one small neural network per arm and plays the arm with the highest prediction, or a random arm with probability γ = 0.005. Every step, its weights fade toward their initial values: θ ← θ − ρ(θ − θ₀).
- **The alarm** is a one-sided Page-Hinkley test on NB1's surprise. It fires when the surprise drops, for example when the favorite arm stops getting clicks.
- **The controller** is called only at an alarm. It sees aggregate statistics only (a summary of the drop and a per-arm table of recent and earlier click rates), never the step number, category names or dataset. It returns a label (lasting, short-lived or unsure) and one action: no change; fade faster (1/10k for 10k steps, 1/20k for 20k or 1/50k for 50k); or look again in 3k steps. Invalid answers fall back to no change.
- **Rule-based comparisons:** *boost every alarm* (fade 1/20k for 20k steps after every alarm) and the *wait-and-recheck rule* (wait 3k steps, fade faster only if the drop persists), which separates the LLM's judgment from the benefit of waiting.

---

## 4. Repository structure

```
neuralbandit-plus/
├── algorithms/      Bandit policies: Random, Popularity, LinUCB, NeuralBandit 1/2/3 (+ fade, window, controller variants), NeuralUCB (tried, replaced)
├── models/          Neural reward models: batched per-arm MLPs (NB) and the per-arm ReLU net (NeuralUCB)
├── exploration/     ε-greedy, EXP3 (log-space), UCB
├── nonstationary/   Gradual forgetting, sliding window (tested, rejected), Page-Hinkley alarm, rule controllers
├── llm/             Cached LLM client (client.py), LLM controller (controller.py), frozen prompts (prompts/)
├── evaluation/      Environments (Forest Cover, MIND), experiment runner, metrics
├── configs/         One YAML per experiment (all hyperparameters)
├── scripts/         Data preparation, experiment runner, recovery and LLM reports, paper figures and tables
├── tests/           Unit tests (pytest)
├── results/         Result CSVs, figures and cached LLM answers (per-run arrays in results/raw/ are not committed)
├── paper/           The paper (PDF, LaTeX), its figures and tables, research log, plans, reference verification
├── data/            Raw and processed data (not committed; recreated by scripts/)
└── requirements.txt
```

---

## 5. Setup

Requirements: Python 3.11 and [uv](https://github.com/astral-sh/uv).

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

No API key is needed to reproduce the results: every LLM answer is cached in `results/llm_cache/`, and runs replay from it. A key (`export ANTHROPIC_API_KEY=...`) is only needed to ask the LLM new questions.

Results were produced on macOS (Apple silicon). On other systems, tiny floating-point differences can change the runs slightly. If an LLM run then meets an alarm that isn't in the cache, it stops with an error unless `ANTHROPIC_API_KEY` is set (each new call costs about $0.0007).

---

## 6. Data

| Dataset | Use | Preparation |
|---|---|---|
| **Forest Cover Type** (UCI, 581k rows) | Replication of the original paper; drift = class labels rotate (1→2→…→7→1) every 500k steps | 10 continuous features → 5 equal-frequency bins each (one-hot) + 4 wilderness + 40 soil = 94 binary features; 7 arms (cover types); reward 1 for the correct class; shuffled once, streamed in a loop for 2.25M steps |
| **MIND** (Microsoft News, Nov 9–15, 2019) | Main dataset: real news clicks | Arms = the 16 news categories shown in impressions; only categories shown in the current impression can be picked; reward 1 if the user clicked any shown article in that category. Context (19 numbers) = the category shares of the user's past clicks, updated with their earlier clicks during the week, plus a constant 1. Tuned on MIND-small; reported on MIND-large without MIND-small's users (2.27M impressions); each run keeps a random 90% of users (2.04M steps) in one chronological pass |

```bash
python scripts/preprocess_forest_cover.py        # downloads Forest Cover via scikit-learn if needed
python scripts/download_mind.py --size small     # and --size large (~635 MB)
python scripts/preprocess_mind.py --size small   # and --size large (removes MIND-small's users)
pytest                                           # unit tests (the Forest Cover tests need the data above; MIND tests are skipped without MIND)
```

MIND is used under the Microsoft Research License (research use only). The data is not redistributed in this repository, so the scripts above download it.

---

## 7. Experiments and measures

| Experiment | Data | Versions |
|---|---|---|
| E1 | Forest Cover, no drift | Random, LinUCB, NB1, NB2, NB3, slow fade, boost every alarm, wait-and-recheck rule, full model |
| E2 | Forest Cover, drift every 500k steps | same as E1 |
| E3 | MIND, the real week | Random, a hindsight rule (always the category with the highest click share over the week), LinUCB, NB1–NB3, the full model and every ablation |
| E4 | MIND with three planted shifts at 300k, 1M and 1.5M steps (the arms are relabeled, so everything learned about each arm suddenly applies to a different category) | same as E3 |

**Measures** (each version is compared with the same seed's run without the change, as in Shaker & Hüllermeier's recovery analysis):
- **Lost:** clicks (MIND) or correct answers (Forest) lost in the 500k steps after a change.
- **Recovery time:** steps from the start of the dip until the 10-seed mean curve stays above 95% of the no-change run for 10k steps.
- **Normal-week reward:** click rate on the real week; accuracy without drift on Forest.
- **Break-even:** a version pays off against NB1 at *n* changes per 1M steps, where *n* = reward given up per 1M normal steps ÷ reward saved per change.

**Ablations** (MIND, seeds 0–9, each against the full model or as named): forgetting (slow fade vs. plain NB1); the alarm (the same LLM on a fixed timer); the alarm and controller together (the full model vs. the slow fade); the LLM's judgment (the full model vs. the wait-and-recheck rule); extra exploration (an LLM that may also raise γ to 0.2); and no forgetting at all (an LLM that may only raise exploration).

**LLM follow-up (seeds 10–19):** the *LLM looks later* (first look 3k steps after the alarm) and the *LLM with category check* (may briefly raise exploration to see more arms before deciding), on both datasets.

---

## 8. Reproducing the paper

**Quick check:** `bash scripts/reproduce_main.sh` downloads MIND and reproduces NB1's and the full model's rows of Table 1 (about 30 minutes on 8 cores); `bash scripts/reproduce_table.sh` reproduces all of Table 1 (about 5–6 hours).

`scripts/make_paper.py` builds every figure and table from the result CSVs in `results/` and the per-run reward arrays in `results/raw/`. The arrays (3.8 GB) are not committed, so they must be recreated first. LLM runs replay from `results/llm_cache/` with no API key.

```bash
# 1. Re-run the experiments (one command per config; --jobs N limits parallel runs)
python scripts/run_experiment.py --config configs/<name>.yaml
#    Forest:  phase2_*, phase3_*, phase4_* (stationary + drift), forest_full_stationary, forest_full_drift
#    MIND:    phase5c_mind_e3, phase5d_mind_e4, phase6b_mind_e3/e4, phase6b2_mind_e3/e4, phase6c_mind_e3/e4,
#             phase6d_mind_e3/e4, phase6d_detector_e3/e4, phase6e_mind_e3/e4
#    6g:      phase6g_mind_e3/e4, phase6g_forest_stationary, phase6g_forest_drift

# 2. Rebuild the derived CSVs
python scripts/make_recovery.py e4_6d          # MIND recovery times (Table 1)
python scripts/make_recovery.py e4_6b2         # window vs. fade trade-off (Fig. 3)
python scripts/make_recovery.py forest_full    # Forest recovery times (Table 2)
python scripts/llm_report.py components 6g
python scripts/llm_report.py components 6g_forest
python scripts/llm_report.py drift_windows phase6g_forest_stationary phase6g_forest_drift NB1-LLM_C NB1-LLM_Wait NB1-LLM_Check NB1-Ctrl_BR
for l in NB1-LLM_C NB1-LLM_Wait NB1-LLM_Check; do
  python scripts/llm_report.py labels phase6g_mind_e4 phase6g_mind_e3 $l --shifts 300000 1000000 1500000
done

# 3. Build the figures and tables
python scripts/make_paper.py all
```

**Paper ↔ code** (outputs in `paper/figures/` and `paper/tables/`):

| In the paper | `make_paper.py` step | Output |
|---|---|---|
| Fig. 1: replication on Forest Cover | `fig1` | `fig1_replication_regret` |
| Fig. 2: NeuralBandit++ | `fig2` | `fig2_architecture` |
| Fig. 3: sliding window vs. gradual forgetting | `appendix` | `appendix_window_vs_fade` |
| Fig. 4: after a change | `fig3` | `fig3_after_a_change` |
| Fig. 5: what each piece contributes | `fig4` | `fig4_ablations` |
| Fig. 6: the LLM versions on new seeds | `fig5` | `fig5_per_change_losses` |
| Table 1: MIND | `table1` | `table1_mind` (also `replication_accuracy`, the §3.2 numbers) |
| Table 2: Forest Cover | `table2` | `table2_forest` |
| Table 3: the LLM versions | `table3` | `table3_improved_llm` (also `llm_behaviour.md`, the §8 counts) |

**Other notes**
- Seeds: 0–9 for the main results and ablations; 10–19 for the LLM follow-up. Settings were tuned on separate seeds (100 and up); the only tuning numbers in the paper are NeuralUCB's (§4.1 and §9).
- The LLM is pinned to `claude-haiku-5-5` (effort high), and its prompts are frozen in `llm/prompts/`. Asked the same 20 cached questions again, it gave the same action 19 times.
- Run times: about 3 minutes per MIND run for NB1, 5.4–6.8 minutes with the LLM controller, about 50 minutes for NB2 and NB3.
- This project was developed with the help of Claude Code (Anthropic), with the professor's permission. [`CLAUDE.md`](CLAUDE.md) holds the working instructions it followed (sourcing and verification rules, scope decisions); every result, citation and paper change was reviewed and approved by the author.
- Every decision, result and dead end is logged with its date in [`paper/RESEARCH_LOG.md`](paper/RESEARCH_LOG.md); every reference and every claim about another paper is checked in [`paper/REFERENCES_VERIFICATION.md`](paper/REFERENCES_VERIFICATION.md).

### Implementation notes on the original paper
Where the 2014 paper is ambiguous, this repository makes an explicit, documented choice:
- The update follows **Eq. 1 as printed** (indicator 1[k̂ = k]): a network is updated only when it was the greedy action and was played, weighted by 1/P(k̂) ≈ 1.004. Algorithm 1 writes an unmarked k_t; reading it as the *played* action makes explored updates ×1,400 (γ = 0.005), which saturates the sigmoid outputs and collapses NB1 to the majority class (48.5%).
- NB2/NB3 update rules for non-selected models and per-action EXP3 instances are documented in `algorithms/neuralbandit.py`.
- EXP3 weights are kept in log-space for numerical stability over millions of steps.

A partial, unlicensed implementation by the original first author ([TheAmazingElys/NeuralBandit](https://github.com/TheAmazingElys/NeuralBandit)) was consulted as a reference only. No code is copied from it.

### License
The code in this folder is released under the [MIT License](LICENSE). The MIND and Forest Cover datasets are not part of this repository and keep their own licenses.

---

## 9. References

The paper's references, checked against primary sources (see [`paper/REFERENCES_VERIFICATION.md`](paper/REFERENCES_VERIFICATION.md)):

- Elys Allesiardo, Raphaël Féraud, Djallel Bouneffouf. *A Neural Networks Committee for the Contextual Bandit Problem.* arXiv:1409.8191v1, 2014. [arXiv](https://arxiv.org/abs/1409.8191). Published in *Neural Information Processing* (ICONIP 2014), LNCS, Springer, pp. 374–381, DOI [10.1007/978-3-319-12637-1_47](https://doi.org/10.1007/978-3-319-12637-1_47).
- Wang Chi Cheung, David Simchi-Levi, Ruihao Zhu. *Learning to Optimize under Non-Stationarity.* AISTATS 2019, PMLR 89:1079–1087.
- Shibhansh Dohare, J. Fernando Hernandez-Garcia, Qingfeng Lan, Parash Rahman, A. Rupam Mahmood, Richard S. Sutton. *Loss of Plasticity in Deep Continual Learning.* Nature 632(8026):768–774, 2024. DOI [10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7)
- João Gama, Indrė Žliobaitė, Albert Bifet, Mykola Pechenizkiy, Abdelhamid Bouchachia. *A Survey on Concept Drift Adaptation* (source of the Page-Hinkley form we use). ACM Computing Surveys 46(4), Article 44, 2014. DOI [10.1145/2523813](https://doi.org/10.1145/2523813)
- Aurélien Garivier, Eric Moulines. *On Upper-Confidence Bound Policies for Switching Bandit Problems.* ALT 2011, LNCS 6925, Springer, pp. 174–188. DOI [10.1007/978-3-642-24412-4_16](https://doi.org/10.1007/978-3-642-24412-4_16)
- Akshay Krishnamurthy, Keegan Harris, Dylan J. Foster, Cyril Zhang, Aleksandrs Slivkins. *Can Large Language Models Explore In-Context?* NeurIPS 2024, Advances in Neural Information Processing Systems 37:120124–120158. DOI [10.52202/079017-3818](https://doi.org/10.52202/079017-3818)
- Saurabh Kumar, Henrik Marklund, Benjamin Van Roy. *Maintaining Plasticity in Continual Learning via Regenerative Regularization* (L2 Init). CoLLAs 2024, PMLR 274:410–430.
- Lihong Li, Wei Chu, John Langford, Robert E. Schapire. *A Contextual-Bandit Approach to Personalized News Article Recommendation.* arXiv:1003.0146v1, 2010. [arXiv](https://arxiv.org/abs/1003.0146v1). Published in WWW 2010, ACM, pp. 661–670, DOI [10.1145/1772690.1772758](https://doi.org/10.1145/1772690.1772758).
- E. S. Page. *Continuous Inspection Schemes* (the CUSUM origin of the Page-Hinkley test). Biometrika 41(1–2):100–115, 1954. DOI [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)
- Ammar Shaker, Eyke Hüllermeier. *Recovery Analysis for Adaptive Learning from Non-stationary Data Streams: Experimental Design and Case Study.* Neurocomputing 150:250–264, 2015. DOI [10.1016/j.neucom.2014.09.076](https://doi.org/10.1016/j.neucom.2014.09.076)
- Fangzhao Wu, Ying Qiao, Jiun-Hung Chen, Chuhan Wu, Tao Qi, Jianxun Lian, Danyang Liu, Xing Xie, Jianfeng Gao, Winnie Wu, Ming Zhou. *MIND: A Large-scale Dataset for News Recommendation.* ACL 2020, pp. 3597–3606. DOI [10.18653/v1/2020.acl-main.331](https://doi.org/10.18653/v1/2020.acl-main.331)
- Dongruo Zhou, Lihong Li, Quanquan Gu. *Neural Contextual Bandits with UCB-based Exploration.* ICML 2020, PMLR 119:11492–11502. [arXiv:1911.04462](https://arxiv.org/abs/1911.04462)

Also used in the code (not cited in the paper):
- Peter Auer, Nicolò Cesa-Bianchi, Yoav Freund, Robert E. Schapire. *The Nonstochastic Multiarmed Bandit Problem* (EXP3, used by NB2 and NB3). SIAM Journal on Computing 32(1):48–77, 2002. DOI [10.1137/S0097539701398375](https://doi.org/10.1137/S0097539701398375)
