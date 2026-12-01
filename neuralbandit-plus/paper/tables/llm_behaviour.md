# How the LLM versions used their looks (6g, seeds 10-19; numbers for the text)

Real change: MIND = an alarm in [shift, shift + 15k) with no alarm within 3k in the same seed's no-shift run;
Forest = the first alarm in [drift - 6k, drift + 15k), drifts 1-3. Final decision = after any recheck or check.

- Final decision 'no change' after a real change, full model: MIND 17/29 (59%), Forest 10/30 (33%)
- Final decision 'no change' after a real change, looks later: MIND 20/28 (71%), Forest 1/30 (3%)
- Final decision 'no change' after a real change, category check: MIND 11/27 (41%), Forest 4/30 (13%)
- Category check chosen at the first look after a real change: MIND 11/27 (41%), Forest 21/30 (70%)
- Category check chosen at other alarms: MIND 35/114 (31%) (natural alarms in the shifted runs), Forest 0/94 (0%) (calm runs)
