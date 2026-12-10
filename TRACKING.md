# Tracking

Log of the changes made to this project, newest first. Entries are added with the `/track` skill.

## 2026-12-10 09:12 — Unit tests of the scientific functions, likelihood-ratio test fixed

Summary: The project has a pytest suite (287 tests, about 18 s) on the validity indices, the gap statistic, the selection of k, the best-solution pools, the similarity scores, the fits, the generator and the pipeline. The tests were reviewed by four independent agents that injected bugs into the code: 140 of the 146 injected bugs are now caught. The likelihood-ratio test of the notebooks (`lrt`) was wrong and is fixed; the other problems found are recorded, not fixed.

- `tests/` (new, 10 test files, `helpers.py`, `conftest.py`), `pytest.ini`, `run_test.sh` (`--fast` skips the end-to-end run, about 7 s)
- `src/model_select.py`: `lrt` computes 2 · n · (LL − LL of the first model) with the difference in number of parameters as degrees of freedom (new `n_samples` argument, read from `pred_clust` when absent); before, the statistic lacked the factor n and the difference in degrees of freedom had the wrong sign
- `TODO.md` (new): the gap rule selects a k on data without structure (35 to 48% of the configurations on uniform data), with two options; nothing implemented
- `CLAUDE.md`, `requirements.txt` (pytest), `.gitignore`: documentation of the tests and housekeeping

Known bugs kept as expected failures in the suite: `elbow_method` reads `relative_entropy` as a decreasing criterion; StepMix 3.0.0's `sabic` penalty.

Impact: the pipeline, the app and the benchmark are unchanged, nothing to re-run there. The LRT statistics and p-values in the saved outputs of the notebooks that call `lrt` predate the fix: re-run those cells before using them.

Commit: `d4f7167` (+ uncommitted changes)

## 2026-12-08 18:37 — Feature sweeps replace features instead of adding them

Summary: In the redundant and random-feature sweeps of the benchmark, the features now take the place of informative ones, so the data keeps 23 columns (the previous entry added them on top of the 23, which was not what was wanted). The random-feature sweep goes up to 21 replaced features instead of 8. First runs with added features showed little effect on the NMI; a check on the generated data (k-means at the true k, 5 seeds, not the pipeline) suggests the redundant sweep stays flat with replacement too, and that the classes are lost between about 12 and 20 features replaced by random ones.

- `benchmark.py`: `scenario_data_cfg` lowers `n_informative` by the number of redundant and uninformative features, `n_features` staying at 23; `UNINFORMATIVE_GRID` is 0, 2, …, 20, 21 (4 classes need 2 informative features); `REDUNDANT_GRID` unchanged (0 to 8)
- `plot_benchmark.py`: axis labels of the two sweeps ("Features replaced by … (out of 23)")
- `CLAUDE.md`: documentation updated

Impact: the runs made with added features are no longer in the grid (their cache files are unused, not deleted); the baseline, separation and answer scenarios keep their cache. 19 scenarios to run (task ids 26-33 and 35-45 of 46, `--array=0-45`), then `python plot_benchmark.py`. The informative draw now changes with the level in both sweeps, so a single seed is noisier there than in the other sweeps.

Commit: `ddcef3e` (+ uncommitted changes)

## 2026-12-08 18:13 — Redundant and random-feature sweeps in the benchmark

Summary: The benchmark has two new default sweeps at the baseline separation: 0 to 8 redundant features (linear combinations of the informative ones) and 0 to 8 features drawn at random, unrelated to the classes. Both are added to the 23 informative features, whose draw is the same at every level (checked), so the levels differ by the added columns alone. **Neither sweep has been run yet: there is no result on their effect.**

- `benchmark.py`: `redundant` and `uninformative` sweeps (`REDUNDANT_GRID`, `UNINFORMATIVE_GRID`), both in `DEFAULT_SWEEPS`; `n_features` is 23 plus the added columns; `--sweep` takes several names (`--sweep all random`)
- `plot_benchmark.py`: one column per new sweep; csv files written before them are still read (the new columns themselves are untested, for lack of data)
- `CLAUDE.md`: documentation updated

Impact: the 25 existing scenarios keep their cache keys (nothing recomputed). The default grid goes from 25 to 43 scenarios (`--array=0-42`): 16 new runs, about 3 minutes each locally, then `python plot_benchmark.py`. With one seed a small effect cannot be told from the luck of one draw; several seeds (`--seeds 0 1 2 3 4`) are advised for these two sweeps. A `--n-seeds N` flag was discussed but not added.

Commit: `ddcef3e`

## 2026-12-07 19:06 — Best fit per algorithm, answer noise, 15% HDBSCAN cap

Summary: The best-fits grid now holds, for each validity index, the best fit of each algorithm (the solutions of the comparison table) instead of the four best partitions across all algorithms. HDBSCAN fits with more than 15% noise (50% before) are no longer eligible as best solutions. In the benchmark, noise is now response error (each answer replaced with a given probability by another Likert value, every respondent keeping its true class) instead of random points, and the agreement of the best fits with the true classes is exported and plotted.

- `src/model_similarity.py`: `best_fits_nmi` built on `selected_pools` (one fit per algorithm and index; `rank` within the index, LCA re-scored on the standardized data for the rank only); `n_best`, `n_configs`, `algorithms` and `_rescore_latent` removed
- `src/tooling.py`: `MAX_NOISE = 15`; `eligible_fits` removed
- `src/data_gen.py`: `answer_noise` option (uniform replacement, applied after the Likert binning)
- `benchmark.py`: exports `best_fits.csv` (`best_fit_rows`); new `answer` sweep (0 to 0.8, dense below 0.1); the random-points sweep only runs with `--sweep random`; `SUMMARY_VERSION = 7`
- `plot_benchmark.py`: default NMI view (mean over the algorithms per index, top fit of each index, all fits) with a number-of-clusters panel under each chart; one column per sweep found in the csv; levels evenly spaced in every view
- `app.py`: best-fits tab follows the new grid; features entered as informative / redundant / non-informative, the total being their sum; "Answer noise" slider from 0.001 (tested headlessly, not in the browser)
- `CLAUDE.md`: documentation updated

Impact: no re-fit of the cached runs (app and benchmark keep their keys); benchmark summaries are recomputed from the stored labels at the next `python benchmark.py`, and tables and plots change with the new grid and cap (HDBSCAN has no eligible fit in some scenarios, so their means cover three algorithms). The answer-noise scenarios have to be run: in progress when this entry was written, the csv files and `benchmark_nmi.png` only covering levels 0 to 0.3.

Commit: `a832dd0` (+ uncommitted changes)

## 2026-11-20 10:42 — New gap selection rule after the artifact review

Summary: Review of the synthetic-data chain for artifacts, followed by three fixes to the gap selection. A k is now selected only if its gap beats the uniform null (gap > s) and no cluster holds less than 1% of the sample; among those, the smallest k within one s of the highest gap replaces the first-local-maximum rule, which stopped at k=2. Partitions isolating one outlier (829 / 1) no longer win Davies-Bouldin and Dunn. The default scenario is now 23 informative features, no redundant ones.

- `src/model_select.py`: new rule in `get_gap`; `select_candidates` (stage 3, recomputable from stored `gap_values`)
- `src/tooling.py`: `MIN_CLUSTER_SHARE = 0.01`, `min_cluster_size`; `min_share` argument on every selection function, applied to HDBSCAN too
- `process_dataset.py`, `src/model_similarity.py`, `benchmark.py` (`SUMMARY_VERSION = 4`): use the new selection
- `app.py`: selection recomputed at display time; slider "Minimum cluster size (% of sample)"; warning when nothing beats the null (not tested in the browser)
- `src/data_gen.py`: defaults `n_informative=23`, `n_redundant=0`; `CLAUDE.md` updated

Impact: no re-fit needed, cached app runs follow the new rule; rebuild benchmark summaries with `python benchmark.py --summarize-only`; `4_clustering.ipynb` will give different selections if re-run. Known limits: structureless data still gets a k on 3 to 12 of 23 configurations (the box null, not the threshold); HDBSCAN takes most "best distance" slots, often with 20–50% noise; Dunn still prefers k=2; Hamming AHC null is degenerate.

Commit: `9e9a67a` (+ uncommitted changes)

## 2026-11-13 18:44 — NMI matrix of best fits vs true classes

Summary: State of the changes to build a matrix to compare NMI: the app has a new tab showing, for each validity index, the four best distinct partitions across all algorithms, their pairwise NMI and their NMI with the synthetic true classes. The HDBSCAN noise cap is now a sidebar setting (default 50%). **Careful: the code has not been entirely properly tested. Especially the change regarding LCA should be rechecked** (in the matrix, LCA is ranked on indices recomputed on the standardized data, not the raw-data values of the pipeline).

- `src/model_similarity.py`: `best_fits_nmi` (top-4 distinct partitions per index, NMI matrix, NMI with truth with and without random points, noise share) and `_rescore_latent` (LCA re-scoring, to recheck)
- `src/tooling.py`: `eligible_fits` (all algorithms in one ranking); `max_noise` argument on every selection function
- `src/app_viz.py`: `nmi_heatmap`
- `app.py`: tab "Best fits vs true classes"; slider "HDBSCAN maximum noise (%)" applied at display time to all tabs; similarity tab guarded for old cached runs
- `CLAUDE.md`: documentation updated

Impact: no re-run needed (everything is computed from stored partitions). The comparison table, similarity tab and benchmark are unchanged at the default cap. Known limits: near-duplicate HDBSCAN fits often fill the four slots.

Commit: `62f29c0` (+ uncommitted changes)

## 2026-11-13 14:16 — HDBSCAN noise cap and review fixes

Summary: Putting a cap in HDBSCAN to avoid unsignificant clusters: fits leaving more than 50% of the sample as noise can no longer be picked as a best solution. Recorded with it, the fixes from the review of the July changes. First entry: covers only the work since commit `d05b85a`.

- `src/tooling.py`: `MAX_NOISE = 50` applied in `selected_pools` (table, app, similarity and benchmark follow); the `*` flag also fires when noise holds ≥ 90% of the sample
- `src/model_select.py`, `process_dataset.py`: null data of categorical latent models floored to integers; label vectors dropped inside `bootstrap_gap` (memory)
- `app.py`: "Clusters" tab plots the stored partition, not a re-fit; similarity tab always recomputed with the current selection
- `benchmark.py`: `SUMMARY_VERSION = 3` so cached summaries are rebuilt with the cap
- `CLAUDE.md`, `documenting_changes.md`, `.claude/skills/track/`: documentation updated, `/track` skill added

Impact: app cache cleared (runs recompute); rebuild benchmark summaries with `python benchmark.py --summarize-only`; the outputs of notebooks 4 and 5 predate all of this.

Commit: `d05b85a` (+ uncommitted changes)
