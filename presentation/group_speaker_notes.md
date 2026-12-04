# Individual capstone speaker notes

The separate PowerPoint contains the same notes. Giang presents all main slides. Slides 13–15 are optional backup for peer questions. The speaking targets total 12 minutes 5 seconds. Allow about 12–13 minutes with the terminal transition.

## Slide 1: Learning to guide A* around walls

Giang — 0:25

I study whether a small neural network can guide A* around walls more efficiently. A* already finds shortest paths with Manhattan distance. My question is whether learned guidance reduces the work and time needed to find a route. The answer is mixed: I reduce expansions on wall maps, but prediction cost and path quality prevent an overall win.
Source: docs/final_report.md; outputs/frontier_fresh_test/summary.json.

## Slide 2: Shortest paths and search effort

Giang — 1:05

A* chooses the next cell using g plus h. g is the cost already traveled. h estimates the distance still needed. Manhattan counts row and column steps, so it is cheap but ignores detours around walls. Optimal describes the returned path length. It does not mean the algorithm performs the least computation. I evaluate three outcomes separately: expansions, complete time, and path quality.
Source: src/learned_astar/search/core.py; docs/final_report.md.
One expansion means processing a queued cell and checking its free neighbors to update possible routes. The counter includes repeat expansions of the same cell. The implementation excludes stale queue entries and stops on reaching the goal before expanding it. Fewer expansions can reduce neighbor checks and queue updates, but each expansion can have a different cost.

## Slide 3: What the model learns

Giang — 1:10

The network receives a map and a goal, not the start or a precomputed test solution. Its five planes are obstacles, the goal marker, signed row and column offsets, and Manhattan distance. Reverse BFS supplies exact training distances. I also train local route preferences and frontier comparisons using queued g plus exact remaining distance. At inference, the eight-channel CNN outputs one distance estimate per cell. A* uses g plus that estimate and constructs a legal path. The network has 2,713 parameters. Direct learned priorities can overestimate and have no shortest-path guarantee.
Sources: docs/frontier_pilot.md; src/learned_astar/models/network.py; scripts/frontier_learning.py.

## Slide 4: The research path

Giang — 0:55

I first tested direct distance prediction. I then restricted the model to breaking Manhattan ties to preserve shortest paths, tested smaller networks and reuse, and measured the tie-ordering limit. That limit motivated returning to direct priorities and adding frontier comparisons. A broader continuation set produced the selected model. Finally, two consistency penalties reduced repeated expansions but did not improve wall search overall, so I kept the earlier frozen model. These are controlled iterations, not six unrelated claims of success.
Sources: docs/final_report.md; docs/frontier_pilot.md; docs/development_log.md.

## Slide 5: A frozen model on 120 new maps

Giang — 1:05

The two images show actual frozen-test layouts. Random obstacles are scattered individual blocked cells. Walls form longer barriers with gaps that force detours. These are the first 32 by 32 layouts of each family in the manifest, selected without looking at search outcomes. The random example has requested density 0.10; the test also includes density 0.25.

I fixed the checkpoint and protocol before creating the test. There are 30 maps in each of four families. Random maps split evenly between densities 0.10 and 0.25. I exclude all 7,016 earlier layout groups, including rotations. Four starts and one goal per map produce 480 queries, including two unreachable cases. Four methods and five shuffled repetitions produce 9,600 executions. Each learned query includes fresh features and CNN inference. Loading, warm-up, labels, and evidence checks are outside timing. The main comparison is wall-32 expansions alongside path quality and total time. The 64-size and random families are separate checks.
Source: configs/frontier_fresh_test.toml; outputs/frontier_fresh_test/summary.json; scripts/run_frontier_fresh_test.py.
Source for the layouts: results/presentation_summary/data/environment_examples.json.

## Slide 6: About 25% fewer expansions on wall maps

Giang — 1:10

The vertical axis is relative to Manhattan, which equals one. The learned method uses more expansions on random maps, but about one quarter fewer on both wall sizes. The actual wall means are 214.43 versus 161.12 at size 32, and 965.13 versus 717.82 at size 64. Whole-map bootstrap intervals for the paired differences remain below zero in both wall families. This supports a reduction in search work on these sampled families. It does not by itself establish equal-quality efficiency or a runtime win.
Source: fresh_test.json, families.*.methods.*.mean_expanded and paired_differences.expanded.
Why this is promising: the learned priorities reduce the number of search steps needed on these wall families. That identifies a part of the computation where guidance can help. It motivates testing cheaper or selective predictions, while measuring path quality at the same time. A 25% reduction in expansions does not imply a 25% reduction in runtime, and a future overall speedup is still a hypothesis.

## Slide 7: Complete runtime still favors Manhattan

Giang — 0:55

The saved expansions do not repay prediction cost. The learned method takes 1.90 times the Manhattan time on walls-32 and 1.58 times on walls-64. It is also substantially slower on random maps. Every timing includes fresh features, neural inference, search, and path construction. All three classical controls have lower mean time than the learned method in every family in this test. I must not call expansion savings a speedup.
Source: fresh_test.json, families.*.methods.*.mean_total_ms. Times are from the same test run.

## Slide 8: Larger maps expose a path-quality tradeoff

Giang — 0:55

All methods found every reachable goal. That is different from returning the shortest route. The learned model returns 116 of 120 optimal paths on walls-32, but only 79 of 120 on walls-64. The mean excess path length on walls-64 is 1.13%, while the worst is 12.24%. Manhattan and BFS return shortest paths for every reachable query. The earlier 96 out of 96 optimal development paths were an observation, not a guarantee.
Source: fresh_test.json, optimal_paths, reachable_queries, mean_path_ratio and max_path_ratio.

## Slide 9: Why lower search work did not become a win

Giang — 1:05

This slide uses development diagnostics, not fresh-test timing. On the wall profile, search and reconstruction took about 0.296 ms, but the CNN alone took another 0.296 ms. Input, output, and other work add roughly 0.039 ms. Manhattan took 0.346 ms in that run. I also tried consistency training. At weight 0.002, repeated expansions fell 26.1% against the matched control, but total expansions rose 3.15%. The time interval crossed zero. Lower loss and fewer repeats are not sufficient. I stopped that bounded weight check and kept the frozen parent.
Sources: profile.json families.walls; consistency_light.json families.walls. Different development runs must not be compared as a single timing benchmark.

## Slide 10: Terminal demo: the same map and endpoints

Giang — 1:35

Switch to the terminal for about 90 seconds. Run .venv/bin/python scripts/presentation_demo.py --live. Both paths have length 81. Manhattan expands 641 cells and the learned model 444. The path drawing shows the final route, not the sequence of expansions. Point out that lower expansions still need not mean lower time. If time permits, run the regression case: .venv/bin/python scripts/presentation_demo.py --case regression --live. There, the learned model expands 837 versus 652, with the same optimal path length 103. Both are selected development illustrations, not fresh-test averages. If live execution fails, remove --live to replay saved results, or use this slide as the fallback.
Sources: presentation/demo/benefit.json; presentation/demo/regression.json; scripts/presentation_demo.py. Case selection is recorded in each JSON.

## Slide 11: What the side studies add

Giang — 0:40

I also examined stronger classical bounds and selecting a method for a known workload. On-demand landmarks can help changing-goal wall workloads, while reverse BFS is useful when many starts share a goal. A tiny selector chose a method for a batch in development pilots. These are separate extensions: they do not turn the CNN result into a speed win. For this talk, keep the main conclusion focused on learned distance guidance. More details are in the report, not needed for the short recording.
Sources: docs/demand_heuristic_results.md; docs/selector_pilot.md; docs/final_report.md.

## Slide 12: Conclusion and limits

Giang — 1:05

My supported result is that one selected CNN reduced expansions by about 25% on new wall layouts. It remained slower than Manhattan, and larger maps exposed a path-quality tradeoff. The evidence is limited to synthetic static grids, one CPU setup, one selected model seed, and familiar generators. I have not isolated the obstacle channel as the cause of the latest gain. The project contribution is a controlled empirical result with diagnostics explaining the limits, not a new shortest-path algorithm. Future work needs a specific hypothesis, such as cheaper selective inference or broader training, matched development controls, and another untouched test. I should not keep tuning on the completed test. Invite questions.
Source: docs/final_report.md and docs/frontier_pilot.md.
The expansion result provides a reason to test a cheaper way of obtaining useful guidance, not evidence that such a method will necessarily be faster. Any new candidate must also control the loss of path quality. During the break, a bounded development study and a new untouched test would be appropriate.

## Slide 13: Backup: complete fresh-test comparison

Giang — Optional

Use only if asked about the classical baselines. Each entry is mean milliseconds per query. These values all come from the same fresh-test run. BFS here is ordinary per-query search, not a reused reverse-BFS policy. The model also uses fewer wall expansions than BFS but remains slower.
Source: results/presentation_summary/data/fresh_test.json.

## Slide 14: Backup: training and reproducibility

Giang — Optional

The selected model has eight hidden channels and five input planes. Its continuation uses 512 maps, 160 updates, and a fixed final checkpoint. The base parent was already trained on the development source. The frozen test model hash begins 828a44d3. Commands for the full test are prepare, evaluate, and verify under scripts/run_frontier_fresh_test.py. Verification regenerates maps and endpoints, checks layout exclusions and hashes, validates paths and repeated outcomes, and recomputes the summary. For diagrams and results, use the archived summary files and graph builder.
Sources: configs/frontier_diversity.toml; configs/frontier_fresh_test.toml; scripts/run_frontier_fresh_test.py; results/presentation_summary/data_checksums.json.

## Slide 15: Backup: questions to expect

Giang — Optional

If asked whether A* can be beaten: shortest path length cannot improve beyond the optimum, but search work and runtime can. If asked whether the model generates maps: it predicts distances on a supplied map. If asked whether fewer expansions proves useful wall reasoning: it is evidence of useful search behavior on those families, but the latest run does not isolate the obstacle input causally. If asked why BFS is faster with more expansions: per-expansion costs differ, so heap work and CNN inference matter. If asked whether the project failed: the reliable runtime-speedup hypothesis is not supported, while the wall expansion result and controlled diagnostics remain useful findings.
Sources: docs/final_report.md; source code and measured evidence listed in previous slide notes.
