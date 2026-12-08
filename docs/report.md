# Learning Heuristics for A* Search with Obstacles

CSCI/ARTI 4550/6550, Artificial Intelligence

University of Georgia

Instructor: Dr. Michael Zahorec

Student: Giang Nguyen Do

## Abstract

This project investigates whether a small neural network can help A* account for walls when estimating the distance to a goal. I compare search effort, complete query time, and path quality separately. The initial distance-only model did not improve over Manhattan A*. Follow-up experiments tested learned tie ordering, smaller networks, prediction reuse, and training on comparisons between queued cells. The final evaluation froze one eight-channel model before generating **120 new maps**. On wall maps, it reduced mean expansions by **24.9%** at size 32×32 and **25.6%** at size 64×64. However, complete query time was **1.90** and **1.58** times Manhattan's time, and some returned paths were longer than optimal. Random-map results were worse in both expansions and runtime. The evidence supports useful search guidance on the tested wall layouts, but not an overall speed advantage. Runtime profiling and controlled follow-ups identify limitations and motivate further work on cheaper guidance with explicit path-quality requirements.

## 1. Research question

A navigation map can contain two locations that look close but require a long route around a wall. Manhattan distance counts horizontal and vertical steps to the goal without considering that detour. It is cheap to calculate and works well with A*, which makes it a strong baseline rather than an easy target.

The question is whether learned obstacle information can improve the search process enough to repay the cost of prediction. Three outcomes matter: how much search work the method performs, how long a complete query takes, and whether the returned route is shortest. Improving one outcome does not imply improvement in the others. In particular, fewer expansions can come with longer paths or slower execution.

This report covers the original experiment and the later frozen-model test. Results from different runs are identified separately because their timings, models, and workloads are not interchangeable.

<!-- pagebreak -->

## 2. Search concepts and related work

A* chooses the next cell to process using the following priority [1]:

$$
f(n) = g(n) + h(n)
$$

Here, n is a cell waiting to be processed. The value g(n) is the cost of the route found so far from the start to n, and h(n) estimates the remaining cost from n to the goal. A* processes a cell with the smallest f(n).
 In this project, moves go up, down, left, or right and each move costs one. Manhattan distance is a lower bound on the remaining route cost. With the implemented search rules, Manhattan A* returns a shortest path. Optimal path length does not mean minimum execution time among all implementations.

An **expansion** occurs when search processes a queued cell and inspects its free neighbors to update possible routes. The counter includes repeated expansions of the same cell. Stale queue entries and stopping at the goal do not increment it. Fewer expansions can reduce neighbor checks and queue updates, but expansion count is not a direct measurement of time.

Weighted A* gives more weight to the distance estimate [2]:

$$
f(n) = g(n) + w h(n)
$$

Here, h(n) is Manhattan distance and w is a weight greater than one. The final comparison uses w = 1.5.
 It provides an inexpensive speed-quality comparison. BFS is another useful control on these unit-cost grids. It can expand more cells while remaining fast because its per-cell operations are simpler.

Learning search guidance has established precedents. Takahashi et al. studied neural heuristic estimation and the choice of training loss [3]. Bhardwaj et al. learned which search node to expand by imitating an oracle [4]. Yonetani et al. combined a convolutional encoder with differentiable A* for end-to-end training [5]. My implementation uses a supervised CNN and an ordinary search loop. The later frontier objective learns preferences between queued cells, but it neither differentiates through A* nor reproduces those full algorithms.

![Figure 1. Actual 32×32 test layouts illustrate random obstacles and walls with gaps. Black cells are blocked. The first layout of each family in the frozen manifest was selected without looking at search outcomes.](../results/presentation_summary/environment_examples.png)

<!-- pagebreak -->

## 3. Model inputs and training

The model receives the complete obstacle map and a goal. It does not generate the map or output a route. The start is supplied separately to A*. The five input planes contain obstacle occupancy, a goal marker, signed row and column offsets from the goal, and Manhattan distance. Row and column offsets are scaled by their corresponding dimension minus one. Distance targets use `max(H + W - 2, 1)` as their scale. Targets are not clipped because obstacle detours can exceed this value.

Reverse BFS provides the exact remaining distance to the goal at each reachable free cell. Blocked and unreachable cells are excluded from the training loss. These exact labels are available during training and evaluation checks, not as inputs to the learned method during timed test searches.

The selected network uses five 3×3 convolution blocks with ReLU activations and dilations 1, 2, 4, 8, and 16. A final 1×1 convolution with Softplus produces nonnegative distance estimates. Eight hidden channels give **2,713 parameters**. These eight channels are internal features, distinct from the five input planes. The theoretical receptive field is 63×63, which does not guarantee accurate behavior on larger maps.

The training objective combines three terms: distance loss, route loss with weight 0.02, and frontier-comparison loss with weight 0.02. Smooth L1 distance loss is averaged within each map-goal example. Route training rewards neighboring moves that reduce the exact remaining distance. Frontier training compares cells waiting in the same Manhattan A* queue using their queued `g` plus exact remaining distance. It favors a cell with a minimum teacher score over a sampled cell with a larger score. Ties and unreachable candidates are excluded. The pair loss uses `softplus(predicted positive score - predicted negative score)`.

| Selected continuation setting | Value |
| --- | --- |
| Parent model | Existing eight-channel, seed-7 route-trained CNN |
| Continuation maps | 512: 256 walls and 256 random |
| Diagnostic validation maps | 32 existing development maps |
| Optimizer | Adam, learning rate 0.0002 |
| Batch and budget | Batch size 16, five epochs, 160 updates |
| Checkpoint rule | Fixed final epoch for each matched branch |

The 512 maps come from an existing training split already used during parent-model development. They are not an additional independent training population. Each map supplies one goal and traces from two starts, with up to eight sampled frontiers per start and eight comparisons per frontier. A matched control uses the same parent and update budget without the frontier term. The final fresh test evaluates only the selected candidate, so it cannot by itself isolate the frontier loss as the cause of its advantage over Manhattan.

At query time, predictions return to distance units, the goal estimate is set to zero, and the shared search loop uses `g + predicted distance`. Predictions change priority but never remove valid neighbors. Because they can overestimate, this direct learned method has no shortest-path guarantee.

<!-- pagebreak -->

## 4. Evaluation design

The final test froze the selected checkpoint and configuration before generating new maps. It excludes all 7,016 earlier layout groups, including rotated duplicates. This prevents reuse of earlier layouts, but does not make the generators themselves new. Random maps use 10% or 25% obstacles. Wall maps use long barriers with gaps and varying orientation. The selected model was developed on 32×32 maps; 64×64 maps test size transfer.

| Test component | Setting |
| --- | --- |
| Families | Random 32, walls 32, random 64, walls 64 |
| Map count | 30 per family, 120 total |
| Queries | Four starts and one goal per map, 480 total |
| Methods | Manhattan A*, Weighted A* 1.5, BFS, learned A* |
| Repetitions | Five shuffled repetitions, **9,600 executions** |
| Execution | One CPU thread, fresh inference per learned query |

Endpoints are sampled without filtering out unreachable cases. Of the 480 queries, 478 were reachable and two were unreachable. All methods found every reachable goal and correctly reported the two unreachable cases. No query ended at a time or expansion limit. Correct reachability is reported separately from returning the shortest route.

The priority-queue methods share a search loop, prefer larger `g` when primary priorities tie, skip stale entries, and allow reopening when a cheaper route is found. All returned paths are checked for endpoints, legal moves, blocked cells, and reported cost. Exact BFS labels provide the reference cost. Weighted A* results are checked against the configured bound.

Complete learned-query time includes input preparation, a fresh CNN prediction, output conversion, search, and path reconstruction. Model loading, warm-up, training, data reads, reference labels, verification, and saving evidence are outside the timer. These timings assume the model is already loaded; they do not measure application startup. Five repetitions reduce timing noise; they are not five independent queries.

For each query, the summary uses the repetition with median total time. It averages queries within maps and maps within families. Time and expansion means include completed no-path searches. Path-quality statistics use reachable queries. In the final-result tables, relative changes and runtime ratios divide family means. Earlier experiments sometimes use means of paired ratios, which are different statistics and are labeled as such.

The 95% intervals for each comparison use 2,000 bootstrap resamples of whole maps, preserving paired method results. They describe variation across the sampled maps for the saved model. They do not estimate uncertainty across training seeds or computers. The saved environment records macOS 15.7.3 on ARM, Python 3.14.3, NumPy 2.5.4, and PyTorch 2.15.0. The later fresh test uses one trained seed, even though the original study used three.

<!-- pagebreak -->

## 5. What the earlier experiments established

The first experiment trained a 32-channel, 38,497-parameter distance-only CNN with three seeds. Its main test used 300 random maps and 1,200 queries. Averaged across the seeds, learned A* took 2.529 ms and expanded 70.6 cells, compared with 0.167 ms and 48.2 expansions for Manhattan A*. It returned optimal paths on 98.3% of found main-test paths. Its wall generalization set also showed more expansions than Manhattan. Those findings apply to the original model and should not replace the later wall result.

The follow-ups examined several possible explanations:

| Study | Finding and implication |
| --- | --- |
| Route training and safe ties | On fresh 32×32 maps, reachable-query expansion ratios were 0.928 on random maps and 0.953 on walls. Keeping Manhattan as the primary priority preserved shortest paths, but prediction cost prevented a runtime win. |
| Smaller networks | Widths of 8 and 4 reduced inference cost relative to 16 channels. All remained slower than the matched Manhattan baseline. Smaller size did not guarantee stronger ordering. |
| Prediction reuse | At 128 starts sharing a wall-map goal, the eight-channel time ratio was 1.001 [0.981, 1.019] versus prepared Manhattan. This was near parity, not an established speedup. |
| Ordering-limit diagnostic | With Manhattan priorities fixed, exact-information tie ordering saved at most 5.3% on the measured wall-32 queries and 4.3% on wall-64. This motivated testing changes to the primary priority. |

The tie-ordering limits apply to the measured validation queries and queue rules, not to all possible A* variants. Additional mixed-data training lowered loss without passing the planned runtime gate. This helped avoid treating lower prediction loss as sufficient evidence of better search.

Separate extensions examined classical landmarks and choosing a method for a known workload. On-demand landmark scores improved changing-goal wall workloads in a fresh classical-method test, while reused reverse BFS remained strong when many starts shared a goal. These results showed that preparation cost and goal reuse matter. They do not establish a neural speed advantage. A 99-parameter method selector was also tested in development. Its initial validation estimate was 9.527 ms per batch versus 9.506 ms for a fixed rule, so that pilot did not establish an advantage over the rule. These were recombined timing estimates rather than live end-to-end selector measurements.

The frontier study returned to the original learned-heuristic objective. The first 128-map continuation did not establish an improvement over its continued-training control. The broader 512-map continuation retained the same 160-update budget and produced the candidate evaluated below. These development choices explain the research path; the final test supports the selected method's measured behavior, not a causal claim that one added loss alone produced the result.

<!-- pagebreak -->

## 6. Final test: search effort and runtime

The selected CNN used fewer expansions on both wall families and more on both random families. At size 32, wall means decreased from 214.43 to 161.12 expansions. At size 64, they decreased from 965.13 to 717.82. The paired differences were -53.31 [-74.00, -34.02] and -247.32 [-354.63, -155.96] expansions. Both whole-map intervals remained below zero.

![Figure 2. Mean expansions per query on the 120 fresh test maps. Counts include repeated expansions and completed unreachable searches. Lower means less measured search work.](../results/presentation_summary/expansions.png)

| Family | Expansion change | Manhattan ms | Learned ms | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| Random 32×32 | +56.3% | 0.099 | 0.574 | 5.77× |
| Walls 32×32 | -**24.9%** | 0.376 | 0.714 | **1.90**× |
| Random 64×64 | +101.7% | 0.248 | 1.640 | 6.62× |
| Walls 64×64 | -**25.6%** | 1.609 | 2.542 | **1.58**× |

Despite the wall expansion reduction, the learned method remained slower in every family. Wall time differences were +0.338 ms [0.280, 0.410] at size 32 and +0.933 ms [0.777, 1.085] at size 64. These intervals support a runtime disadvantage in this run. The result therefore supports a reduction in measured search work on wall layouts, not an overall performance win.

<!-- pagebreak -->

## 7. Final test: path quality and classical controls

Finding a route and finding the shortest route are different outcomes. Manhattan and BFS returned optimal paths on every reachable query. The learned method returned **116/120** optimal wall paths at size 32 but only **79/120** at size 64. The corresponding optimal fractions were **96.7%** and **65.8%**. Its earlier development result of 96/96 optimal wall paths was an observation, not a guarantee.

![Figure 3. Optimal returned paths among reachable queries. Labels give counts, while the vertical axis gives percentages. The horizontal reference is Manhattan's 100% optimal fraction.](../results/presentation_summary/path_quality.png)

| Family | Learned optimal | Mean excess length | Worst excess length |
| --- | ---: | ---: | ---: |
| Random 32×32 | 119/119 | 0.000% | 0.00% |
| Walls 32×32 | **116/120** | 0.145% | 7.41% |
| Random 64×64 | 92/119 | 1.597% | **18.60%** |
| Walls 64×64 | **79/120** | 1.129% | **12.24%** |

A small mean excess can hide individual detours. Consequently, the wall expansion reduction is not an equal-quality comparison. It would be misleading to claim the method simply does the same job with 25% less work.

All three classical controls had lower mean runtime than learned A* in every family. On walls 32, Weighted A* 1.5 took 0.366 ms and BFS 0.367 ms, compared with 0.714 ms for the CNN. On walls 64, they took 1.747 and 1.297 ms, compared with 2.542 ms. BFS expanded more cells but remained faster. This illustrates why expansions cannot substitute for complete timing. Here BFS runs separately for each query; it is not the earlier cached reverse-BFS policy.

<!-- pagebreak -->

## 8. Runtime diagnosis and the meaning of the gain

A separate development profile used 24 wall maps and 96 wall queries. Its instrumented learned wrapper returned the same paths and counters as the unchanged implementation. Search and path reconstruction took about 0.296 ms, and the CNN took another 0.296 ms. Input, output, and other work added roughly 0.039 ms. Manhattan took 0.346 ms in that run. These component measurements explain a bottleneck; they must not be mixed with the fresh-test times as if they were one experiment.

![Figure 4. Development wall-query runtime components. The learned search saving does not repay the cost of predicting the distance field. This profile is separate from the final test.](../results/presentation_summary/runtime_components.png)

The difference between Manhattan's time and learned search alone was about 0.050 ms. That is the budget for all non-search work if search behavior stays fixed. The measured non-search work was about 0.336 ms. If only the CNN became faster and all other components stayed fixed, roughly 0.010 ms would remain for it. These are arithmetic break-even estimates from this profile, not evidence that such a speedup is attainable. On the profiled random maps, learned search alone was already slower than Manhattan.

Two bounded consistency-loss follow-ups addressed repeated expansions. At weight 0.002, repeated wall expansions fell by 26.1% versus the matched control, but total expansions rose by 3.15%, and the time interval crossed zero. The stronger weight also failed to improve overall wall search. These candidates were not selected for the fresh test. Reducing one diagnostic counter is insufficient when total work increases.

The wall result is still worth studying because learned priorities reduced the number of search expansions on previously unused layouts. This identifies a useful behavior that a cheaper method might retain. It does not prove that the model reasons about walls in a particular way, or that reducing prediction cost will preserve its path quality. The latest test has no matched no-obstacle model, and the direct heuristic can trade away optimality. Future improvements remain hypotheses that need controlled tests.

<!-- pagebreak -->

## 9. Limitations, next experiments, and conclusion

The final learned result covers one selected training seed, static synthetic grids, familiar generators, and one CPU environment. It does not establish performance on real navigation maps, dynamic obstacles, weighted terrain, or a different hardware stack. Excluding earlier layouts limits direct overlap but cannot remove similarity between maps from the same generator. Pointwise bootstrap intervals do not capture all uncertainty from model selection and repeated development decisions.

Size transfer remains a weakness. The model accepts a 64×64 input, but its finite receptive field and 32×32 training may limit predictions. Those are possible explanations, not isolated causes. Likewise, the earlier one-seed no-obstacle diagnostic does not explain the final frontier model's wall result. A controlled comparison that removes one part of the selected training procedure would be needed before attributing that result specifically to obstacle input or the frontier objective.

The next study should begin with a bounded question. One option is whether a cheaper prediction mechanism can retain the wall expansion benefit. Another is whether selective guidance, used only on difficult queries or ambiguous decisions, can repay its selection cost. Both must include all preparation and decision time. A model that is faster only because it returns substantially longer paths would need an explicitly different claim.

Before new training, I would fix a path-quality requirement and compare against Manhattan and a tuned inexpensive control on development data. Matched training budgets, multiple seeds, and a no-obstacle control would help separate architecture, objectives, and input information. A successful development candidate would then need another untouched test, ideally including a different wall generator. The completed fresh test should remain evidence rather than become the next tuning set.

The capstone's main contribution is an empirical account of where learned guidance helps and where its cost dominates. The original distance-only model failed to improve either work or time. Safe tie ordering later preserved optimality but offered limited savings. The final direct model reduced wall expansions by about one quarter on new layouts, while inference overhead and path-quality loss prevented an overall improvement over the classical controls.

<!-- pagebreak -->

## 10. Evidence and reproducibility

Project repository: [giangng611/learned-astar](https://github.com/giangng611/learned-astar). The repository contains the source code, experiment settings, selected checkpoints, result summaries, and figures. Generated datasets and full raw records are stored separately and are not all included in Git.

Full raw records remain in the local experiment-output directories; the compact presentation archive does not replace them. The original 162,000-run study and the later 9,600-run fresh test are separate datasets. Counts and conclusions should not be combined as one benchmark.

| Evidence | Repository location |
| --- | --- |
| Original study | `docs/report_original.md`, `results/main/summary.json` |
| Earlier research synthesis | `docs/final_report.md` and its linked archives |
| Selected continuation protocol | `configs/frontier_diversity.toml` |
| Frozen fresh-test protocol | `configs/frontier_fresh_test.toml` |
| Fresh-test runner and verifier | `scripts/run_frontier_fresh_test.py` |
| Archived final summary | `results/presentation_summary/data/fresh_test.json` |
| Figure inputs and checksums | `results/presentation_summary/` |
| Saved model for demonstration | `artifacts/checkpoints/frontier_selected/model.pt` |

The fresh-test verifier regenerates layouts and endpoints, checks exclusions and file hashes, validates saved paths and repeated counters, and recomputes summaries. It does not train the model or rerun the timing benchmark. The terminal demonstration has both a benefit case and a regression case, selected from development data. It illustrates actual paths and counters, but its single-query timing is not evidence for a general speed claim.

## References

1. Hart, P. E., Nilsson, N. J., and Raphael, B. (1968). A formal basis for the heuristic determination of minimum cost paths. *IEEE Transactions on Systems Science and Cybernetics*, 4(2), 100-107. [DOI](https://doi.org/10.1109/TSSC.1968.300136).

2. Pohl, I. (1970). Heuristic search viewed as path finding in a graph. *Artificial Intelligence*, 1(3-4), 193-204. [DOI](https://doi.org/10.1016/0004-3702(70)90007-X).

3. Takahashi, T., Sun, H., Tian, D., and Wang, Y. (2019). Learning heuristic functions for mobile robot path planning using deep neural networks. *ICAPS*, 29(1), 764-772. [Paper record](https://merl.com/publications/TR2019-072).

4. Bhardwaj, M., Choudhury, S., and Scherer, S. (2017). Learning heuristic search via imitation. *PMLR*, 78, 271-280. [Paper](https://proceedings.mlr.press/v78/bhardwaj17a.html).

5. Yonetani, R., Taniai, T., Barekatain, M., Nishimura, M., and Kanezaki, A. (2021). Path planning using Neural A* search. *PMLR*, 139, 12029-12039. [Paper](https://proceedings.mlr.press/v139/yonetani21a.html).

## Technical assistance acknowledgment

OpenAI Codex supported the implementation and troubleshooting of the model-training workflow, including data preparation, reverse-BFS labels, the CNN, training losses, and checkpoint handling. It also supported the search and evaluation code, correctness tests, runtime diagnostics, and terminal demo. The saved configurations, checkpoints, and measurements document the experiments. Further details are recorded in ai_usage.md in the accompanying code.
