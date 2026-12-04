# A 10–15 minute individual capstone presentation

Use the separate PowerPoint delivered with this update. It has 12 main slides and three optional backup slides. The older PowerPoint files in this directory cover earlier experiments and should not replace the updated deck. The new deck stays outside the repository. Its [speaker notes](group_speaker_notes.md), figures, and terminal demonstration are available here.

This is Giang's individual capstone. The group format provides an audience and peer questions; it does not divide the project or presentation among coauthors. The existing guide filename is retained so earlier links still work.

## Timing and questions

Aim for 12–13 minutes, including screen switching. The revised slide targets total 12 minutes 5 seconds. Do not present the three backup slides unless a question needs them. If the 15-minute slot includes peer questions, shorten the talk to 10–11 minutes.

| Slides | Topic | Speaking target |
| --- | --- | --- |
| 1–4 | Research question, A*, model, research path | 3:35 |
| 5–9 | Test environments, results, runtime diagnosis | 5:10 |
| 10–12 | Demo, side studies, conclusion | 3:20 |

Giang presents all main slides. Use the backup slides to answer peer questions about baselines, reproducibility, and the meaning of the result.

For a strict ten-minute version, keep only the benefit demo, shorten slide 4 to three sentences, and explain slide 11 in one sentence. For fifteen minutes, give the regression demo more time and explain one backup question. Avoid adding another training run to the recording.

## Terminal demo, about 90 seconds

Before recording, open a terminal in the project root, enlarge the text, and use a wide window. The two maps occupy 68 columns side by side; the table is slightly wider. Test the command once before sharing the screen. The repository contains the exact model copy and both selected development cases, so this demo does not depend on the ignored experiment-output folders.

```bash
.venv/bin/python scripts/presentation_demo.py --live
```

Both returned paths have length 81. Manhattan expands 641 cells; learned A* expands 444. Point out the shared start and goal, the gaps in the walls, and the expansion counts. The lines show returned paths, not an animation of the search frontier. The displayed time is a single live query after warm-up, so use the benchmark slides for runtime conclusions.

If time permits, show the counterexample:

```bash
.venv/bin/python scripts/presentation_demo.py --case regression --live
```

Here both paths have length 103, but learned A* expands 837 cells versus Manhattan's 652. This prevents the demonstration from implying that every map improves. The benefit case is the median expansion ratio among improving development wall queries; the regression case has the largest extra expansion count. They illustrate behavior and are not representative estimates of test performance.

If live execution fails, replay the saved results by removing `--live`. The program labels replay mode explicitly. The slide's map comparison and the saved [benefit transcript](demo/benefit_replay.txt) and [regression transcript](demo/regression_replay.txt) are further backups.

## Figures and evidence

Slide 2 defines an expansion as processing a queued cell and inspecting its neighbors. Repeated processing of the same cell counts again. In this implementation, stale queue entries and goal termination do not increment the expansion counter. Fewer expansions can reduce neighbor checks and queue updates, but do not imply a proportional runtime reduction.

Slide 5 shows actual random-obstacle and wall-with-gap layouts before the result charts. Slides 6–9 label their vertical axes with the metric and units. The conclusion treats cheaper or selective predictions as a future hypothesis: they would need to retain useful guidance while meeting a path-quality target. The current experiment has not demonstrated that overall improvement.

The [figure directory](../results/presentation_summary) contains PNG and SVG versions of expansions, complete runtime, path quality, development runtime components, and the demo paths. The first three figures use the same fresh-test run. The component profile uses a separate development run and is labeled accordingly. The slide charts are editable and show ratios or percentages derived from the same archived values.

Rebuild the figures with the project's plotting dependencies installed:

```bash
.venv/bin/python scripts/build_presentation_assets.py
```

The saved JSON summaries have checksums. Full raw measurements remain in their original experiment output folders; the figure directory is a compact presentation archive, not a replacement for the full evidence. The original fresh-test verification command remains available:

```bash
.venv/bin/python scripts/run_frontier_fresh_test.py verify
```

## Recording checklist

- Rehearse once with a timer and practice switching between slides and terminal.
- Keep speaker notes off the shared audience view.
- State that fewer expansions do not mean a faster query.
- State that direct learned priorities do not guarantee shortest paths.
- Keep the one-seed and synthetic-map limitations in the conclusion.
- Check the recorded audio, demo text, and slide transitions before uploading to eLC.
