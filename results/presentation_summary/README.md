# Presentation figures

These figures summarize the completed frozen-model fresh test and selected development diagnostics. PNG files are suitable for slides; SVG files retain scalable labels and lines.

| Figure | Evidence and meaning |
| --- | --- |
| `expansions` | Mean expansions per query on the 120 fresh maps |
| `runtime` | Mean complete-query time from that same fresh run |
| `path_quality` | Optimal returned paths among reachable fresh-test queries |
| `runtime_components` | Separate development profile, restricted to wall maps |
| `demo_paths` | Selected development illustration with actual returned paths |

The `data` directory preserves the summary values used in the talk. `data_checksums.json` checks those snapshots before rebuilding figures. Each experiment summary also retains its raw-evidence hash, but the full compressed raw records are still in the corresponding `outputs` run directory. Do not describe these summary snapshots as a standalone verification of every raw path.

Run `.venv/bin/python scripts/build_presentation_assets.py` from the project root to rebuild the figures. Demo case selection and source hashes are recorded in `presentation/demo/*.json`; the frozen model copy is in `artifacts/checkpoints/frontier_selected/model.pt`. These copies do not train or modify the selected checkpoint.

For the talk and terminal commands, see the [group recording guide](../../presentation/group_recording_guide.md).
