# Contributing to HumanFish

Use [issues](https://github.com/MaoMaoCats/HumanFish/issues) for research questions, independent replications and bug reports. Include enough information to reproduce the observation. For a move disagreement, the game ID and ply usually suffice.

## Comparing models

Describe your hypothesis, baseline and primary metric. Select features and parameters on development games. The March 2013 results are public. If you use them to choose a model, reserve a fresh test split and report its sampling rules, exclusions and seeds.

Compare models on the same game histories. Report both wins and losses in prediction accuracy, including misses outside the candidate pool. Give the search depth, threads, candidate count, compute budget and confidence interval. Report separately any comparisons that hold candidate sets or runtime fixed.

## Submitting changes

1. Create a branch and install the project with `python -m pip install -e '.[dev,training]'` in a virtual environment.
2. For native edits, run `scripts/build_humanfish.sh` first. Edit the patched checkout in `stockfish/src`, then save the complete patch with `git -C stockfish diff HEAD | sed 's/^ $//' > patches/humanfish.patch`.
3. Rebuild after native edits. Run `python -m pytest -q` and `python scripts/audit_results.py` from the repository root.
4. Open a pull request with the motivation, test commands and results. Give new experiments their own output paths so readers can still verify earlier findings.

Keep downloaded games, engine binaries and local caches in the ignored directories. Include dataset provenance, checksums and scripts for reproducing new experiments. Use recorded games or offline analysis for examples.
