# Contributing to tabrun

New records, bug reports and questions are all welcome. Open an issue or a pull request on GitHub.

## Submitting a record

1. **Change only editable files.** `train.py`, `prior.py` and new helper files may change. The frozen files listed in
   [Rules](README.md#rules) stay as they are (`run.sh`, `eval/*`, `tools/export_ba.py`, `tools/catboost_ref.py`,
   `slurm/record.sh`, `pyproject.toml`, `uv.lock`). If you think a frozen file is wrong, open an issue first. A
   change to the protocol applies to all later records.
2. **Run at least 8 seeds.** Use `slurm/record.sh NAME "0 1 2 3 4 5 6 7"`, or the
   [manual commands](README.md#without-slurm) if you don't use Slurm. Every launched seed counts and must cross:
   `runs/NAME/launched.txt` lists them all. Don't drop a seed that failed or crossed late.
3. **Check it.** `python eval/metrics.py runs/NAME --prev records/<current record>` must report `"valid": true`
   and a one-sided Welch p < 0.05 against the current record.
4. **Use the same hardware.** The leaderboard is measured on 2× RTX PRO 6000 (64 CPU cores, 256 GB RAM). The step
   time depends on the CPU as well as the GPU (the prior is generated on the CPU during the run). If your
   hardware differs, also re-measure the current record on it with 8 seeds, the way `records/20261111_r5x8`
   re-measured record 5, and check against that run. Say which hardware you used in the pull request.
5. **Add the record folder.** Copy `runs/NAME` without the snapshots (`*.pt`) to `records/YYYYMMDD_rN`, with
   `launched.txt`, `seed*/crossing.json`, `seed*/meta.json`, `seed*/code/`, the logs and the eval JSONs. Check that
   the logs contain no private paths or host names you don't want to publish.
6. **Describe it.** Put a short explanation of what changed and why it is faster in the pull request, with the
   crossing time and step of every seed.
7. **Leave everything else alone.** A record pull request holds only the training code (`train.py`, `prior.py` and
   helper files they need) and the record folder. Don't touch the README, the figures (`assets/`), `tools/` or other
   documentation. The reviewer adds the leaderboard row and updates the README and the figures, in their existing
   design.

Records are reviewed by hand. Rules 1 and 9 (no real data, no network, no files besides the repo code; `--seed`
drives all randomness) are not enforced by a sandbox, so make it easy to see that your change respects them.

## Other contributions

Fixes to the tools, the documentation and the figures are welcome as ordinary pull requests. Please keep changes to
the eval harness separate from record attempts.

By contributing you agree that your contribution is licensed under the Apache License 2.0 (see `LICENSE`).
