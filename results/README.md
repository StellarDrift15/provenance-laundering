# Results

One folder per run, named after `[run].name` in the config.

- `pilot/`: the real pilot. Commit it after the run, including the filled-in CSVs in `human/`.
- `pilot_mock/`: mock runs (git-ignored; numbers are meaningless).

Each stage also writes `<stage>_run_meta.json` with the git commit, config SHA-256,
prompt-manifest digest, Python version and the number of new API calls.

Start with `GATE_REPORT.md`; `gate_report.json` holds every number behind it.
