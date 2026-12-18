# Mergatron preferences for hackingmaterials/matminer

Made by `setup.sh` in mergatron at commit `26e40eb`.

Keep this file in the repository's `.github/`, with the other mergatron
files. When mergatron changes, it makes new files from these
preferences instead of asking again. In mergatron, either:

- ask your agent: "Read CUSTOMIZE.md and update the mergatron files for
  hackingmaterials/matminer from its MY_PREFERENCES.md", or
- run `./setup.sh --preferences path/to/MY_PREFERENCES.md`. This reuses
  the setup options, but not the customizations: make those again from
  the list below.

## Setup options

`setup.sh --preferences` reads this block. Each line is a `setup.sh`
option without its `--`, then `=` and a value. `maintainer` repeats,
escalation contact first. Edit a line to change what the next run uses.

```text
repo = hackingmaterials/matminer
mode = normal
maintainer = @ardunn
maintainer = @computron
cron = weekly
max-prs = 10
mentions = on
autofix = on
pip-tools = no
allow-no-ci = no
autofix-retries = 3
ci-workflow = Testing
scan = on
scan-cron = 0 16 1 * *
max-issues = 3
```

## Files

What this setup made, in the repository's `.github/`. Copying newer files
over these doesn't remove the ones an update no longer makes, so
`setup.sh --preferences` lists those for you to delete.

- `mergatron_rules.md`
- `mergatron.conf`
- `mergatron_lib.sh`
- `mergatron_git.sh`
- `mergatron_comment.sh`
- `mergatron_label.sh`
- `workflows/mergatron.yml`
- `mergatron_guard.sh`
- `mergatron_autofix_rules.md`
- `mergatron_autofix_publish.sh`
- `workflows/mergatron_autofix.yml`
- `mergatron_scan_rules.md`
- `mergatron_issue.sh`
- `workflows/mergatron_scan.yml`
- `MY_PREFERENCES.md`

## Customizations

**Answers:**

- Custom guidance (2026-12-14): "make it less likely to escalate,
  everything gets fucking escalated here."
- "Escalate less" wording (2026-12-14): "Fine write it into preferences
  in not so many words, and push to matminer."
- Scan (2026-12-17): "Monthly, turn it on." (`scan = on`, `scan-cron =
  0 16 1 * *`: the 1st of each month, 9am Pacific.)
- Lock files (2026-12-18): "Fix it" for issue #983 ("Should upgrade to uv
  for tests and consider *not* locking requirements"): `pip-tools = no`.
  The lock files and `workflows/upgrade-dependencies.yml` are gone; CI
  installs from `pyproject.toml` with uv.
- Nothing else recorded: the setup conversation wasn't saved. Apart from
  "Escalate less", the changes below are every difference between the
  files in use and what `setup.sh` made for the options above.

**Changes** (files by their current names):

- **Escalate less** (agent wording, confirmed, then shortened as asked),
  for the custom guidance above. In `mergatron_rules.md`, "Domain risk
  areas", the "None listed yet" bullet becomes:

  ```markdown
  - Data files and dataset metadata: `src/matminer/utils/data_files/` and
    `src/matminer/datasets/dataset_metadata.json`
  ```

  And "1. Escalate to a maintainer" ends with:

  ```markdown
  **In this repo, escalate less.** These override the lists above:

  - Don't escalate a bug fix because it changes computed values, tolerances,
    or a test's expected values, if it is under 100 changed lines of code,
    has a regression test, and you are 90%+ confident the new values are
    right. Treat it as `tested` in rule 2, and say which values change.
  - An issue nobody answered is not a disagreement. Escalate its fix only
    if the behavior may be intended.
  - Merge a dependency PR with green CI, major version jumps included,
    unless the package is under `dependencies` in `pyproject.toml`.
  - CI waiting for a maintainer's approval: follow rule 3, with no `review
    requested` label.
  - Still escalate renamed or removed public names or feature labels,
    changes to `BaseFeaturizer` or other shared code, and new featurizers
    or datasets.
  ```

- `mergatron.conf`: `merge_own_fixes = yes`
- `mergatron.conf`: `autofix_max_changed_lines = 1000`
- `mergatron_rules.md`, "Maintainers": the "Additional escalation" bullet
  becomes the text below, and "Other maintainers" reads
  `@computron (see above for the only cases to tag them)`.

  ```markdown
  - Additional escalation: @computron, only in these two cases. Otherwise
    tag the default maintainer.
    - Escalate to @computron only for extremely wide or sweeping changes to
      core parts of the code, such as `BaseFeaturizer`, or for adding an
      entirely new kind of feature.
    - A PR that adds new datasets or featurizers: once it is finished and
      correct, you may ask @computron to confirm approval. Do this sparingly.
      Never tag @computron about broken or incorrect PRs.
  ```
- `mergatron_rules.md`, "1. Escalate to a maintainer": the version-pins
  exception reads "(other than the automated dependency PR or the bot's own
  `autofix/*` PRs)".
- `mergatron_rules.md`, "2. Auto-merge": one more requirement:

  ```markdown
  - The PR is a real improvement to matminer, not a change for its own
    sake. If you doubt this, don't merge; escalate.
  ```
- `mergatron_rules.md`, "Writing comments", "Style for this repo":

  ```markdown
  - Notify sparingly. Don't tag maintainers for routine matters; @-mention
    someone only when you escalate or need a maintainer's action.
  - Use GitHub alerts only when they help. You don't have to use them.
  ```
- `mergatron_autofix_rules.md`, section 1: decline "when the cause is in a
  dependency and changing its version doesn't fix it", not for every
  dependency cause.
- `mergatron_autofix_rules.md`, section 2: take "add or upgrade
  dependencies" out of the "Never" bullet, and add before it:

  ```markdown
  - **Dependencies:** you may add, upgrade, or re-pin dependencies in
    `pyproject.toml` (and `requirements/`) when the fix or request needs it.
    Say which and why in the summary.
  ```
