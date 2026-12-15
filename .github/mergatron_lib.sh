# Shared helpers for the gate scripts, mergatron_guard.sh (merging) and
# mergatron_autofix_publish.sh (committing fixes), and for the workflows that read
# mergatron.conf. Source this file; don't run it.

# Print why and stop. Scripts set $who (e.g. "#12") to name the subject.
fail() {
  echo "REFUSED${who:+ $who}: $1"
  exit 1
}

# True if the string in $1 matches any of the bash globs that follow it.
matches_any() {
  local path="$1" pat
  shift
  for pat in "$@"; do
    # Unquoted on purpose: glob match, where "*" also matches "/".
    [[ "$path" == $pat ]] && return 0
  done
  return 1
}

# Read settings from the file in $1: "key = value" lines, where repeated keys
# add values. Unknown keys are errors, so a typo can't loosen a gate. Then
# fill in what the mode implies for anything the file leaves out.
load_conf() {
  local conf="$1" key value
  [[ -f "$conf" ]] || fail "no $conf, so this gate is closed"
  mode=""
  # The triage workflow.
  max_prs_per_run=5
  mentions=on
  annoyance=""
  max_comment_words=120
  # Merging (mergatron_guard.sh).
  merge_kinds=()
  allow_no_ci=no
  base_branch=""
  merge_method=squash
  max_changed_lines=0
  docs_paths=()
  block_labels=()
  block_branches=()
  deps_branches=()
  deps_paths=()
  # Fixing (mergatron_autofix_publish.sh).
  autofix=""
  autofix_prs=""
  autofix_issues=""
  merge_own_fixes=""
  autofix_max_files=10
  autofix_max_changed_lines=200
  autofix_paths=()
  autofix_retries=""
  # Opening issues (mergatron_issue.sh).
  scan=off
  scan_max_issues=3
  # Both.
  test_paths=()
  protected=()
  while IFS='=' read -r key value || [[ -n "$key" ]]; do
    key="${key//[[:space:]]/}"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    case "$key" in
      "" | \#*) ;;
      mode) mode="$value" ;;
      max_prs_per_run) max_prs_per_run="$value" ;;
      mentions) mentions="$value" ;;
      annoyance) annoyance="$value" ;;
      max_comment_words) max_comment_words="$value" ;;
      merge) merge_kinds+=("$value") ;;
      allow_no_ci) allow_no_ci="$value" ;;
      base_branch) base_branch="$value" ;;
      merge_method) merge_method="$value" ;;
      max_changed_lines) max_changed_lines="$value" ;;
      docs_paths) docs_paths+=("$value") ;;
      block_label) block_labels+=("$value") ;;
      block_branch) block_branches+=("$value") ;;
      deps_branch) deps_branches+=("$value") ;;
      deps_paths) deps_paths+=("$value") ;;
      autofix) autofix="$value" ;;
      autofix_prs) autofix_prs="$value" ;;
      autofix_issues) autofix_issues="$value" ;;
      merge_own_fixes) merge_own_fixes="$value" ;;
      autofix_max_files) autofix_max_files="$value" ;;
      autofix_max_changed_lines) autofix_max_changed_lines="$value" ;;
      autofix_paths) autofix_paths+=("$value") ;;
      autofix_retries) autofix_retries="$value" ;;
      scan) scan="$value" ;;
      scan_max_issues) scan_max_issues="$value" ;;
      test_paths) test_paths+=("$value") ;;
      protected) protected+=("$value") ;;
      *) fail "unknown setting '$key' in $conf" ;;
    esac
  done <"$conf"

  # A missing mode means the safest one.
  [[ -n "$mode" ]] || mode=conservative
  [[ "$mode" =~ ^(conservative|normal|mayhem)$ ]] || fail "bad mode '$mode' in $conf"
  if [[ ${#merge_kinds[@]} -eq 0 ]]; then
    case "$mode" in
      normal) merge_kinds=(docs deps tested) ;;
      mayhem) merge_kinds=(docs deps tested reviewed) ;;
    esac
  fi
  if [[ -z "$autofix" ]]; then
    autofix=on
    [[ "$mode" != conservative ]] || autofix=off
  fi
  # autofix sets both kinds of fix; autofix_prs and autofix_issues override it.
  [[ -n "$autofix_prs" ]] || autofix_prs="$autofix"
  [[ -n "$autofix_issues" ]] || autofix_issues="$autofix"
  if [[ -z "$merge_own_fixes" ]]; then
    merge_own_fixes=no
    [[ "$mode" != mayhem ]] || merge_own_fixes=yes
  fi
  # Conservative never commits or merges, whatever the file says.
  if [[ "$mode" == conservative ]]; then
    autofix=off autofix_prs=off autofix_issues=off merge_own_fixes=no
  fi
  # A missing annoyance line means the scheduled sweep alone.
  [[ -n "$annoyance" ]] || annoyance=cron
  local a
  for a in ${annoyance//,/ }; do
    [[ "$a" =~ ^(cron|open|push|revisit|none)$ ]] || fail "bad annoyance '$a' in $conf"
  done
  # Retries need issue fixes: the bot only retries its own autofix/issue-* PRs.
  [[ -n "$autofix_retries" ]] || autofix_retries=3
  [[ "$autofix_issues" == on ]] || autofix_retries=0
  return 0
}

# True if $1 (cron, open, push, or revisit) is in the annoyance setting:
# the bot acts on PRs that way without being asked.
annoys() {
  local a
  for a in ${annoyance//,/ }; do
    [[ "$a" != "$1" ]] || return 0
  done
  return 1
}

# Read a PR's JSON (with statusCheckRollup) on stdin and print the state of
# its checks: none, pending, failed (a check failed and none are still
# running), passed (all green), or other (e.g. cancelled, or waiting for
# approval). Green means what mergatron_guard.sh accepts.
ci_state() {
  jq -r '[.statusCheckRollup[]?
      | (((.conclusion // "") | if . == "" then null else . end) // .status // .state // "")
      | ascii_upcase] as $r
    | if ($r | length) == 0 then "none"
      elif any($r[]; IN("QUEUED", "IN_PROGRESS", "PENDING", "EXPECTED", "WAITING", "REQUESTED")) then "pending"
      elif any($r[]; IN("FAILURE", "TIMED_OUT", "STARTUP_FAILURE", "ERROR")) then "failed"
      elif all($r[]; IN("SUCCESS", "NEUTRAL", "SKIPPED")) then "passed"
      else "other" end'
}

# The bot keeps its state for an autofix PR in a hidden line of the PR body:
#   <!-- mergatron: requester=<handle> retries=<n> -->
# Read a PR body on stdin and print the value of key $1 from its last such
# line, or nothing.
marker_value() {
  local line
  line=$(grep -oE '<!-- mergatron: [^>]*-->' | tail -n 1 || true)
  sed -nE "s/.*[[:space:]]$1=([A-Za-z0-9_-]+).*/\1/p" <<<"$line"
}

# Replay the bot's earlier attempt, the branch $1 (e.g. origin/autofix/issue-5),
# onto the checked-out commit, as one local commit that is never pushed.
# The publish script later commits the whole change, earlier attempt
# included, onto the commit it started from. Parts that conflict keep
# conflict markers for Claude to resolve. Prints the files with conflicts.
# Returns 1, changing nothing, if there is nothing to replay or it can't be
# applied at all.
replay_attempt() {
  local branch="$1" patch base
  base=$(git merge-base HEAD "$branch") || return 1
  patch=$(mktemp)
  git diff --binary "$base" "$branch" >"$patch"
  git apply --3way "$patch" >/dev/null 2>&1 || true
  rm -f "$patch"
  git diff --name-only --diff-filter=U
  git add -A
  if git diff --cached --quiet; then
    return 1
  fi
  git -c user.name=mergatron -c user.email=mergatron@users.noreply.github.com \
    commit -q --no-verify -m "Earlier attempt from $branch, replayed (not pushed)"
}
