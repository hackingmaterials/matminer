#!/usr/bin/env bash
# Commit Claude's change, only if it passes these checks. Claude runs this
# once, with no arguments, from the code checkout, as its only way to write.
# mergatron_autofix.yml copies it outside the checkout first, next to mergatron.conf,
# mergatron_lib.sh, and base.sha (the commit Claude started from).
#
# For an issue: commit to autofix/issue-<n> and open a PR that fixes it
# (a draft, unless merge_own_fixes = yes). For a PR: add one commit to it.
# For a PR from a fork, which the bot can't push to: add the commit to a
# copy of it, autofix/pr-<n>, opened as a PR that links back.
# Posts the result, or why it refused, on the issue or PR. Uses the token
# in GH_TOKEN or GITHUB_TOKEN (the Claude app's, so CI runs on the result).
#
# The workflow may also leave these files next to it:
#   issue       the issue to fix, when the request came from the bot's own
#               PR for it, or from CI failing there. Results go to NUMBER.
#   retry       which automatic retry this is (1, 2, ...): CI failed on the
#               bot's PR and no person asked. Missing means a person asked.
#   replay.sha  the bot's earlier attempt, replayed onto base.sha as one
#               local commit. Claude's own edits are what comes after it.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
source "$here/mergatron_lib.sh"
# The workflow locks this script's folder (root-owned, read-only) before
# Claude runs, so what the script writes goes in a folder of its own.
work="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/mergatron-work"
mkdir -p "$work"
date >"$work/ran"

# Git runs commands named in its config, and Claude could have written the
# checkout's .git/config or the runner's global config (issue #50). So no
# git command here reads either: git uses a repository of its own, under the
# work folder, that borrows the checkout's commits and reads its files, and
# no global or system config. gh reads no config and no git remote either.
checkout=$(pwd)
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_PAGER=cat
export GH_CONFIG_DIR="$work/gh" GH_REPO="${GITHUB_REPOSITORY:-}"
cd "$work"

# Who asked, about what: set by mergatron_autofix.yml, not by Claude.
number="${NUMBER:-}"
requester="${REQUESTER:-}"
[[ "$number" =~ ^[0-9]+$ ]] || fail "'$number' is not an issue or PR number"
who="#$number"
[[ "$requester" =~ ^[A-Za-z0-9][A-Za-z0-9-]*$ ]] || fail "'$requester' is not a GitHub username"
target_number="$number"
if [[ -f "$here/issue" ]]; then target_number=$(cat "$here/issue"); fi
[[ "$target_number" =~ ^[0-9]+$ ]] || fail "'$target_number' is not an issue number"
retry=0
if [[ -f "$here/retry" ]]; then retry=$(cat "$here/retry"); fi
[[ "$retry" =~ ^[0-9]+$ ]] || fail "bad retry '$retry'"

# After an automatic retry, hand the PR to the person who asked for the fix.
# The label stops further retries and bot merges until a person removes it.
hand_off() {
  [[ "$retry" -gt 0 ]] || return 0
  gh label create "review requested" >/dev/null 2>&1 || true
  gh api -X POST "repos/{owner}/{repo}/issues/$number/labels" -f "labels[]=review requested" >/dev/null || true
}

# From here on, a refusal is also posted where the change was asked for, and
# so is any unexpected error.
refuse() {
  posted=true
  gh issue comment "$number" --body "@$requester Not published: $1." >/dev/null || true
  hand_off
}
fail() {
  echo "REFUSED $who: $1"
  refuse "$1"
  exit 1
}
posted=false
on_exit() {
  local status=$?
  [[ $status -eq 0 || $posted == true ]] || refuse "an unexpected error stopped it; see the workflow log"
}
trap on_exit EXIT

# Read and check the settings.
load_conf "$here/mergatron.conf"
[[ "$mode" != conservative ]] || fail "mode is conservative, so the bot never commits"
[[ "$autofix_prs" =~ ^(on|off)$ ]] || fail "bad autofix_prs '$autofix_prs'"
[[ "$autofix_issues" =~ ^(on|off)$ ]] || fail "bad autofix_issues '$autofix_issues'"
[[ "$merge_own_fixes" =~ ^(yes|no)$ ]] || fail "bad merge_own_fixes '$merge_own_fixes'"
[[ "$autofix_max_files" =~ ^[0-9]+$ ]] || fail "bad autofix_max_files '$autofix_max_files'"
[[ "$autofix_max_changed_lines" =~ ^[0-9]+$ ]] || fail "bad autofix_max_changed_lines '$autofix_max_changed_lines'"
[[ "$autofix_retries" =~ ^[0-9]+$ ]] || fail "bad autofix_retries '$autofix_retries'"
token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
[[ -n "$token" ]] || fail "no GitHub token"

# Check the target is open, and whether it is an issue or a PR.
info=$(gh api "repos/{owner}/{repo}/issues/$target_number")
[[ $(jq -r .state <<<"$info") == open ]] || fail "not open"
title=$(jq -r .title <<<"$info")
target="issue"
[[ $(jq 'has("pull_request")' <<<"$info") == false ]] || target="pr"
[[ ! -f "$here/issue" || "$target" == issue ]] || fail "#$target_number is not an issue"
if [[ "$target" == pr ]]; then
  [[ "$autofix_prs" == on ]] || fail "autofix_prs is off in mergatron.conf"
else
  [[ "$autofix_issues" == on ]] || fail "autofix_issues is off in mergatron.conf"
fi
base=$(cat "$here/base.sha")
[[ "$base" =~ ^[0-9a-f]{40}$ ]] || fail "bad base commit '$base'"

# The bot's own repository: the checkout's commits through alternates, and a
# remote with no credentials (push and fetch pass the token). It lists no
# alternate refs, so git runs nothing in the checkout's repository.
[[ "$GH_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || fail "bad repository '$GH_REPO'"
repo="$work/repo.git"
rm -rf "$repo"
git init -q --bare "$repo"
export GIT_DIR="$repo"
git config core.bare false
git config core.alternateRefsCommand true
echo "$checkout/.git/objects" >"$repo/objects/info/alternates"
# The workflow keeps its trusted copy of .github in the checkout.
echo "/.mergatron-trusted/" >>"$repo/info/exclude"
git cat-file -e "$base^{commit}" || fail "base commit $base is not in the checkout"
git remote add origin "${GITHUB_SERVER_URL:-https://github.com}/$GH_REPO"
auth=$(printf 'x-access-token:%s' "$token" | base64 | tr -d '\n')
# Usage: remote push|fetch|ls-remote <args>
remote() { git -c http.extraheader="AUTHORIZATION: basic $auth" "$@"; }

# Take Claude's summary and change out of the working tree, which this
# leaves as it is. The change is everything since base.sha, any replayed
# earlier attempt included. Files the action resets to the default branch's
# version on PRs are left out.
summary=$(cat "$checkout/.autofix_summary.md" 2>/dev/null || true)
[[ -n "$summary" ]] || summary="The autofix bot left no summary; see the workflow run."
skip=(':!.autofix_summary.md' ':!.claude' ':!.claude-pr' ':!.claude.json' ':!.mcp.json' ':!.gitmodules'
  ':!.ripgreprc' ':!CLAUDE.md' ':!CLAUDE.local.md' ':!.husky')
patch="$work/autofix.patch"
export GIT_INDEX_FILE="$work/index"
git read-tree "$base"
GIT_WORK_TREE="$checkout" git -C "$checkout" add -A
# Whether Claude changed anything itself, after the replayed attempt: the
# checkout's HEAD is the replayed attempt, if any, else base.sha.
head=$(cat "$here/replay.sha" 2>/dev/null || echo "$base")
[[ "$head" =~ ^[0-9a-f]{40}$ ]] || fail "bad replayed commit '$head'"
own_change=yes
if git diff --cached --quiet "$head" -- . "${skip[@]}"; then own_change=no; fi
git diff --cached --binary "$base" -- . "${skip[@]}" >"$patch"
# Nothing published may hold a secret: not the summary, which is posted,
# nor any line the change adds, which is pushed (issue #35).
refuse_secrets "$summary"
refuse_secrets "$(grep '^+' "$patch" || true)"

# No change: report back and stop.
if [[ ! -s "$patch" ]]; then
  gh issue comment "$number" --body "$summary

No code changed."
  hand_off
  echo "NO CHANGE for #$number"
  exit 0
fi

# An automatic retry where Claude changed nothing: it judged the failure
# isn't one it can fix (the summary says why), so a person takes over.
if [[ "$retry" -gt 0 && "$own_change" == no ]]; then
  gh issue comment "$number" --body "$summary

@$requester I can't fix this CI failure; it needs a person."
  hand_off
  echo "HANDED OFF #$number"
  exit 0
fi

default=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name)

# For a PR, check its branch first: in this repo, not the default branch,
# and unchanged since Claude started.
fork=no
if [[ "$target" == pr ]]; then
  pr=$(gh pr view "$number" --json headRefName,headRefOid,isCrossRepository,author)
  if [[ $(jq -r .isCrossRepository <<<"$pr") == false ]]; then
    branch=$(jq -r .headRefName <<<"$pr")
    [[ "$branch" != "$default" ]] || fail "its branch is the default branch"
    [[ $(jq -r .headRefOid <<<"$pr") == "$base" ]] || fail "the PR changed while the bot worked; ask again"
  else
    # A fork: work on the bot's copy, autofix/pr-<n>, started from the PR's
    # head. Continue the copy if it exists; else start from the PR itself.
    # Only with fork_copy on: the copy's CI runs the fork's code with this
    # repository's secrets.
    [[ "$fork_copy" == on ]] || fail "the PR is from a fork, and fork_copy is off in mergatron.conf"
    fork=yes
    branch="autofix/pr-$number"
    remote fetch -q origin "+refs/heads/$default:refs/remotes/origin/$default"
    if [[ -n "$(remote ls-remote origin "refs/heads/$branch")" ]]; then
      remote fetch -q origin "+refs/heads/$branch:refs/remotes/origin/$branch"
    fi
    old=$(git rev-parse -q --verify "refs/remotes/origin/$branch" || true)
    if [[ -n "$old" ]]; then
      [[ "$old" == "$base" ]] || fail "$branch changed while the bot worked; ask again"
    else
      [[ $(jq -r .headRefOid <<<"$pr") == "$base" ]] || fail "the PR changed while the bot worked; ask again"
    fi
    # Once copied, the contributor's code runs in this repository's CI, with
    # its secrets. Never copy changes to protected files, CI included.
    from=$(git merge-base "origin/$default" "$base")
    while IFS= read -r f; do
      [[ -z "$f" ]] || ! matches_any "$f" ${protected[@]+"${protected[@]}"} ||
        fail "the PR changes protected file $f, so the bot won't copy it into this repository"
    done < <(git diff --name-only "$from" "$base")
  fi
fi

# Check the patch applies to the commit Claude started from.
git read-tree "$base"
git apply --cached --check "$patch" || fail "the change does not apply to $base"

# A replayed attempt that conflicted must have had its conflicts resolved.
! grep -qE '^\+(<<<<<<<|>>>>>>>)( |$)' "$patch" || fail "the change has conflict markers left in"

# Allow only edits and plain file creations or deletions: no renames, mode
# changes, executables, symlinks, or submodules.
plain='^ (create|delete) mode 100644 '
deletion='^ delete mode 100644 (.*)$'
shapes=$(git apply --summary "$patch")
deletions=""
while IFS= read -r line; do
  [[ -z "$line" || "$line" =~ $plain ]] || fail "the change has '${line# }'"
  if [[ "$line" =~ $deletion ]]; then
    deletions+="${BASH_REMATCH[1]}"$'\n'
  fi
done <<<"$shapes"

# Check each file: not binary (unless deleted), not protected, inside
# autofix_paths if any are listed. Count files, lines, and test files, and
# whether it adds or edits code: anything not deleted, docs, or a test.
numstat=$(git apply --numstat "$patch")
n_files=0
n_lines=0
has_test=false
has_code=false
while IFS=$'\t' read -r added deleted path; do
  [[ -n "$path" ]] || continue
  is_deleted=false
  ! grep -qxF -- "$path" <<<"$deletions" || is_deleted=true
  if [[ "$added" == - ]]; then
    [[ "$is_deleted" == true ]] || fail "the change has binary file $path"
    added=0 deleted=0
  fi
  [[ "$path" != \"* ]] || fail "the change has unusual file name $path"
  ! matches_any "$path" ${protected[@]+"${protected[@]}"} || fail "it touches protected file $path"
  if [[ ${#autofix_paths[@]} -gt 0 ]]; then
    matches_any "$path" "${autofix_paths[@]}" || fail "it changes $path, which is not in autofix_paths"
  fi
  if matches_any "$path" ${test_paths[@]+"${test_paths[@]}"}; then
    has_test=true
  elif [[ "$is_deleted" == false ]] && ! matches_any "$path" ${docs_paths[@]+"${docs_paths[@]}"}; then
    has_code=true
  fi
  n_files=$((n_files + 1))
  n_lines=$((n_lines + added + deleted))
done <<<"$numstat"
[[ "$n_files" -gt 0 ]] || fail "the change has no files"
[[ "$n_files" -le "$autofix_max_files" ]] || fail "$n_files files changed (limit $autofix_max_files)"
[[ "$n_lines" -le "$autofix_max_changed_lines" ]] ||
  fail "$n_lines lines changed (limit $autofix_max_changed_lines)"

bot_name="claude[bot]"
bot_email="209825114+claude[bot]@users.noreply.github.com"
old_bot_email="41898282+github-actions[bot]@users.noreply.github.com"
# Usage: commit <message>. The patch, as one commit on base.sha, in $new.
commit() {
  git read-tree "$base"
  git apply --cached "$patch"
  new=$(GIT_AUTHOR_NAME="$bot_name" GIT_AUTHOR_EMAIL="$bot_email" \
    GIT_COMMITTER_NAME="$bot_name" GIT_COMMITTER_EMAIL="$bot_email" \
    git commit-tree "$(git write-tree)" -p "$base" -m "$1")
}
# Push with the token; the repository keeps no credentials of its own.
push() { remote push -q "$@"; }

if [[ "$fork" == yes ]]; then
  # A fork's PR: commit to the copy, then open or update its PR, which
  # carries the contributor's commits and the bot's.
  commit "Apply changes requested by @$requester to #$number"
  push --force-with-lease="refs/heads/$branch:$old" origin "$new:refs/heads/$branch"
  sha=$(git rev-parse --short "$new")
  author=$(jq -r .author.login <<<"$pr")
  draft=(--draft)
  if [[ "$merge_own_fixes" == yes ]]; then draft=(); fi
  body="$summary

Builds on #$number by @$author: its commits, plus the changes @$requester asked for. The bot can't push to a fork, so it works on this copy. Merging this merges #$number's commits too.

<!-- mergatron: requester=$requester retries=0 -->"
  url=$(gh pr list --head "$branch" --state open --json url,isCrossRepository \
    --jq '[.[] | select(.isCrossRepository | not)][0].url // empty')
  if [[ -z "$url" ]]; then
    url=$(gh pr create ${draft[@]+"${draft[@]}"} --base "$default" --head "$branch" --title "#$number with requested changes: $title" --body "$body")
  else
    gh pr edit "$url" --body "$body" >/dev/null
  fi
  gh pr comment "$number" --body "$summary

The bot can't push to a fork, so it pushed $sha to a copy of this PR: $url. @$author, your commits are in it. Its CI runs this PR's code with this repository's secrets."
  echo "PUSHED $sha to $branch for #$number: $url"
  exit 0
fi

if [[ "$target" == pr ]]; then
  # A PR: add one commit to its branch. The lease makes the push fail if the
  # branch moved since the check above.
  commit "Apply changes requested by @$requester"
  push --force-with-lease="refs/heads/$branch:$base" origin "$new:refs/heads/$branch"
  sha=$(git rev-parse --short "$new")
  gh pr comment "$number" --body "$summary

Pushed $sha."
  echo "PUSHED $sha to #$number"
  exit 0
fi

# An issue: the base must be on the default branch, and a fix that adds or
# edits code must change a test file if test_paths are listed. Changes that
# only touch docs or delete files need no test. Fetch the default branch and
# the bot's branch, if any, as they are now; base.sha is what the bot has.
git update-ref refs/mergatron/base "$base"
branch="autofix/issue-$target_number"
remote fetch -q origin "+refs/heads/$default:refs/remotes/origin/$default"
if [[ -n "$(remote ls-remote origin "refs/heads/$branch")" ]]; then
  remote fetch -q origin "+refs/heads/$branch:refs/remotes/origin/$branch"
fi
git merge-base --is-ancestor "$base" "origin/$default" || fail "$base is not on $default"
[[ ${#test_paths[@]} -eq 0 || "$has_test" == true || "$has_code" == false ]] ||
  fail "no test changed; a code fix needs a regression test"

# Don't overwrite commits someone else pushed to the bot's branch.
old=$(git rev-parse -q --verify "refs/remotes/origin/$branch" || true)
if [[ -n "$old" ]]; then
  others=$(git log --format=%ae "origin/$default..$old" | grep -vxF -e "$bot_email" -e "$old_bot_email" || true)
  [[ -z "$others" ]] || fail "someone else pushed to $branch; not overwriting it"
fi

# Commit on a fresh branch from the base. This also rebases the bot's
# earlier attempt, if it was replayed, onto the current default branch.
commit "Fix #$target_number: $title"

# The same files as the branch already has: there is nothing to push.
if [[ -n "$old" && "$(git rev-parse "$new^{tree}")" == "$(git rev-parse "$old^{tree}")" ]]; then
  gh issue comment "$number" --body "$summary

No code changed."
  hand_off
  echo "NO CHANGE for #$number"
  exit 0
fi

# Push. The lease makes the push fail if the branch moved since the check
# above.
push --force-with-lease="refs/heads/$branch:$old" origin "$new:refs/heads/$branch"
sha=$(git rev-parse --short "$new")

# Open a PR, or update the one already open for this branch. Only with
# merge_own_fixes = yes is it ready to merge; otherwise it's a draft.
# The hidden last line keeps who asked and how many automatic retries ran;
# a person's request starts the count again.
draft=(--draft)
if [[ "$merge_own_fixes" == yes ]]; then
  draft=()
fi
body="$summary

Fixes #$target_number

<!-- mergatron: requester=$requester retries=$retry -->"
url=$(gh pr list --head "$branch" --state open --json url,isCrossRepository \
  --jq '[.[] | select(.isCrossRepository | not)][0].url // empty')
if [[ -z "$url" ]]; then
  url=$(gh pr create ${draft[@]+"${draft[@]}"} --base "$default" --head "$branch" --title "Fix #$target_number: $title" --body "$body")
  verb=Opened
else
  gh pr edit "$url" --body "$body" >/dev/null
  verb=Updated
fi

# Tell the requester, where they asked.
if [[ "$retry" -gt 0 ]]; then
  gh issue comment "$number" --body "$summary

Pushed $sha (automatic retry $retry of $autofix_retries). CI runs again."
elif [[ "$number" != "$target_number" ]]; then
  gh issue comment "$number" --body "$summary

Pushed $sha."
else
  gh issue comment "$number" --body "$verb $url; please review."
fi
echo "PUBLISHED $url"
