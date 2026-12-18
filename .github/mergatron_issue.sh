#!/usr/bin/env bash
# Open one issue, only if scan = on in mergatron.conf (next to this script),
# this run has opened fewer than scan_max_issues, no issue (open or closed)
# has the same title, and the body has at most max_comment_words outside its
# <details> section. Labels it "found by bot". This is the scan bot's only
# way to open issues.
#
#   .github/mergatron_issue.sh "<title>" "<markdown body>"
set -euo pipefail

here="$(dirname "$0")"
source "$here/mergatron_lib.sh"

usage='usage: mergatron_issue.sh "<title>" "<body>"'
title="${1:?$usage}"
body="${2:?$usage}"
who="new issue"
label="found by bot"

load_conf "$here/mergatron.conf"
[[ "$scan" == on ]] || fail "scan is off in mergatron.conf"
[[ "$scan_max_issues" =~ ^[0-9]+$ ]] || fail "bad scan_max_issues '$scan_max_issues'"
[[ "$max_comment_words" =~ ^[1-9][0-9]*$ ]] || fail "bad max_comment_words '$max_comment_words'"

# How many issues this run opened, kept outside the checkout.
count_file="${RUNNER_TEMP:-${TMPDIR:-/tmp}}/mergatron_scan_count"
count=$(cat "$count_file" 2>/dev/null || echo 0)
[[ "$count" =~ ^[0-9]+$ ]] || count=0
[[ "$count" -lt "$scan_max_issues" ]] ||
  fail "this run already opened $count issues (scan_max_issues = $scan_max_issues). Stop and report the rest in your summary."

# A short, single-line title.
[[ "$title" != *$'\n'* ]] || fail "the title has a line break"
[[ ${#title} -le 80 ]] || fail "the title has ${#title} characters (limit 80). Shorten it and try again."

# Words outside a closed <details> section, counted as mergatron_comment.sh does.
words=$(perl -0pe 's{<details\b(?![^>]*\bopen\b).*?</details>}{}gs' <<<"$body" | wc -w | tr -d ' ')
[[ "$words" -le "$max_comment_words" ]] ||
  fail "$words words outside <details> (limit $max_comment_words). Shorten it, or move detail into one <details> section, and try again."

# No issue, open or closed, with the same title (case ignored).
lower() { tr '[:upper:]' '[:lower:]' <<<"$1"; }
existing=$(gh issue list --state all --limit 1000 --search "in:title $title" --json number,title \
  --jq '.[] | "\(.number)\t\(.title)"')
while IFS=$'\t' read -r n t; do
  [[ -n "$n" ]] || continue
  [[ "$(lower "$t")" != "$(lower "$title")" ]] || fail "issue #$n already has this title"
done <<<"$existing"

refuse_secrets "$title
$body"
gh label create "$label" --color 5319e7 --description "Opened by the mergatron scan bot" >/dev/null 2>&1 || true
url=$(gh issue create --title "$title" --body "$body" --label "$label")
echo $((count + 1)) >"$count_file"
echo "OPENED $url"
