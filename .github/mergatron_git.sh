#!/usr/bin/env bash
# The only way the bots run git (issue #50): mergatron_git.sh <command> <args>.
# Commands: log, blame, show, diff, status, and rm (autofix only; its rules
# say so). Git runs commands named in its config, and some git options write
# any file, .git/config included. So this refuses --output (and the
# abbreviations git takes for it), turns off filters, external diff and
# textconv drivers, and the other config keys that run a command on these
# git commands, and reads no global or system config.
set -euo pipefail

sub="${1:-}"
case "$sub" in
  log | blame | show | diff | status | rm) ;;
  *)
    echo "mergatron_git.sh: runs only git log, blame, show, diff, status, rm; not '$sub'" >&2
    exit 2
    ;;
esac
shift
for arg in "$@"; do
  if [[ "$arg" =~ ^--o(u|=|$) ]]; then
    echo "mergatron_git.sh: refused '$arg': it writes a file" >&2
    exit 2
  fi
  if [[ "$arg" =~ ^--(ext|textc) ]]; then
    echo "mergatron_git.sh: refused '$arg': it runs a command" >&2
    exit 2
  fi
done
no_drivers=()
case "$sub" in
  log | show | diff) no_drivers=(--no-ext-diff --no-textconv) ;;
  blame) no_drivers=(--no-textconv) ;;
esac

# Config from the environment and -c wins over every config file.
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null GIT_PAGER=cat PAGER=cat
off=(-c core.fsmonitor=false -c core.hooksPath=/dev/null -c core.pager=cat)
# Filters run on files that changed, and their names are any name: empty
# each one the config names. Listing config runs nothing.
while IFS= read -r key; do
  if [[ "$key" =~ ^filter\.(.+)\.[^.]+$ ]]; then
    name="${BASH_REMATCH[1]}"
    off+=(-c "filter.$name.clean=" -c "filter.$name.smudge=" -c "filter.$name.process=" -c "filter.$name.required=false")
  fi
done < <(git config --name-only --get-regexp '^filter\.' || true)
exec git "${off[@]}" "$sub" ${no_drivers[@]+"${no_drivers[@]}"} "$@"
