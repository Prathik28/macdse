#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check a patch (or a branch) before it is pushed.
#
#   scripts/check_patch.sh PATCH [BASE]       PATCH: a .patch/.mbox file, a directory of them, or a branch/ref
#   options: --keep         keep the scratch branch after checking
#            --no-tests     skip the unit tests
#   env:     EXPECTED_NAME / EXPECTED_EMAIL  author and committer to require
#            PYTHON (default python3), MACDSE_LIBERTY, MACDSE_STA   passed to the tests
#
# Applies the patch on a scratch branch (git am), then checks:
#   authorship, AI attribution text, private paths, secrets, large files and model weights,
#   a changelog entry for code changes, and the test suite. Exit status 1 if any check FAILs.
set -u

EXPECTED_NAME="${EXPECTED_NAME:-Prathik Amte}"
EXPECTED_EMAIL="${EXPECTED_EMAIL:-149661734+Prathik28@users.noreply.github.com}"
PYTHON="${PYTHON:-python3}"
KEEP=0; TESTS=1; ARGS=()
for a in "$@"; do
  case "$a" in
    --keep) KEEP=1 ;;
    --no-tests) TESTS=0 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
[ "${#ARGS[@]}" -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
SRC="${ARGS[0]}"; BASE="${ARGS[1]:-main}"

git rev-parse --git-dir >/dev/null 2>&1 || { echo "not inside a git repository"; exit 2; }
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "working tree is not clean; commit or stash first"; exit 2; }
git rev-parse --verify -q "$BASE" >/dev/null || { echo "base ref '$BASE' not found"; exit 2; }
ORIG="$(git rev-parse --abbrev-ref HEAD)"
SCRATCH="check/$(date +%H%M%S)-$$"
FAILS=0; WARNS=0; REPORT=""

note() {  # status label detail
  REPORT="${REPORT}$(printf '%-5s %-34s %s' "$1" "$2" "$3")
"
  case "$1" in FAIL) FAILS=$((FAILS+1)) ;; WARN) WARNS=$((WARNS+1)) ;; esac
}
cleanup() {
  git am --abort >/dev/null 2>&1
  git checkout -q "$ORIG" >/dev/null 2>&1
  if [ "$KEEP" -eq 0 ] && [ "${SCRATCH_MADE:-0}" -eq 1 ]; then git branch -q -D "$SCRATCH" >/dev/null 2>&1; fi
}
trap cleanup EXIT

# ---- get the commits onto a scratch branch -------------------------------------------------
if git rev-parse --verify -q "$SRC^{commit}" >/dev/null && [ ! -e "$SRC" ]; then
  git checkout -q -b "$SCRATCH" "$SRC" || { echo "cannot check out $SRC"; exit 2; }
  SCRATCH_MADE=1
  RANGE="$(git merge-base "$BASE" HEAD)..HEAD"
  note PASS "source" "existing ref $SRC"
else
  git checkout -q -b "$SCRATCH" "$BASE" || exit 2
  SCRATCH_MADE=1
  RANGE="$BASE..HEAD"
  if [ -d "$SRC" ]; then FILES=("$SRC"/*); else FILES=("$SRC"); fi
  if git am --3way --quiet "${FILES[@]}" >/tmp/check_patch_am.$$ 2>&1; then
    note PASS "applies on $BASE" "$(git rev-list --count "$RANGE") commit(s)"
  else
    note FAIL "applies on $BASE" "$(tail -n 2 /tmp/check_patch_am.$$ | tr '\n' ' ')"
    rm -f /tmp/check_patch_am.$$
    printf '%s' "$REPORT"; echo "RESULT: FAIL (patch does not apply)"; exit 1
  fi
  rm -f /tmp/check_patch_am.$$
fi
NCOMMITS="$(git rev-list --count "$RANGE")"
[ "$NCOMMITS" -gt 0 ] || { note FAIL "commits" "none found in $RANGE"; printf '%s' "$REPORT"; echo "RESULT: FAIL"; exit 1; }

# ---- authorship ----------------------------------------------------------------------------
BADAUTH="$(git log --format='%h %an <%ae> | %cn <%ce>' "$RANGE" | awk -v n="$EXPECTED_NAME" -v e="$EXPECTED_EMAIL" '
  { split($0, p, / [|] /); want="<" e ">";
    if (index(p[1], n) == 0 || index(p[1], want) == 0 || index(p[2], n) == 0 || index(p[2], want) == 0) print $0 }')"
if [ -z "$BADAUTH" ]; then note PASS "author and committer" "$EXPECTED_NAME for all $NCOMMITS commit(s)"
else note FAIL "author and committer" "$(echo "$BADAUTH" | head -n 2 | tr '\n' ';')"; fi

# ---- AI attribution in messages and added lines --------------------------------------------
AIPAT='claude|anthropic|co-authored-by|generated (with|by) (claude|chatgpt|gpt|copilot|an? ai|ai)|chatgpt|openai|copilot|as an ai|language model assistant'
MSG="$(git log --format='%B' "$RANGE" | grep -inE "$AIPAT" | head -n 3 | tr '\n' ';')"
[ -z "$MSG" ] && note PASS "AI text in commit messages" "none" || note FAIL "AI text in commit messages" "$MSG"
ADDED="$(git diff "$(git merge-base "$BASE" HEAD)" HEAD -U0 -- . ':(exclude)scripts/check_patch.sh' | grep -E '^\+' | grep -vE '^\+\+\+' )"
HIT="$(echo "$ADDED" | grep -inE "$AIPAT" | head -n 3 | cut -c1-110 | tr '\n' ';')"
[ -z "$HIT" ] && note PASS "AI text in added lines" "none" || note WARN "AI text in added lines" "review: $HIT"

# ---- private paths and secrets -------------------------------------------------------------
PRIV="$(echo "$ADDED" | grep -nE '/Users/|/home/[a-z]|C:\\\\Users|prathikamte|\.ssh/|@gmail\.com' | head -n 3 | cut -c1-110 | tr '\n' ';')"
[ -z "$PRIV" ] && note PASS "private paths / personal data" "none" || note FAIL "private paths / personal data" "$PRIV"
SEC="$(echo "$ADDED" | grep -nE 'AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key *[:=] *[A-Za-z0-9]{16,}' | head -n 3 | cut -c1-60 | tr '\n' ';')"
[ -z "$SEC" ] && note PASS "secrets" "none found" || note FAIL "secrets" "$SEC"

# ---- files: size and model weights ---------------------------------------------------------
BASEREV="$(git merge-base "$BASE" HEAD)"
WEIGHTS="$(git diff --name-only --diff-filter=A "$BASEREV" HEAD | grep -iE '\.(safetensors|pt|pth|ckpt|onnx|gguf|h5|bin|tar|tar\.gz|zip|parquet)$' | tr '\n' ' ')"
[ -z "$WEIGHTS" ] && note PASS "model weights / archives" "none added" || note FAIL "model weights / archives" "$WEIGHTS"
BIG=""; MID=""
for f in $(git diff --name-only --diff-filter=AM "$BASEREV" HEAD); do
  [ -f "$f" ] || continue
  sz=$(wc -c < "$f" | tr -d ' ')
  if [ "$sz" -gt 10000000 ]; then BIG="$BIG $f($((sz/1000000))MB)"; elif [ "$sz" -gt 2000000 ]; then MID="$MID $f($((sz/1000000))MB)"; fi
done
if [ -n "$BIG" ]; then note FAIL "file sizes" "over 10 MB:$BIG"; elif [ -n "$MID" ]; then note WARN "file sizes" "over 2 MB:$MID"; else note PASS "file sizes" "all under 2 MB"; fi
NPZ="$(git diff --name-only --diff-filter=A "$BASEREV" HEAD | grep -iE '\.npz$' | tr '\n' ' ')"
[ -z "$NPZ" ] || note WARN "tensor files (.npz)" "check they are small examples: $NPZ"

# ---- changelog for code changes ------------------------------------------------------------
CODE="$(git diff --name-only "$BASEREV" HEAD | grep -E '^(macdse/|examples/)' | head -n 1)"
if [ -n "$CODE" ]; then
  git diff --name-only "$BASEREV" HEAD | grep -qx 'CHANGELOG.md' && note PASS "changelog" "updated" || note WARN "changelog" "code changed but CHANGELOG.md was not"
fi
# a new case study should come with its result files
git diff --name-only --diff-filter=A "$BASEREV" HEAD | grep -qE '^docs/case-.*\.md$' && \
  { git diff --name-only --diff-filter=A "$BASEREV" HEAD | grep -qE '^docs/.*\.(csv|png)$' && note PASS "case study files" "results and figures included" || note WARN "case study files" "new case study without result CSV or figure"; }

# ---- tests ---------------------------------------------------------------------------------
if [ "$TESTS" -eq 1 ]; then
  OUT="$(PYTHONPATH="$PWD" "$PYTHON" -m unittest discover -s tests 2>&1)"; RC=$?
  SUMMARY="$(echo "$OUT" | grep -E '^(Ran |OK|FAILED)' | tr '\n' ' ')"
  [ "$RC" -eq 0 ] && note PASS "unit tests" "$SUMMARY" || { note FAIL "unit tests" "$SUMMARY"; echo "$OUT" | tail -n 25; }
else
  note WARN "unit tests" "skipped (--no-tests)"
fi

echo
echo "Checked $NCOMMITS commit(s) from $SRC on top of $BASE"
printf '%s' "$REPORT"
if [ "$FAILS" -gt 0 ]; then echo "RESULT: FAIL ($FAILS failing, $WARNS warnings)"; exit 1; fi
echo "RESULT: PASS ($WARNS warning(s)) -- review the warnings, then push yourself"
[ "$KEEP" -eq 1 ] && echo "scratch branch kept: $SCRATCH"
exit 0
