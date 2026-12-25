#!/usr/bin/env bash
# Called only after the public package has passed the Linux install check.
set -euo pipefail
: "${GITHUB_SHA:?}" "${GH_REPO:?}"
version=$(python3 tools/release.py version)
tag="v$version"
notes=$(mktemp)
trap 'rm -f "$notes" "$notes.existing"' EXIT
python3 tools/release.py notes > "$notes"

# An existing tag must resolve to the exact commit that supplied the wheels.
refs=$(gh api "repos/$GH_REPO/git/matching-refs/tags/$tag" --jq '.[].ref')
if grep -Fxq "refs/tags/$tag" <<< "$refs"; then
    target=$(gh api "repos/$GH_REPO/commits/$tag" --jq .sha)
    if [[ "$target" != "$GITHUB_SHA" ]]; then
        echo "Refusing to move $tag from $target" >&2
        exit 1
    fi
    if gh release view "$tag" --json body --jq .body > "$notes.existing"; then
        [[ "$(cat "$notes")" == "$(cat "$notes.existing")" ]] || { echo "Release notes differ for $tag" >&2; exit 1; }
        exit 0
    fi
fi
flags=()
if [[ "$version" == *a* ]]; then
    flags+=(--prerelease --latest=false)
fi
gh release create "$tag" --target "$GITHUB_SHA" --title "kaldi-rust $version" \
    --notes-file "$notes" "${flags[@]}"
