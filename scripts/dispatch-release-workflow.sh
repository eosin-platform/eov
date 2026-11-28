#!/bin/bash
# Runs the release workflow on the tag v<version>, which you push first: the
# release is exactly the commit that tag points at.
#
#   git tag v1.1.1 <commit> && git push origin v1.1.1
#   scripts/dispatch-release-workflow.sh 1.1.1
#
# Release the official plugins first (docs/releasing.md); the workflow fails
# until their releases are published.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION="${1:?usage: $0 <version>}"
TAG="v$VERSION"
REPO=eosin-platform/eov

remote="$(git ls-remote "https://github.com/$REPO" "refs/tags/$TAG" "refs/tags/$TAG^{}")"
commit="$(awk -v ref="refs/tags/$TAG^{}" '$2 == ref { print $1 }' <<<"$remote")"
if [[ -z "$commit" ]]; then
  commit="$(awk -v ref="refs/tags/$TAG" '$2 == ref { print $1 }' <<<"$remote")"
fi
if [[ -z "$commit" ]]; then
  echo "error: $REPO has no tag $TAG; tag the commit to release and push the tag first" >&2
  exit 1
fi
if local_commit="$(git rev-parse -q --verify "refs/tags/$TAG^{commit}")" \
  && [[ "$local_commit" != "$commit" ]]; then
  echo "error: your $TAG is $local_commit, but $REPO's is $commit" >&2
  exit 1
fi

echo "Dispatching the release workflow of $REPO on $TAG ($commit)"
gh workflow run release.yml \
  --repo "$REPO" \
  --ref "$TAG" \
  -f version="$VERSION"
