#!/usr/bin/env bash
# Pull the latest READMEs of my drone projects into data/docs/ (needs `gh auth login`).
set -euo pipefail
cd "$(dirname "$0")/../data/docs"
for r in drone-detector drone-synth drone-tracker drone-audio; do
  gh api "repos/ovbrav/$r/contents/README.md" -H "Accept: application/vnd.github.raw" > "$r.md"
  echo "updated $r.md"
done
gh api repos/ovbrav/drone-audio/contents/docs/FUSION.md -H "Accept: application/vnd.github.raw" > drone-audio-fusion.md
echo "Rebuild the index: droneops index"
