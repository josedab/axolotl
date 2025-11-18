#!/bin/bash
# Script to check and update git dependency commit SHAs
#
# Usage:
#   ./scripts/update-git-deps.sh          # Check for updates
#   ./scripts/update-git-deps.sh --update # Apply updates to Docker files
#
# Git dependencies are pinned to specific commits for:
# - Reproducible builds
# - Supply chain security
# - Audit trail

set -e

# Define repositories and their references
declare -A REPOS=(
    ["causal-conv1d"]="https://github.com/Dao-AILab/causal-conv1d.git"
    ["mamba"]="https://github.com/state-spaces/mamba.git"
)

# Docker files containing git dependencies
DOCKER_FILES=(
    "docker/Dockerfile-base"
    "docker/Dockerfile-base-next"
    "docker/Dockerfile-base-nightly"
)

echo "=== Git Dependency Update Checker ==="
echo ""

# Get latest commit SHAs from remote
echo "Fetching latest commit SHAs from repositories..."
echo ""

declare -A LATEST_SHAS

for name in "${!REPOS[@]}"; do
    repo_url="${REPOS[$name]}"
    sha=$(git ls-remote "$repo_url" refs/heads/main | cut -f1)
    LATEST_SHAS[$name]="$sha"
    echo "$name:"
    echo "  Repository: $repo_url"
    echo "  Main branch SHA: $sha"
    echo ""
done

# Show currently pinned versions
echo "=== Currently Pinned Versions ==="
echo ""

for file in "${DOCKER_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "$file:"
        grep -E "git\+https://github.com" "$file" | while read -r line; do
            # Extract the SHA from the line
            sha=$(echo "$line" | grep -oE '@[a-f0-9]{40}' | tr -d '@')
            if [ -n "$sha" ]; then
                echo "  - $sha"
            fi
        done
        echo ""
    fi
done

# Compare and suggest updates
echo "=== Update Suggestions ==="
echo ""

needs_update=false

for name in "${!REPOS[@]}"; do
    latest="${LATEST_SHAS[$name]}"

    # Check if this SHA is in any Docker file
    found_in_files=false
    for file in "${DOCKER_FILES[@]}"; do
        if [ -f "$file" ] && grep -q "$latest" "$file"; then
            found_in_files=true
            break
        fi
    done

    if [ "$found_in_files" = false ]; then
        echo "$name needs update:"
        echo "  Latest SHA: $latest"
        needs_update=true
    else
        echo "$name is up to date"
    fi
done

echo ""

if [ "$needs_update" = true ]; then
    echo "To update dependencies:"
    echo "1. Test the new versions locally"
    echo "2. Update the commit SHAs in Docker files"
    echo "3. Update the date comments"
    echo "4. Run tests to verify compatibility"
    echo "5. Submit a PR with changelog links"
    echo ""
    echo "Manual update process:"
    echo "  1. pip install git+<repo>@<new-sha>"
    echo "  2. Run test suite"
    echo "  3. Update Docker files with new SHAs"
else
    echo "All git dependencies are up to date!"
fi

# If --update flag is provided, show how to apply updates
if [ "$1" = "--update" ]; then
    echo ""
    echo "=== Applying Updates ==="
    echo ""
    echo "To apply updates, manually edit the following files:"
    for file in "${DOCKER_FILES[@]}"; do
        echo "  - $file"
    done
    echo ""
    echo "Replace the old SHAs with new ones and update the date comments."
    echo "Remember to test thoroughly before committing!"
fi
