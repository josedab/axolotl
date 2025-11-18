# RFC-0002: Pin Git Dependencies to Specific Commits

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Replace all branch-based git dependency references with specific commit SHAs to ensure reproducible builds and reduce supply chain attack surface.

## Motivation

Currently, some dependencies are specified with branch references:

```python
# Current (problematic)
"ring-flash-attention @ git+https://github.com/zhuzilin/ring-flash-attention.git@main"
```

This creates several problems:

1. **Non-reproducible builds:** Same requirements can install different code
2. **Supply chain risk:** Malicious commits on main branch get installed
3. **Silent breakage:** Upstream changes can break Axolotl without warning
4. **Audit difficulty:** Cannot verify what code was actually installed

### Affected Dependencies

From analysis of `setup.py`:

| Package | Current Reference | Risk |
|---------|-------------------|------|
| `mamba-ssm` | Specific tag | Medium |
| `causal_conv1d` | Specific tag | Medium |
| `ring-flash-attention` | `@main` | **High** |

## Detailed Design

### Implementation

Change all git references to use commit SHAs:

```python
# Before
"ring-flash-attention @ git+https://github.com/zhuzilin/ring-flash-attention.git@main"

# After
"ring-flash-attention @ git+https://github.com/zhuzilin/ring-flash-attention.git@abc123def456"
```

### Full Change

```python
# setup.py

# Get current commit SHA for each dependency
# Then update to:

if "mamba" in extras:
    requirements.append(
        "mamba-ssm @ git+https://github.com/state-spaces/mamba.git@v2.2.2"
        # Already pinned to tag, could be more specific with SHA
    )
    requirements.append(
        "causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@v1.4.0"
    )

# Pin ring-flash-attention
requirements.append(
    "ring-flash-attention @ git+https://github.com/zhuzilin/ring-flash-attention.git@<SHA>"
)
```

### Finding Current SHAs

```bash
# Get current main branch SHA
git ls-remote https://github.com/zhuzilin/ring-flash-attention.git refs/heads/main
# Output: abc123def456789... refs/heads/main

# Use this SHA in the requirement
```

### Update Process

Create a script for periodic updates:

```bash
#!/bin/bash
# scripts/update-git-deps.sh

# Check for updates and output new SHAs
for repo in \
    "https://github.com/zhuzilin/ring-flash-attention.git" \
    "https://github.com/state-spaces/mamba.git" \
    "https://github.com/Dao-AILab/causal-conv1d.git"
do
    echo "$repo:"
    git ls-remote "$repo" refs/heads/main | cut -f1
done
```

### Version Comments

Add comments explaining versions:

```python
requirements.append(
    # ring-flash-attention: pinned 2025-01-15
    # Changelog: https://github.com/zhuzilin/ring-flash-attention/commits/main
    "ring-flash-attention @ git+https://github.com/zhuzilin/ring-flash-attention.git@abc123def456"
)
```

## Example Usage

### Installation (unchanged)

```bash
pip install axolotl[mamba]
```

### Updating a dependency

1. Check upstream for updates:
   ```bash
   git ls-remote https://github.com/zhuzilin/ring-flash-attention.git
   ```

2. Test new commit locally:
   ```bash
   pip install git+https://github.com/zhuzilin/ring-flash-attention.git@<new-sha>
   pytest tests/
   ```

3. Update setup.py with new SHA

4. Submit PR with changelog link

## Implementation Plan

### Phase 1: Pin All References (2 hours)
1. Identify all git dependencies
2. Get current commit SHAs
3. Update setup.py
4. Test installation

### Phase 2: Documentation (1 hour)
1. Add update process to CONTRIBUTING.md
2. Create update script
3. Document in setup.py comments

### Phase 3: Verification
1. Test clean install
2. Verify all tests pass
3. Check CI builds

## Backwards Compatibility

**Fully backward compatible.** Users installing Axolotl will get the same code, just guaranteed to be the specific version.

### Migration

None required for users.

### Potential Issues

- **Stale dependencies:** May miss important upstream fixes
  - Mitigation: Quarterly review process

## Alternatives Considered

### 1. Use Tags Only

```python
"mamba-ssm @ git+https://github.com/state-spaces/mamba.git@v2.2.2"
```

**Pros:** More readable
**Cons:** Tags can be moved/deleted (force push)

### 2. Vendor Dependencies

Copy code into Axolotl repository.

**Pros:** Full control
**Cons:** Maintenance burden, license issues

### 3. Wait for PyPI Releases

Only use packages available on PyPI.

**Pros:** Standard package management
**Cons:** Some packages aren't on PyPI, may be out of date

### Decision

Commit SHA pinning chosen because:
- Immutable references (cannot be changed)
- Still allows easy updates
- No additional infrastructure
- Standard Python packaging approach

## Open Questions

1. **How often should we update?**
   - Recommendation: Quarterly or on security issues

2. **Should we add integrity hashes?**
   - Possible but complex for git dependencies

3. **Tag vs SHA for tagged releases?**
   - SHAs preferred for immutability

## Success Criteria

- [ ] All git dependencies pinned to SHAs
- [ ] Update script created and documented
- [ ] Builds are reproducible
- [ ] No `@main` or `@master` references remain

## Effort Estimation

**Total:** 2-3 hours

| Task | Hours |
|------|-------|
| Find and update SHAs | 1 |
| Test installation | 0.5 |
| Create update script | 0.5 |
| Documentation | 0.5 |

## Rollback Strategy

Revert the setup.py changes if issues arise:

```bash
git revert <commit-sha>
```
