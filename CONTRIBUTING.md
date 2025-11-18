# Contributing to Axolotl

Thank you for your interest in contributing to Axolotl! This document provides guidelines for contributing to the project.

## Git Dependency Management

Axolotl uses git dependencies for some packages that are not available on PyPI or require specific versions. These dependencies are pinned to specific commit SHAs to ensure:

- **Reproducible builds**: Same requirements always install the same code
- **Supply chain security**: Protection against malicious commits
- **Audit trail**: Clear record of what code is installed

### Pinned Dependencies

The following git dependencies are pinned in Docker files:

| Package | Repository | Files |
|---------|-----------|-------|
| `causal_conv1d` | [Dao-AILab/causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) | `docker/Dockerfile-base`, `docker/Dockerfile-base-next`, `docker/Dockerfile-base-nightly` |
| `mamba_ssm` | [state-spaces/mamba](https://github.com/state-spaces/mamba) | `docker/Dockerfile-base`, `docker/Dockerfile-base-next`, `docker/Dockerfile-base-nightly` |

### Checking for Updates

Use the update script to check for new versions:

```bash
./scripts/update-git-deps.sh
```

This will show:
- Current commit SHAs for each repository's main branch
- Currently pinned versions in Docker files
- Whether updates are available

### Updating Dependencies

To update a git dependency:

1. **Check for updates**:
   ```bash
   git ls-remote https://github.com/<org>/<repo>.git refs/heads/main
   ```

2. **Test locally**:
   ```bash
   pip install git+https://github.com/<org>/<repo>.git@<new-sha>
   pytest tests/
   ```

3. **Update Docker files**:
   - Update the commit SHA in the relevant Docker files
   - Update the date comment to reflect when the update was made
   - Example format:
     ```dockerfile
     # Git dependencies pinned to specific commits for reproducibility (YYYY-MM-DD)
     # package_name: main -> <sha>
     ```

4. **Test Docker build**:
   ```bash
   docker build -f docker/Dockerfile-base .
   ```

5. **Submit PR**:
   - Include link to relevant upstream commits/changelog
   - Describe why the update is needed
   - Confirm tests pass

### Update Frequency

- **Quarterly reviews**: Check for updates every 3 months
- **Security issues**: Update immediately for security fixes
- **Breaking changes**: Test thoroughly before updating

### Nightly Testing

Note: The nightly CI workflows (`.github/workflows/tests-nightly.yml`) intentionally use `@main` references for testing against bleeding-edge dependencies. These should NOT be pinned.

## Code Style

Please follow the existing code style in the repository. Run linting and formatting before submitting PRs.

## Testing

Ensure all tests pass before submitting:

```bash
pytest tests/
```

## Pull Requests

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request with a clear description
