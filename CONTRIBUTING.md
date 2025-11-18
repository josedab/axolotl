# Contributing to Axolotl

Thank you for your interest in contributing to Axolotl! This document provides guidelines and information for contributors.

## Getting Started

1. Fork the repository
2. Clone your fork locally
3. Install development dependencies:
   ```bash
   pip install -e .
   pip install -r requirements-dev.txt -r requirements-tests.txt
   ```

## Development Workflow

### Pre-commit Hooks

We use pre-commit hooks to ensure code quality. Install them with:

```bash
pip install pre-commit
pre-commit install
```

This will run the following checks on each commit:
- YAML validation
- Trailing whitespace removal
- End-of-file fixes
- Ruff linting and formatting
- mypy type checking
- Bandit security scanning

### Running Tests

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=axolotl --cov-report=xml

# Run specific test file
pytest tests/test_specific.py
```

## Security Scanning

All pull requests are automatically scanned for security vulnerabilities using `pip-audit`.

### What Gets Scanned

- All Python dependencies are checked against the PyPA Advisory Database
- Known CVEs are reported with severity levels
- Vulnerabilities with available fixes will block the PR

### Running Security Scans Locally

Before submitting a PR, you can run the security scan locally:

```bash
# Install pip-audit
pip install pip-audit

# Run the scan
pip-audit --strict --desc on
```

### Handling Vulnerabilities

If your PR introduces a dependency with known vulnerabilities:

1. **Update to a fixed version** if available
2. **Document in the PR** why the vulnerability doesn't apply (if applicable)
3. **See the runbook** at `docs/security/vulnerability-runbook.md` for detailed guidance

### False Positives

If a vulnerability is a false positive or doesn't apply to our use case:

1. Add an entry to `.pip-audit-ignore.yaml`
2. Include a clear explanation and expiration date
3. Request maintainer review

Example:
```yaml
ignored:
  - id: PYSEC-2024-XXXX
    reason: "Not applicable - we don't use the affected HTTP client functionality"
    expires: 2025-06-01
```

## Pull Request Guidelines

### Before Submitting

- [ ] Run the test suite locally
- [ ] Run pre-commit hooks
- [ ] Run security scan (`pip-audit`)
- [ ] Update documentation if needed
- [ ] Add tests for new functionality

### PR Description

Include:
- Clear description of the changes
- Motivation for the changes
- Any breaking changes
- Related issues (use "Fixes #123" to auto-close)

### Code Style

- Follow PEP 8 guidelines
- Use type hints
- Write docstrings for public functions
- Keep functions focused and small

## CI Pipeline

Your PR will automatically run through:

1. **Pre-commit checks** - Linting, formatting, type checking
2. **Security scan** - CVE detection with pip-audit
3. **Unit tests** - Across multiple Python and PyTorch versions
4. **E2E tests** - On GPU infrastructure (for significant changes)

All checks must pass before merging.

## Reporting Security Issues

For security vulnerabilities in Axolotl itself (not dependencies):

1. **Do not** open a public issue
2. Contact maintainers directly or use GitHub's private vulnerability reporting
3. Allow time for a fix before public disclosure

## Questions?

- Open an issue for bugs or feature requests
- Check existing issues and discussions
- Review the documentation

Thank you for contributing to Axolotl!
