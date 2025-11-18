# RFC-0004: Make Telemetry Opt-In by Default

**Status:** Draft
**Author:** Codebase Analysis
**Created:** 2025-11-18
**Commit:** f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71

## Summary

Change Axolotl's telemetry from opt-out to opt-in by default, improving user privacy while maintaining the ability to collect usage data from consenting users.

## Motivation

Currently, Axolotl collects telemetry data by default, requiring users to set `AXOLOTL_DO_NOT_TRACK=1` to disable it:

```python
# Current implementation
if os.environ.get("AXOLOTL_DO_NOT_TRACK"):
    return  # Telemetry disabled
# Otherwise send telemetry
```

### Privacy Concerns

1. **Implicit consent:** Users may not know telemetry is enabled
2. **Enterprise restrictions:** Many organizations prohibit outbound analytics
3. **Data sent:** Hardware info, model types, error rates
4. **Third-party service:** Data goes to PostHog

### Current Telemetry Data

```python
# From telemetry/manager.py
{
    "gpu_type": "NVIDIA A100",
    "gpu_count": 4,
    "cpu_count": 32,
    "model_architecture": "LlamaForCausalLM",
    "training_method": "lora",
    "error_type": "OutOfMemoryError",
    # ... more
}
```

While PII is redacted, this is still meaningful usage data.

### Industry Trend

Most open-source projects are moving to opt-in:
- Next.js made telemetry opt-in
- Homebrew asks on first run
- VSCode asks during onboarding

## Detailed Design

### New Default Behavior

```python
# New implementation
def is_telemetry_enabled():
    """Check if telemetry is enabled (opt-in)."""
    # Explicitly enabled
    if os.environ.get("AXOLOTL_TELEMETRY") == "1":
        return True

    # Check config file
    config_path = Path.home() / ".axolotl" / "config.yaml"
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text())
        return config.get("telemetry", False)

    return False  # Default: disabled
```

### First-Run Prompt

```python
def prompt_telemetry_consent():
    """Ask user about telemetry on first run."""
    print("""
    Axolotl Telemetry

    Help improve Axolotl by sharing anonymous usage data.
    We collect: hardware info, model types, error rates.
    We never collect: file paths, model IDs, personal data.

    Learn more: https://docs.axolotl.ai/telemetry

    Enable telemetry? [y/N]:
    """)

    response = input().strip().lower()

    # Save preference
    config_dir = Path.home() / ".axolotl"
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / "config.yaml"

    config = {"telemetry": response in ("y", "yes")}
    config_path.write_text(yaml.dump(config))

    return config["telemetry"]
```

### Environment Variable Change

| Variable | Current Behavior | New Behavior |
|----------|------------------|--------------|
| Not set | Telemetry ON | Telemetry OFF |
| `AXOLOTL_TELEMETRY=1` | N/A | Telemetry ON |
| `AXOLOTL_DO_NOT_TRACK=1` | Telemetry OFF | Telemetry OFF (legacy) |

### Configuration Options

#### Environment Variable

```bash
# Enable telemetry
export AXOLOTL_TELEMETRY=1

# Disable telemetry (legacy, still works)
export AXOLOTL_DO_NOT_TRACK=1
```

#### Config File

```yaml
# ~/.axolotl/config.yaml
telemetry: true
```

#### Training Config

```yaml
# config.yml
telemetry: true  # Per-run override
```

### Documentation

Update README:

```markdown
## Telemetry

Axolotl includes optional telemetry to help improve the project.
Telemetry is **disabled by default**.

### Enabling Telemetry

To help us improve Axolotl, consider enabling telemetry:

```bash
export AXOLOTL_TELEMETRY=1
```

Or in your config file (~/.axolotl/config.yaml):

```yaml
telemetry: true
```

### What We Collect

- Hardware: GPU type, count, memory
- Training: Model architecture, training method
- Errors: Error types (not messages)

### What We Don't Collect

- File paths or model IDs
- Training data or outputs
- Personal information

Learn more: https://docs.axolotl.ai/telemetry
```

## Example Usage

### Before (Opt-out)

```bash
# Telemetry enabled by default
axolotl train config.yml

# Must explicitly disable
AXOLOTL_DO_NOT_TRACK=1 axolotl train config.yml
```

### After (Opt-in)

```bash
# Telemetry disabled by default
axolotl train config.yml

# Enable with environment variable
AXOLOTL_TELEMETRY=1 axolotl train config.yml

# Or in config
echo "telemetry: true" >> ~/.axolotl/config.yaml
```

### First Run

```bash
$ axolotl train config.yml
Axolotl Telemetry

Help improve Axolotl by sharing anonymous usage data.
Enable telemetry? [y/N]: y

Telemetry enabled. Thank you for helping improve Axolotl!

Training starting...
```

## Implementation Plan

### Phase 1: Core Changes (Days 1-2)
- Modify `TelemetryManager` to be opt-in
- Add config file support
- Update environment variable logic
- Maintain backward compatibility

### Phase 2: First-Run Prompt (Days 3-4)
- Implement consent prompt
- Save user preference
- Skip prompt if already configured

### Phase 3: Documentation (Day 5)
- Update README
- Update docs.axolotl.ai
- Add telemetry FAQ

### Phase 4: Communication
- Blog post explaining change
- Discord announcement
- GitHub release notes

## Backwards Compatibility

### Supported

- `AXOLOTL_DO_NOT_TRACK=1` still works
- Explicit `telemetry: true` in config enables

### Breaking

- Default changes from enabled to disabled
- May significantly reduce telemetry volume

### Migration

Users who want telemetry must:
1. Answer "yes" to first-run prompt, OR
2. Set `AXOLOTL_TELEMETRY=1`, OR
3. Add `telemetry: true` to config

## Alternatives Considered

### 1. Keep Opt-Out

Maintain current behavior.

**Pros:** More telemetry data
**Cons:** Privacy concerns, enterprise blockers

### 2. Remove Telemetry Entirely

Delete telemetry system.

**Pros:** Maximum privacy
**Cons:** Lose insight into usage patterns

### 3. Anonymize Further

Hash all identifying information.

**Pros:** Better privacy
**Cons:** Still opt-out, less useful data

### Decision

Opt-in chosen because:
- Respects user privacy
- Industry best practice
- Enterprise-friendly
- Still allows willing users to contribute data

## Open Questions

1. **Impact on product decisions?**
   - Will need to find alternative feedback channels

2. **What percentage will opt-in?**
   - Estimate 5-10% based on other projects

3. **Should Docker images have different default?**
   - Potentially opt-in via build arg

## Success Criteria

- [ ] Telemetry disabled by default
- [ ] First-run prompt works correctly
- [ ] Legacy env var still functions
- [ ] Documentation updated
- [ ] No user complaints about prompt

## Effort Estimation

**Total:** 1 week

| Task | Days |
|------|------|
| Core implementation | 2 |
| First-run prompt | 1 |
| Documentation | 1 |
| Testing | 1 |

## Rollback Strategy

To revert to opt-out:

```python
def is_telemetry_enabled():
    if os.environ.get("AXOLOTL_DO_NOT_TRACK"):
        return False
    return True  # Default: enabled
```

However, this would likely face community pushback.

## Impact on Analytics

Expected reduction in telemetry volume: 80-95%

### Mitigation Strategies

1. **Clear value proposition:** Explain benefits to users
2. **Easy opt-in:** One command or config line
3. **Periodic prompts:** Remind users (non-intrusively)
4. **Alternative feedback:** GitHub issues, Discord surveys
