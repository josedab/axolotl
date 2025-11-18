# RFC Prioritization Matrix

> **Analysis based on commit:** `f5f21fb2161071920dd6a4d5f9c4b74da7d4dc71`

## Overview

This document prioritizes the proposed RFCs by impact vs. effort, helping stakeholders decide which improvements to pursue first.

## Prioritization Grid

```
                    HIGH IMPACT
                         │
    ┌────────────────────┼────────────────────┐
    │                    │                    │
    │  STRATEGIC         │  QUICK WINS        │
    │  RFC-0005          │  RFC-0001          │
    │  RFC-0006          │  RFC-0002          │
    │                    │  RFC-0004          │
    │                    │                    │
HIGH├────────────────────┼────────────────────┤LOW
EFFORT                   │                  EFFORT
    │                    │                    │
    │  LONG-TERM         │  NICE-TO-HAVE      │
    │  RFC-0007          │  RFC-0003          │
    │                    │                    │
    │                    │                    │
    └────────────────────┼────────────────────┘
                         │
                    LOW IMPACT
```

## RFC Summary

| RFC | Title | Category | Effort | Impact | Priority |
|-----|-------|----------|--------|--------|----------|
| 0001 | Add CVE Scanning to CI | Quick Win | 1-2 days | High | **P0** |
| 0002 | Pin Git Dependencies | Quick Win | 2-3 hours | High | **P0** |
| 0003 | Config Schema Doc Generator | Nice-to-Have | 1-2 weeks | Medium | P2 |
| 0004 | Telemetry Opt-In Mode | Quick Win | 1 week | High | **P1** |
| 0005 | Abstract Optimization Backend | Strategic | 2-3 weeks | High | **P1** |
| 0006 | Configuration Simplification | Long-term | 4-6 weeks | High | P2 |
| 0007 | Built-in Observability Dashboard | Long-term | 4-8 weeks | Medium | P3 |

## Recommended Implementation Order

### Phase 1: Security Foundation (Week 1-2)

1. **RFC-0001: Add CVE Scanning**
   - Critical for security posture
   - Minimal effort, immediate value
   - Prerequisite for production use

2. **RFC-0002: Pin Git Dependencies**
   - Supply chain security
   - 2-3 hours of work
   - No breaking changes

### Phase 2: Privacy & Extensibility (Week 3-6)

3. **RFC-0004: Telemetry Opt-In**
   - Privacy improvement
   - May impact usage analytics
   - Important for enterprise adoption

4. **RFC-0005: Abstract Optimization Backend**
   - Architecture improvement
   - Enables easier addition of new optimizations
   - Reduces maintenance burden

### Phase 3: User Experience (Week 7-12)

5. **RFC-0003: Config Doc Generator**
   - Documentation improvement
   - Reduces user confusion
   - Automates manual process

### Phase 4: Long-term Architecture (Month 4+)

6. **RFC-0006: Configuration Simplification**
   - Major UX improvement
   - Breaking change potential
   - Needs community input

7. **RFC-0007: Observability Dashboard**
   - Optional feature
   - Improves debugging
   - Can be plugin

## Success Metrics

### RFC-0001 (CVE Scanning)
- Zero known vulnerabilities in dependencies
- CI blocks PRs with high-severity CVEs

### RFC-0002 (Pin Dependencies)
- All git dependencies have commit SHA
- Builds are reproducible

### RFC-0003 (Doc Generator)
- 100% config field documentation
- Auto-updated on schema changes

### RFC-0004 (Telemetry Opt-In)
- Telemetry off by default
- Clear opt-in documentation

### RFC-0005 (Optimization Backend)
- New attention method added in <100 LOC
- Zero breaking changes to configs

### RFC-0006 (Config Simplification)
- 50% reduction in required config fields
- Preserved backward compatibility

### RFC-0007 (Observability)
- Built-in web UI for training metrics
- No external dependencies required

## Resource Requirements

| RFC | Developer Days | Skills Required |
|-----|---------------|-----------------|
| 0001 | 2 | DevOps, CI/CD |
| 0002 | 0.5 | Python, Git |
| 0003 | 10 | Python, Documentation |
| 0004 | 5 | Python, Privacy |
| 0005 | 15 | Python, ML Systems |
| 0006 | 30 | Python, UX Design |
| 0007 | 40 | Python, Web Dev |

## Dependencies

```
RFC-0001 ──┬─> Production readiness
RFC-0002 ──┘

RFC-0004 ───> Enterprise adoption

RFC-0005 ───> RFC-0006 (simplified config for backends)

RFC-0003 ───> RFC-0006 (need docs for new config system)
```

## Risk Assessment

| RFC | Risk Level | Mitigation |
|-----|------------|------------|
| 0001 | Low | Well-established tools |
| 0002 | Low | Simple change |
| 0003 | Low | Additive feature |
| 0004 | Medium | May reduce telemetry data |
| 0005 | Medium | Needs backward compatibility |
| 0006 | High | Breaking change potential |
| 0007 | Low | Optional feature |

## Stakeholder Approvals Needed

### RFC-0001, 0002, 0003
- Maintainers approval

### RFC-0004
- Maintainers + Product (affects analytics)

### RFC-0005, 0006
- Maintainers + Community RFC process

### RFC-0007
- Maintainers (optional feature)
