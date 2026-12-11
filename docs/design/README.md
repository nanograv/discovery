# Design notes

Durable design documents for the **metamatrix** graph backend and
**single-precision** likelihood work. These complement the Sphinx guides; they
are not session handoffs or lab harnesses.

## Product docs (start here)

| Doc | Audience |
|---|---|
| [Metamatrix user guide](../metamatrix.md) | Model builders |
| [Metamatrix developer guide](../metamatrix_dev.md) | Contributors / maintainers |
| [Single-precision tutorial](../advanced/single_precision) | float32 / reference+delta usage |

## Design archive (this tree)

### Metamatrix

| File | Role |
|---|---|
| [metamatrix/architecture.md](metamatrix/architecture.md) | Why graphs; house rules; porting guidance |
| [metamatrix/parity_coverage.md](metamatrix/parity_coverage.md) | Constructor → parity-test map |
| [metamatrix/deletion_checklist.md](metamatrix/deletion_checklist.md) | Remaining legacy-path cutover steps |

### Single precision

| File | Role |
|---|---|
| [single_precision/README.md](single_precision/README.md) | Overview + glossary |
| ADRs [0001](single_precision/adr/0001-reference-is-a-frozen-covariance.md), [0002](single_precision/adr/0002-respect-fused-nesting-no-flattening.md), [0003](single_precision/adr/0003-reference-delta-is-opt-in.md), [0004](single_precision/adr/0004-timing-model-projection.md) | Architecture decision records |
| [single_precision/research_refdelta.md](single_precision/research_refdelta.md) | Single-level ΔlogL math |
| [single_precision/research_nested.md](single_precision/research_nested.md) | Nested/fused HD ΔlogL math |
| [single_precision/future.md](single_precision/future.md) | Deferred ideas |

## What does *not* live here

The design pages summarize findings that inform current decisions, such as
how to validate float32 posterior agreement. Raw experiment tables, process
notes, session handoffs, branch-diff snapshots, and offline harness scripts
stay in `dev_architecture/` at the repository root. Official regression

Process notes, session handoffs, experiment “finding” tables, branch-diff
snapshots, and offline harness scripts are not part of the documentation and
are not kept in the repository; the former top-level `dev_architecture/`
directory that held them remains in the git history. Official regression
coverage is under `tests/metamatrix/` and `tests/single_precision/`.

`old_readme/README.md` is the archived original
repository README, kept for reference and excluded from the Sphinx build.
