# Architectural decision record (ADR) 015: layered CLI configuration through OrthoConfig

## Status

Accepted - 2026-12-05: the `chutoro-cli` application adopts OrthoConfig v0.12.0
for layered configuration; reusable library crates remain free of it.

## Date

2026-12-05

## Context and problem statement

The `chutoro-cli` binary accepts its operational settings only as command-line
flags. `chutoro run` takes `--min-cluster-size`, `--max-bytes`, and an optional
`--name`; the source subcommands add `--column` or `--metric` and a required
positional path. Repeating a run with the same tuning values means repeating
the same flags, and an environment cannot adjust a memory guard without
rewriting the command.

Issue #362 asks the repository to adopt the published OrthoConfig v0.12.0
release for the existing CLI while preserving its no-configuration behaviour:
the same flags, defaults, output, exit statuses, and streams when neither a
configuration file nor a configuration environment variable is present. The CLI
is already delivered by roadmap 0.3.1, and the memory guard by 2.1.5, so this
decision extends an existing command surface rather than designing a new one.

The repository has no configuration library today and no prior decision about
file names, discovery locations, environment-prefix policy, or which settings
should be configurable. Those choices need one owner and one recorded contract.

## Decision drivers

- Operators need durable, reviewable defaults without losing per-run overrides.
- The no-configuration invocation is a compatibility boundary: existing
  scripts and tests must keep their exact behaviour.
- Configuration belongs to the application boundary. `chutoro-core`, the
  providers, benchmarks, and test support must not acquire an application
  configuration dependency or a higher MSRV.
- OrthoConfig v0.12.0 already provides file discovery, environment merging,
  clap integration, match-aware default handling, and injectable sources for
  hermetic tests. Reimplementing those layers would duplicate a maintained
  library.
- The CLI's required data-source operands and its clustering-domain validation
  must remain explicit; a configuration file must not silently replace the
  dataset being clustered.
- The repository denies missing documentation, warning-level lints, and
  unreasoned suppressions, so the integration must survive a strict gate.

## Options considered

### Option A: adopt OrthoConfig only in the application crate

Accepted. The CLI gains a TOML configuration file and `CHUTORO_CMDS_*`
environment variables through OrthoConfig's subcommand loaders. The clap DTOs
remain the published parser; a separate set of configuration types carries the
derive and merge policy; the resolution result is a plain value passed to the
existing execution functions. Library crates are untouched.

### Option B: write a repository-local configuration layer

Rejected. It would need its own file discovery, TOML parsing, environment
mapping, precedence handling, default-as-absent detection, and injected-source
test seam. That is a substantial unowned surface with the same failure modes
OrthoConfig already covers, and it would make the repository's behaviour
diverge from the ecosystem library the issue names.

### Option C: keep flags only

Rejected. It does not satisfy the issue and leaves operators without durable
configuration. It also provides no place to record a file or environment
contract for future subcommands.

| Topic                 | Option A                         | Option B                    | Option C       |
| --------------------- | -------------------------------- | --------------------------- | -------------- |
| Durable configuration | File and environment layers      | File and environment layers | Flags only     |
| Maintenance owner     | Upstream library plus this crate | This repository             | None           |
| Test seam             | Documented injected sources      | Must be invented            | Not applicable |
| No-config parity risk | Controlled by match-aware merge  | Controlled by new code      | None           |
| Dependency footprint  | Application crate only           | Application crate only      | None           |

_Table 1: Comparison of the configuration approaches._

## Decision outcome

Adopt Option A with the following contract.

### Configurable settings

- `[cmds.run] min_cluster_size` is configurable. Its built-in default remains
  `5`. The field uses `cli_default_as_absent`, so an omitted flag lets a file
  or environment value win, while an explicit `--min-cluster-size 5` still
  outranks a configured value.
- `[cmds.run] max_bytes` is configurable. File and environment values accept
  the same human-readable suffixes as the flag (`K`, `M`, `G`, `T`, and their
  `B`/`iB` forms) and plain byte counts.
- `[cmds.parquet] name` and `[cmds.text] name` are configurable per source.
  They feed the existing `--name` override exactly as a CLI value does.
- The positional input path, `--column`, and `--metric` remain CLI-only. A path
  and column name the data being clustered rather than a tuning knob, and the
  text metric has one variant, so a configured value could not differ from the
  default.

### File and discovery contract

- The format is TOML. OrthoConfig's default features are enabled; JSON5 and
  YAML stay disabled until a requirement exists.
- The candidate locations on Unix-like systems are, in merge order:
  `$HOME/.chutoro.toml`; the first existing `chutoro/config.toml` across the
  XDG configuration bases (`$XDG_CONFIG_HOME`, then each entry of
  `$XDG_CONFIG_DIRS`, then `/etc/xdg` as the fallback); and `./.chutoro.toml`
  in the working directory. Every existing candidate is merged, with later
  locations overriding earlier ones.
- On Windows, the equivalent home, application-data, and project candidates
  apply.
- There is no `--config-path` flag. Adding one would change the help surface,
  and the subcommand loader has no such selector. A missing candidate file is
  absence, not an error; an existing but unreadable or malformed file is a
  configuration failure.

### Environment contract

- The prefix is `CHUTORO_`. Subcommand values use
  `CHUTORO_CMDS_<COMMAND>_<FIELD>`: `CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE`,
  `CHUTORO_CMDS_RUN_MAX_BYTES`, `CHUTORO_CMDS_PARQUET_NAME`, and
  `CHUTORO_CMDS_TEXT_NAME`.
- The two name variables are textual. They are read verbatim and excluded from
  the structured environment scan, so a name such as `["words"]`, `7`, or one
  with surrounding spaces is preserved rather than parsed as an array, a
  number, or trimmed text.
- `CHUTORO_LOG_FORMAT` and `RUST_LOG` keep their current meanings. They are not
  configuration keys: the subcommand loader scans only `CHUTORO_CMDS_*`.
- No legacy configuration variable or file is carried, because this capability
  is new.

### Precedence

Values resolve lowest to highest as built-in defaults, configuration files in
their merge order, environment variables, and explicit command-line arguments.
A command-line value equal to the built-in default still outranks a configured
value; omitting the flag leaves the lower layers in charge.

### Deliberate exclusions

- No named profiles. The published CLI has no profile selector, and adding one
  would expand the command language beyond this issue.
- No localization. The CLI is English-only; adding `ortho_l10n` to the binary
  would create a translation surface with no catalogue.
- No Cargo external-subcommand wrapper. The binary is `chutoro-cli`, not a
  `cargo-<name>` tool.
- No configuration for the planned incremental or diagnose commands. Those
  commands remain roadmap work.

## Consequences

- `chutoro-cli` declares `rust-version = "1.89.0"`, the OrthoConfig v0.12.0
  floor, and adds `ortho_config = "0.12.0"` and `serde`. The workspace's stable
  pin already exceeds the floor, so no toolchain pin changes.
- `Cargo.lock` grows by OrthoConfig's transitive graph. The supply-chain gate
  must accept every new licence and duplicate.
- Configuration types and resolution live in
  `chutoro-cli/src/cli/config.rs`; the clap DTOs and execution functions stay in
  `chutoro-cli/src/cli/commands.rs`. The binary parses once with clap,
  resolves the effective settings, and passes a `ResolvedRunSettings` value to
  the executor.
- Unit tests use `MapEnv` and `SubcommandFileContext`; binary tests spawn the
  built binary with a controlled environment and working directory. No test
  mutates the process environment.
- The users' guide documents the file, variables, and precedence; the
  developers' guide records the integration boundary; the design document
  records the layering; roadmap 0.3.5 tracks delivery.
- The imported upstream guides are pinned to
  `00d273c3bf3fa0b8009195c67be354df907c4a41` and live at
  `docs/ortho-config-users-guide.md` and
  `docs/ortho-config-v0-12-0-migration-guide.md`.

## Goals and non-goals

- Goals:
  - Preserve no-configuration CLI behaviour exactly.
  - Provide a documented file and environment contract with one precedence
    order.
  - Keep the dependency and MSRV increase confined to the application crate.
  - Make every precedence tier testable without process-environment mutation.
- Non-goals:
  - Named profiles, localization, JSON5 or YAML support, and a config-path
    flag.
  - Configuration for the planned incremental or diagnose commands.
  - Changing clustering-domain validation or the memory-guard estimate.

## References

- Issue [#362](https://github.com/leynos/chutoro/issues/362).
- [OrthoConfig user's guide](../ortho-config-users-guide.md).
- [OrthoConfig v0.12.0 migration guide](../ortho-config-v0-12-0-migration-guide.md).
- [Chutoro design, section 10.5.2](../chutoro-design.md#1052-layered-cli-configuration).
- [Roadmap item 0.3.5](../roadmap.md#03-command-line-interface-cli-and-operational-infrastructure).
- [Developers' guide, CLI configuration boundary](../developers-guide.md#cli-configuration-boundary).

## Addendum — 2026-12-25

[ADR 0019](adr-0019-root-selection.md) adds one setting under this contract.
`[cmds.run] allow_single_cluster` is configurable, defaults to `false` and uses
`cli_default_as_absent`. The flag accepts an optional value, so
`--allow-single-cluster=false` can override a configured `true`. The decision
above is unchanged.
