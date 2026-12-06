# Adopt ortho_config v0.12.0 for the chutoro CLI

This ExecPlan is a living document. The sections `Constraints`, `Tolerances`,
`Risks`, `Progress`, `Surprises & discoveries`, `Decision log`, and
`Outcomes & retrospective` must be kept up to date as work proceeds.

Status: IN PROGRESS

## Purpose / big picture

The `chutoro-cli` application currently accepts every setting on its command
line. Operators who run the same dataset repeatedly cannot keep tuning values
in one place, and deployment environments cannot adjust a memory guard without
rewriting a command. After this change, `chutoro run` reads a TOML
configuration file and `CHUTORO_CMDS_*` environment variables in addition to
its existing flags, while an invocation with no file and no configuration
variables behaves exactly as it does today: the same flags, defaults, stdout
summary, stderr diagnostics, and exit statuses.

The change is deliberately confined to the application crate. `chutoro-core`,
the providers, benchmarks, and `chutoro-test-support` keep their existing
dependency graphs and MSRVs. The reusable clustering library receives validated
plain values; it never learns about OrthoConfig.

## Conformance basis

- Issue [#362](https://github.com/leynos/chutoro/issues/362), "Adopt
  ortho_config v0.10.0 for the chutoro CLI", open. Its body names v0.12.0 and
  is the authority for this work.
- Baseline tree inspected on 2026-12-05 at
  `b73b35b6d2663c90b673355ea385ee5c8db55cfa` on branch `session/8a5df828`,
  renamed to `issue-362-adopt-ortho-config-v0-10-0-for-the-chutoro-cli`.
- Imported upstream guides, resolved from the annotated tag object
  `33317381aeab22b4639aa1733658b1c23e2baa2a` to commit
  `00d273c3bf3fa0b8009195c67be354df907c4a41`:
  - `docs/ortho-config-users-guide.md`, SHA-256
    `cf9bfb6f8d1b51a6153cca43d1c3b11d1ce9078a62e1163e7d889772bd5e7eaf`.
  - `docs/ortho-config-v0-12-0-migration-guide.md`, SHA-256
    `1df1d8a62835f0208af65ea88121fb4c6a8a2c174bfe1e8a679077a9d77447e1`.
- Roadmap items 0.3.1 (minimal CLI) and 2.1.5 (`--max-bytes` memory guard),
  plus the new 0.3.5 item recorded by this change.
- [ADR-0015](../adrs/adr-0015-cli-configuration-layering.md), recorded by this
  change.
- Repository instructions: `AGENTS.md`, and the toolchain/build routing in
  `docs/developers-guide.md`.

## Constraints

- Do not change the CLI surface when no configuration file or configuration
  environment variable is present. Flags, positional operands, defaults,
  stdout, stderr routing, help and version exits, and parse-failure exits stay
  as they are.
- Keep `path` and `column` as required CLI operands. Keep clustering-domain
  validation in `chutoro-core`. `--metric` stays CLI-only because its single
  enum variant makes a configured value indistinguishable from the default.
- Only `chutoro-cli` may depend on `ortho_config` and `serde`. Do not add either
  to any reusable crate.
- Keep OrthoConfig default features enabled; v0.12.0 does not build with
  `default-features = false`.
- Declare `rust-version = "1.89.0"` on `chutoro-cli`, the published v0.12.0
  floor, rather than relying on the workspace's stable pin.
- Use caret requirements for every new dependency.
- Tests must not mutate the process environment. Use `MapEnv`, injected file
  contexts, and isolated child processes.
- No file exceeds 400 lines. Every module starts with `//!`. Public items carry
  Rustdoc. Lint findings are fixed in code; any suppression is narrow, uses
  `#[expect]` with a reason, and is justified in the decision log.
- Markdown prose wraps at 80 columns and code blocks at 120 columns in
  en-GB-oxendict spelling. Imported upstream prose keeps its meaning; only link
  targets change.
- Run full repository gates through the `scrutineer` subagent, sequentially for
  this worktree.

## Tolerances (exception triggers)

- If the OrthoConfig derive generates code that trips the workspace's strict
  lints, prefer a narrowly scoped fix at the integration site. More than two
  suppression sites, or any workspace-wide lint change, stops the work for a
  decision.
- If the imported guides fail spelling or Markdown lint in more than ten
  distinct ways, record each category once and fix the source text rather than
  widening `typos.local.toml`; adding more than three local spelling patterns
  stops the work for a decision.
- If a subcommand loader cannot accept an injected working directory without
  reading process state, stop and record the exact call path; do not add a
  process-environment mutation to tests.
- If the new dependency graph fails `make deny`, report the offending crate and
  licence rather than widening the global allow-list. A per-crate exception is
  acceptable only with a recorded reason.
- If the full gates cannot run because compile admission is unhealthy, record
  the exact `build-limits-status` output and carry on with non-compiling work.

## Risks

- The OrthoConfig derive emits hidden structs in the caller's crate. Workspace
  lints deny missing documentation and `allow` attributes, so generated code
  may surface warnings that cannot be annotated at the call site. Mitigation:
  compile the integration early, record the exact diagnostic, and use the
  smallest module-scoped `#[expect]` that is actually fulfilled.
- Three independent subcommand loads each read the candidate files. A malformed
  file fails every command, while a type error inside an unselected section
  fails only that section. Mitigation: document this, and test that an invalid
  `[cmds.text]` value does not affect a Parquet run.
- `max_bytes` must keep its human-readable suffixes in every source. The CLI
  parser returns `u64`, while file and environment values arrive through Serde.
  Mitigation: one shared parser behind a `ByteSize` newtype, with unit and
  binary coverage for `"2G"`, plain integers, and invalid values.
- Configuration discovery could make tests depend on the developer's home
  directory. Mitigation: every unit test injects `HOME`, `XDG_CONFIG_HOME`, and
  `XDG_CONFIG_DIRS`; every binary test uses a child process with an explicit
  empty environment and working directory.
- Existing CLI tests construct `Cli` directly and call `run_cli`. A rewrite that
  requires clap matches would break them. Mitigation: keep those entry points
  as CLI-only wrappers and add a settings-aware path used by the binary.

## Progress

- [x] 2026-12-05: Renamed the branch, set the Lody session title, and linked the
  session from issue #362.
- [x] 2026-12-05: Imported the v0.12.0 guides from the resolved immutable
  commit and recorded their digests.
- [x] 2026-12-05: Captured the baseline at `b73b35b6` with rustc 1.99.1 and
  cargo-nextest 0.9.133; 61 focused CLI tests passed.
- [x] 2026-12-05: Recorded the configuration design in design section 10.5.2,
  ADR-0015, roadmap 0.3.5, and the documentation index.
- [x] 2026-12-05: Added `ortho_config = "0.12.0"`, `serde`, and
  `rust-version = "1.89.0"` to `chutoro-cli`; the derived types compile.
- [x] 2026-12-05: Implemented precedence resolution with injected sources and
  the process-backed binary wrapper.
- [x] 2026-12-05: Added exhaustive unit tests and binary-level child-process
  tests; 109 focused CLI tests pass.
- [x] 2026-12-05: Updated the users' and developers' guides and the
  documentation index.
- [x] 2026-12-05: Ran the seven commit gates sequentially. `make check-fmt`,
  `make lint`, `make test`, `make markdownlint`, `make nixie`,
  `make test-workflow-contracts`, and `make deny` all pass.
- [x] 2026-12-05: Cleared the local CodeRabbit review's four documentation
  findings: XDG discovery wording in the design and developers' guides, the
  default `$HOME/.config` location, the migration guide's redaction-example
  label, and the imported guide's test-provenance sentence.
- [x] 2026-12-05: Pushed the branch and opened draft PR #506. Hosted CI passed
  except CodeScene, which reported a Complex Method in the precedence matrix
  test; the test now uses a `highest_present` helper and `cs check` reports
  10.00 code health.
- [x] 2026-12-05: Pushed the CodeScene refactor and confirmed hosted CodeScene
  passes on the new head.
- [x] 2026-12-06: Rebased the branch onto `main`, first at `a9efe097` and then
  at `551705bc`. `main` had merged ADR-0013 for CodeScene coverage gates and
  ADR-0014 for trusted workspace publishing, so the CLI configuration ADR was
  renumbered from 0013 to 0015 and every reference updated.
- [x] 2026-12-06: Addressed the two CodeRabbit assessments in `6f56eecd`:
  scalar source names, raw environment-name preservation, non-configuration
  error rendering, the `cli.run` span, `cap_std` test staging with the lint
  exclusions removed, Parquet-name and `max_bytes` process cases, mixed-field
  cases, and corrected matrix and baseline inventory evidence.
- [ ] Clear both assessment follow-up conversations at the repaired head.
- [ ] Obtain the CodeRabbit formal review and reconcile its findings.
- [ ] Mark PR #506 ready and merge it once every gate is green.
- [x] 2026-12-06: Rebasing again onto `main` at `551705bc` moved the ADR to
  0015 (main merged ADR-0014 for trusted publishing), relocated the migration
  entry to `docs/v0-1-0-migration-guide.md`, and deduplicated the test helpers
  CodeScene flagged.
- [x] 2026-12-06: `build-test` exposed `chutoro-compile-contracts`'
  `documentation_examples_tests`: the new users-guide fences needed entries in
  `EXPECTED_EXAMPLE_IDS`, and the dependency-snippet contract treated the
  `[cmds.run]` TOML fence as a Cargo dependency list. Both IDs are registered,
  and configuration TOML fences are now classified explicitly while every TOML
  fence still has to parse.
- [x] 2026-12-06: Addressed both assessment follow-ups. The environment source
  name is now read verbatim and filtered out of the structured scan, so
  `["words"]`, `{ name = 1 }`, and whitespace-padded values survive for both
  namespaces and an explicit `--name` still wins. Process tests now cover
  competing Parquet layers, refusing and overridden `max_bytes` limits, and
  mixed fields whose two settings both produce observable outcomes. The
  baseline test and caller inventories record the five baseline test targets
  and the release-workflow and consumer-smoke callers added on `main` after the
  baseline.
- [x] 2026-12-06: Full gates on `90093946` pass: `make check-fmt`, `make lint`
  (interrogate 100%, rustdoc, Clippy, Whitaker, yamllint, actionlint),
  `make test` (1,990 nextest tests passed, 1 skipped, all workspace doctests),
  `make markdownlint`, and `make nixie`.
- [x] 2026-12-06: CodeScene flagged duplicated name-case test bodies in
  `tests/cli_config/main.rs`. The structured-name cases merged into the existing
  `NameCase` table, and `cs check` reports 10.00 for every changed file. The
  full gates re-ran green with the same 1,990 nextest tests.
- [x] 2026-12-06: Addressed the refreshed pre-merge warnings: corrected the
  stale MSRV statements in the developers' and users' guides, added `proptest`
  invariants plus per-multiplier boundary cases for `parse_byte_size`, and
  relabelled the gate evidence with the final revision
  (`make test-workflow-contracts`: 1,642 passed, 2 skipped; `make deny` ok).
- [x] 2026-12-06: Corrected the consumer-smoke claim and completed the caller
  search. `scripts/release/consumer-smoke.sh` now isolates the CLI's `HOME`,
  XDG tree, and four `CHUTORO_CMDS_*` variables. Its contract seeds distinct
  leaked values, records every CLI call separately, and asserts each receives
  the isolated paths. A search of all 114 locally cloned sibling repositories'
  `HEAD` trees found no non-documentation invocation. The final gate run
  recorded 1,994 nextest cases and 1,643 workflow-contract tests.
- [x] 2026-12-06: Addressed the formal review's seven findings. The raw
  environment name is now the highest explicit layer before typed extraction,
  so it masks an invalid file value (both namespaces have unit and process
  regressions). The logging test strips ANSI codes and matches
  `cli.run{command=run}`; the unselected-source test uses `name = []` and
  checks a text run rejects it; the smoke harness preserves `RUSTUP_HOME`; the
  users' guide qualifies Unix/Redox discovery, documents Windows, and states the
  `/etc/xdg` fallback correctly; the imported migration guide points at
  `#generate-every-format-at-once`.
- [x] 2026-12-06: Added the deterministic plain-byte boundary assertion
  (`"18446744073709551616"` is rejected) and corrected the no-panic property's
  comment. Split `_run_smoke` into smaller helpers after CodeScene flagged a
  Large Method; `cs check` reports 10.00 for the contract file.

## Surprises & discoveries

- 2026-12-05: OrthoConfig v0.12.0's subcommand support names configuration
  sections `[cmds.<command>]` and environment variables
  `PREFIX_CMDS_<COMMAND>_<FIELD>`. Subcommand file discovery has no config-path
  selector; it stacks `$HOME/.chutoro.toml`, the XDG `chutoro/config.toml`, and
  `./.chutoro.toml`, merging every file it finds.
- 2026-12-05: The `cli_default_as_absent` attribute only works through
  match-aware loaders, which also require `Default` to agree with the clap
  defaults. The config type therefore implements `Default` manually rather than
  deriving it.
- 2026-12-05: The `CHUTORO_` prefix is safe beside `CHUTORO_LOG_FORMAT` because
  subcommands read only `CHUTORO_CMDS_*`; the logging variable is never a
  configuration key.
- 2026-12-05: `anyhow::Error`'s plain `Display` prints only the outermost
  context, so a configuration failure logged as `%err` hid the file or value
  that failed. The binary now logs `format!("{err:#}")`, which preserves the
  cause chain.
- 2026-12-05: The CLI has no `--version` flag to preserve. Help remains a
  successful display request; an unknown `--version` keeps clap's parse failure.
- 2026-12-05: Adding the settings-aware documentation and the new error
  variants pushed `commands.rs` past the 400-line limit. The byte-size grammar
  moved to `byte_size.rs` and the summary renderer to `summary.rs`; both remain
  re-exported from `cli` so the public paths do not change.
- 2026-12-05: Whitaker's `no_std_fs_operations` rejects `std::fs` in the new
  test harnesses. The process-level configuration test is an ambient-boundary
  fixture by design, and the resolved-configuration unit tests stage real TOML
  files, so both are added to the lint's scoped exclusions with a rationale.
  The logging test did not need to create its HOME/XDG directories at all;
  missing candidates are absence, so those calls were removed rather than
  excluded.
- 2026-12-05: CodeScene flagged the precedence matrix test's two `if`/`else if`
  expectation chains as a Complex Method at the threshold. Extracting the
  `highest_present` helper removes the branching from the test; `cs check`
  reports 10.00 and `cs delta` against the base reports no new issues.
- 2026-12-06: OrthoConfig's environment provider parses unquoted `7` as a
  number and `true` as a boolean, so a `String` source name rejected those
  values. A field deserializer now accepts any scalar and preserves its text;
  the tests cover numeric, boolean-looking, and whitespace-padded names.
- 2026-12-06: The binary's error field must keep its old outer-context
  rendering for pre-existing failures. Only chains containing
  `CliError::Config` use the alternate `{err:#}` form. The `cli.run` span moved
  from `run_cli` to `run_cli_with_settings` so the binary and direct callers
  both get it exactly once.
- 2026-12-06: Rebasing onto current `main` exposed two ADR number collisions:
  `main` had merged ADR-0013 for CodeScene coverage gates and ADR-0014 for
  trusted workspace publishing. The CLI configuration decision is now ADR-0015
  at `docs/adrs/adr-0015-cli-configuration-layering.md`, with design, roadmap,
  contents, developers' guide, and ExecPlan references updated.
- 2026-12-06: The release-consumer loader and the compile-contract registry are
  separate gates. A `tested-example` marker makes the loader accept a fence, but
  `EXPECTED_EXAMPLE_IDS` must also list its identifier. The dependency-snippet
  test then assumed every `toml` fence was a Cargo manifest; the users' guide's
  configuration sample is not. It is now named in `CONFIGURATION_EXAMPLE_IDS`,
  a classification that keeps the default strict for any new TOML fence.
- 2026-12-06: Re-reading the raw name after the layered load cannot rescue a
  structured-looking value, because `CsvEnv` parses a value beginning with `[`,
  `{`, or a quote before the field deserializer runs. The name keys are now
  filtered out of the structured scan and applied as text above the file layer;
  an explicit `--name` still wins.
- 2026-12-06: A shared `tests/common/mod.rs` is compiled separately into every
  integration target, so helpers used by only one target produce `dead_code`
  warnings under `-D warnings`. The three process-level configuration targets
  are now submodules of one `tests/cli_config/` target, which removes the
  warning without a lint suppression.
- 2026-12-06: The release consumer smoke runs in a temporary directory but
  inherits the caller's environment. Configuration discovery makes `HOME`, XDG,
  and `CHUTORO_CMDS_*` inputs part of the documented CLI's behaviour, so the
  script now clears the four configuration variables and pins `HOME`,
  `XDG_CONFIG_HOME`, and `XDG_CONFIG_DIRS` for every CLI invocation.

## Decision log

- 2026-12-05: Configure `min_cluster_size` and `max_bytes` at `[cmds.run]`.
  These are the two operational tuning knobs already shared by both sources.
  Keep `path` and `column` CLI-only because they name the data being clustered,
  and keep `--metric` CLI-only because the single variant makes configuration
  meaningless today.
- 2026-12-05: Configure the data-source display name per source at
  `[cmds.parquet]` and `[cmds.text]`. This is the smallest setting that gives
  each subcommand a real namespace and preserves the current `--name` meaning.
- 2026-12-05: Use TOML only, with OrthoConfig's default features. Enable JSON5
  or YAML only when a user needs them; no such requirement exists.
- 2026-12-05: Do not add a `--config-path` flag. The subcommand loader offers
  no such flag, and adding one would change the help surface. Discovery is the
  documented home, XDG, and project stack.
- 2026-12-05: Do not offer named profiles. The CLI has no profile selector in
  its published surface, and adding one now would expand the command language
  beyond this issue.
- 2026-12-05: Do not localize the CLI. It is English-only today; adding
  `ortho_l10n` to a binary would create a translation surface with no source
  catalogue.
- 2026-12-05: The binary is `chutoro-cli`, not a `cargo-<name>` subcommand, so
  the Cargo external-subcommand entry shape does not apply.
- 2026-12-05: Split the clap DTOs from the configuration types. The DTOs keep
  the published parser, help, and tests; the configuration types carry the
  derive and merge policy. `run_cli` and `run_command` remain CLI-only entry
  points for direct callers, while the binary uses a settings-aware path.
- 2026-12-05: The existing process-level logging tests now spawn the binary
  with `env_clear`, a temporary `HOME`, and a temporary XDG tree. Configuration
  discovery makes the inherited environment part of the test input, so this
  isolation is the design change those tests accept; their assertions are
  otherwise unchanged.
- 2026-12-05: `deny_gate_test.py` pins the exact licence-exception list, so
  adding the `option-ext`/MPL-2.0 exception correctly failed that contract. The
  test now asserts both active exceptions and checks each exception's rationale
  comment above its header. The policy remains an exact list rather than a
  minimum.
- 2026-12-05: The local CodeRabbit review found four documentation-accuracy
  issues and no code issues. The design and developers' guides now say only the
  first existing XDG `chutoro/config.toml` is read; the users' guide names the
  `$HOME/.config` fallback; the imported migration guide labels the linked
  example as field redaction; and the imported users' guide attributes its
  tested examples to the pinned upstream suite rather than to Chutoro tests.
- 2026-12-05: The CodeScene Complex Method finding is repaired by extracting
  `highest_present` rather than suppressing the rule. The helper is test-only,
  generic over the value type, and documents the precedence it encodes.
- 2026-12-06: The rebased CLI configuration ADR is renumbered from 0013 to
  0015 as `main` merged those numbers, so every decision retains a stable,
  unique identifier; the design document and roadmap keep the ADR-0015 links.
- 2026-12-06: The test lint exclusions were removed rather than retained.
  Test fixtures now stage files through `cap_std::fs::Dir`, so
  `no_std_fs_operations` passes without a suppression and the tests still use
  ambient temporary directories as their explicit boundary.
- 2026-12-06: The process-level suite is one `tests/cli_config/` target with
  `common`, `limits`, and `sources` submodules. It covers competing Parquet
  layers, refusing and overridden `max_bytes` limits, and mixed fields, while
  keeping every file under 400 lines and avoiding per-target `dead_code`
  warnings.
- 2026-12-06: Source names bypass the structured environment layer. The two
  name variables are read verbatim and removed from the scan the provider
  deserializes, because the provider parses array-, table-, and quote-shaped
  values before the field deserializer can preserve them.

## Context and orientation

`chutoro-cli/src/cli/commands.rs` owns the clap DTOs (`Cli`, `Command`,
`RunCommand`, `RunSource`, `ParquetArgs`, `TextArgs`), the execution functions,
and the summary renderer. `chutoro-cli/src/main.rs` parses, runs, and renders.
`chutoro-cli/src/logging.rs` installs tracing with `CHUTORO_LOG_FORMAT` and
`RUST_LOG`.

The new `chutoro-cli/src/cli/config.rs` owns the OrthoConfig-derived types, the
shared byte-size parser, and the resolution entry points. It is application
code, not domain code. The resolution result is a plain `ResolvedRunSettings`
value consumed by the execution functions.

The imported guides live beside the project guides:
`docs/ortho-config-users-guide.md` and
`docs/ortho-config-v0-12-0-migration-guide.md`. All their relative links point
at the upstream repository at commit `00d273c3`.

### Baseline CLI inventory

At `b73b35b6` the command surface was:

- Binary: `chutoro-cli` (library plus binary target), top-level clap name
  `chutoro`.
- Commands: `chutoro run parquet <path> --column <name>` and
  `chutoro run text <path> --metric levenshtein`.
- Shared flags: `--min-cluster-size <usize>` defaulting to `5`,
  `--max-bytes <size>` with the human-readable suffix parser, and optional
  `--name <string>` on each source. The positional path and Parquet `--column`
  are required.
- Environment: `CHUTORO_LOG_FORMAT` selects `human` or `json` diagnostics;
  `RUST_LOG` supplies tracing directives. No configuration environment
  variables or files existed.
- Streams: the clustering summary is human-readable text on `stdout`;
  diagnostics are on `stderr`.
- Exit statuses: `0` for success and successful help display, `1` for runtime
  failures, and clap's `2` for parse failures. There is no machine-readable
  output format and no version flag.
- Callers at `b73b35b6`: no CI workflow, Makefile, or repository script
  invoked the binary; references were documentation, CLI tests, and test
  helpers.
- Callers introduced on `main` after the baseline and present at the rebase
  base `551705bc`: `.github/workflows/release.yml` runs
  `target/debug/chutoro-cli --help` on the unpacked release crate, and
  `scripts/release/consumer-smoke.sh` installs the released CLI and runs
  `--help` plus the documented CLI cases. `--help` exits during clap parsing.
  The smoke cases inherit the caller's environment, so the script now isolates
  the CLI's `HOME`, `XDG_CONFIG_HOME`, `XDG_CONFIG_DIRS`, and four
  `CHUTORO_CMDS_*` variables before each invocation; a workflow contract
  asserts that a leaked configuration variable does not reach the CLI.
- Cross-repository caller search: all 114 locally cloned sibling repositories
  were searched at their `HEAD` trees for `chutoro-cli` in non-Markdown,
  non-lock, and non-JSON files; none invokes the binary. The search covers
  committed tree content only, excludes documentation references, and cannot
  cover repositories that are not cloned locally or whose remotes are
  inaccessible. The in-repository search covers workflows, the Makefile,
  scripts, tests, and documentation.
- Baseline test inventory: `cargo nextest run -p chutoro-cli --all-features`
  selected 61 cases from five targets. The 33 test declarations were 12 in
  `cli::tests`, 7 in `cli::test_memory_guard`, 9 in `logging`, 1 in
  `logging_conflict`, and 4 in `logging_startup`; `rstest` cases and parameter
  tables expanded them to the 61 selected cases, all passing.

## Plan of work

1. Record the decision in `docs/chutoro-design.md` (subsection 10.5.2),
   `docs/adrs/adr-0015-cli-configuration-layering.md`, and a new roadmap item
   0.3.5. Add the guides and ADR to `docs/contents.md`.
2. Add `ortho_config = "0.12.0"` and `serde` to `chutoro-cli/Cargo.toml`, and
   declare `rust-version = "1.89.0"`. Compile the derived types before writing
   behaviour so lint interactions are known early.
3. Implement `ByteSize`, `RunSettings`, `ParquetSettings`, `TextSettings`, and
   `ResolvedRunSettings` in `chutoro-cli/src/cli/config.rs`. Implement
   `resolve_run_settings_with_sources` over
   `load_and_merge_subcommand_for_with_matches_with_sources_at` with an injected
   `SubcommandFileContext` and `MapEnv`; provide a process-backed wrapper for
   the binary.
4. Thread the resolved settings through `commands.rs` and `main.rs` without
   changing the CLI-only wrappers. Preserve the existing tracing spans and
   fields, using the effective values.
5. Add unit tests for the exhaustive presence matrix, explicit CLI values equal
   to defaults, discovery order, malformed and invalid sources, unknown keys,
   and per-source isolation. Add binary-level child-process tests for
   no-configuration parity, file/environment/CLI precedence, logging, and error
   streams.
6. Update the users' guide, developers' guide, design document, ADR, roadmap,
   contents index, and this plan. Run every gate and clear CodeRabbit findings.
7. Commit atomically, push the branch, open a draft PR, and shepherd it to
   equilibrium and a merge.

## Concrete steps

All commands run from the worktree root. Compiler builds wait for the shared
admission pool; a queued build is not a failure.

1. Add the dependency and compile:

   ```sh
   cargo check -p chutoro-cli --all-targets --all-features 2>&1 | tee /tmp/check-chutoro-cli-issue-362.out
   ```

2. Run the focused tests while iterating:

   ```sh
   cargo nextest run -p chutoro-cli --all-features 2>&1 | tee /tmp/test-chutoro-cli-issue-362.out
   ```

3. Run the documentation gates:

   ```sh
   make markdownlint
   make nixie
   ```

4. Run the full gates serially through `scrutineer`:

   ```sh
   make check-fmt
   make lint
   make test
   make deny
   ```

5. Commit each milestone, then push and open the draft PR with `gh`.

## Validation and acceptance

A reviewer can observe the following.

- With a clean environment and no `.chutoro.toml`, a four-line text input and
  no flags fails with the existing insufficient-items diagnostic, because the
  default minimum cluster size is five. Passing `--min-cluster-size 4` succeeds
  and prints the unchanged summary on stdout.
- Adding `.chutoro.toml` with `[cmds.run] min_cluster_size = 4` makes the same
  four-line run succeed. Setting `CHUTORO_CMDS_RUN_MIN_CLUSTER_SIZE=5` makes it
  fail again. Adding `--min-cluster-size 4` makes it succeed. Adding
  `--min-cluster-size 5` makes it fail even though the file says four.
- `[cmds.parquet] name = "vectors"` changes the `data source:` line of a
  Parquet run; `CHUTORO_CMDS_PARQUET_NAME` overrides it; `--name` overrides
  both.
- A malformed `.chutoro.toml` exits with status 1, writes a configuration
  diagnostic to stderr, and writes nothing to stdout.
- `CHUTORO_LOG_FORMAT=json` still produces JSON diagnostics on stderr while the
  summary remains plain text on stdout.
- `chutoro-cli --help` still exits successfully; an unknown flag still exits
  with clap's parse-failure status.

Gate evidence on `2d138bf9`, the repair commit:

- `make check-fmt`: 85 files left unchanged.
- `make lint`: interrogate 100%, rustdoc, workspace Clippy, Whitaker, yamllint,
  and actionlint all pass.
- `make test`: nextest reports `1999 tests run: 1999 passed, 1 skipped`; all
  workspace doctests pass.
- `make markdownlint`: 85 files, 0 issues; spelling unchanged.
- `make nixie`: all diagrams validated.
- `make test-workflow-contracts`: `1643 passed, 2 skipped`.
- `make deny` with a clean Git environment (including `GIT_EXEC_PATH`
  unset): `advisories ok, bans ok, licenses ok`. The pre-existing unmatched
  `libbz2-rs-sys` licence-exception warning remains non-fatal.

Earlier candidates passed the same gates with different counts: `24c05d89`
reported 1,994 nextest cases, and `b0a7f4a` reported 1,932. Those results are
historical evidence for those revisions only; the counts above describe
`2d138bf9`.

## Verification plan

The change introduces one invariant over a finite structure: for every
combination of present sources, the resolved value is the value of the highest
present source, and an explicit CLI value equal to the default still outranks a
configured value. The run-settings source space has three optional tiers above
the built-in default, so an exhaustive `rstest` matrix of the eight presence
combinations covers it. The per-source name space has the same three tiers for
each of the two source namespaces. Generated-value sampling adds no structural
coverage and is therefore not used; the value domain does not change
precedence, so a property test would only re-sample the same finite partition.

Acceptance evidence:

- `cli::test_config::precedence_matrix_uses_highest_present_source` enumerates
  all eight run-settings presence combinations with distinct file, environment
  and command-line values. The all-absent row exercises the built-in default;
  every other row supplies at least one higher tier. The test fails if the
  order is reversed or a layer is dropped.
- `cli::test_config_scalars::explicit_flags_override_only_their_own_field`
  proves that an explicit `--min-cluster-size` or `--max-bytes` overrides only
  its own field while the other field still comes from file or environment.
- `cli::test_config::source_name_uses_highest_present_source` covers all eight
  presence combinations for each source namespace, and
  `cli::test_config_scalars::source_name_accepts_scalar_*` covers numeric and
  boolean scalar values.
- `cli::test_config::explicit_cli_value_equal_to_default_wins` proves the
  `cli_default_as_absent` path, the one case a value comparison cannot detect.
- `cli::test_config::*` cover discovery order, malformed TOML, invalid
  `max_bytes`, unknown keys, missing optional files, and per-source isolation.
- The `tests/cli_config/` target covers no-configuration parity, text-source
  file/environment/CLI precedence, stdout/stderr separation, and exit statuses
  in `main.rs`; `tests/logging_startup.rs` covers logging formats and the
  `cli.run` span.
- `tests/cli_config/sources.rs` supplies competing Parquet layers (file and
  environment; file, environment, and CLI) and a structured environment name,
  plus `max_bytes` values from each source with plain integers and suffixes.
- `tests/cli_config/limits.rs` proves the limit is effective: refusing limits
  from file and environment abort with `CHUTORO_MEMORY_LIMIT_EXCEEDED`, while a
  higher-precedence generous environment or CLI value permits the run. Its
  mixed-field cases show one explicit flag overriding only its own field while
  the other value from file or environment still decides the outcome.

Non-vacuity: every run-settings row with a higher tier supplies a value
distinct from the built-in default, so an implementation that always returned
the default or ignored a supplied tier would fail at least one non-absent row.
The all-absent row anchors the default. A negative control is included by
asserting the explicit-CLI-equals-default case against a differently configured
file value. The `max_bytes` process cases are non-vacuous in both directions: a
refusing limit aborts with the memory-guard error code, and the same value
overridden by a higher tier succeeds, so a run that ignored the limit could not
produce the refusal.

Third-party interfaces are treated as axioms: OrthoConfig's documented
`[cmds.<name>]` and `PREFIX_CMDS_<NAME>_*` namespaces, and clap's
`ValueSource::CommandLine` distinction. The repository-owned integration is
verified against those interfaces through the real loaders rather than a mock.

## Idempotence and recovery

Every step is a normal Cargo, Make, or Git operation and can be re-run. Tests
write only to temporary directories. If a gate fails, read its captured log,
fix the cause, and re-run that gate; do not re-run an unrelated gate first. If
a milestone must be abandoned, revert its commit rather than amending history.

## Artefacts and notes

Baseline: commit `b73b35b6d2663c90b673355ea385ee5c8db55cfa`; cargo 1.99.1
(5f94df478 2026-08-27); rustc 1.99.1 (58cf8f9c3 2026-10-13); cargo-nextest
0.9.133 (65e806bd5 2026-04-14).

Imported guide provenance: annotated tag `v0.12.0`, tag object
`33317381aeab22b4639aa1733658b1c23e2baa2a`, commit
`00d273c3bf3fa0b8009195c67be354df907c4a41` (tagger date 2026-12-01T19:38:05Z).
No different resolution was needed.

## Outcomes & retrospective

The CLI resolves `[cmds.run]`, `[cmds.parquet]`, and `[cmds.text]` TOML
settings and `CHUTORO_CMDS_*` environment variables through OrthoConfig
v0.12.0, with defaults below files, files below the environment, and the
environment below explicit command-line arguments. The published clap parser,
help, summary, diagnostics, streams, and exit statuses are unchanged without
configuration. Source names are read verbatim, so values containing brackets,
quotes, or surrounding spaces survive. The functional candidate passed 143
focused CLI tests, the full local gate set, and 1,999 workspace nextest cases;
the post-rebase documentation gates and hosted CodeScene also pass.

The main lessons were that `anyhow`'s plain `Display` hides the configuration
cause, that strict workspace lints are better satisfied by capability-based
test staging than by exclusions, and that rebasing onto current `main` twice
required renumbering the CLI configuration ADR from 0013 to 0015. Remaining
work is the CodeRabbit review, the assessment conversations, and the merge.

## Revision note

- 2026-12-05: Initial draft, including the design decisions taken before
  implementation and the verification strategy.
- 2026-12-06: Recorded the rebases onto `a9efe097` and `551705bc`, the
  ADR-0015 renumber, the CodeScene refactor, and the CodeRabbit pre-merge
  documentation fixes.
- 2026-12-06: Recorded the documentation-example registry repair after
  `build-test` rejected the two new users-guide fence identifiers and treated
  the configuration TOML example as a dependency snippet. The documentation
  index also lost its link to the deleted `migration-notes.md`.
- 2026-12-06: Recorded the assessment follow-up repairs: verbatim environment
  names via a filtered scan, competing-layer and effective-limit process tests,
  mixed-field coverage, the consolidated `tests/cli_config/` target, and the
  corrected baseline test and caller inventories.
- 2026-12-06: Recorded the pre-merge warning repairs: the MSRV statements, the
  `parse_byte_size` property and boundary tests, the consumer-smoke isolation,
  the cross-repository caller search, the final-revision gate evidence, and the
  historical 1,932-case result's revision.
