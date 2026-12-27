.PHONY: help all clean test test-msrv prepare-nested-builds prepare-criterion-fixture test-doc build release typecheck lint lint-clippy lint-whitaker fmt check-fmt markdownlint nixie spelling deny install-kani install-verus kani kani-check kani-full verus bench test-workflow-contracts test-scheduling-contract interrogate ci-telemetry-series

# `lint-clippy` and `lint-whitaker` share Cargo's package cache and the
# compiler-admission pool. Running them under `make -j` makes two builds
# compete for the same slots, so this gate stays sequential.
.NOTPARALLEL: lint

export PATH := $(HOME)/.cargo/bin:$(HOME)/.local/bin:$(HOME)/.bun/bin:$(PATH)

APP ?= chutoro-cli
CARGO ?= cargo
# Optional development-speed route. The standard `build`, `test`, `typecheck`
# and `lint` recipes keep the repository pin and the build standard;
# `dev-build` and `dev-test` select the pinned nightly Cranelift fragment
# instead. Cargo must see that fragment only through the explicit `--config`
# argument in `DEV_CARGO`, so nothing activates it by accident.
DEV_FAST_TOOLCHAIN := $(strip $(file <tools/dev-fast/TOOLCHAIN))
DEV_FAST_CONFIG := tools/dev-fast/config.toml
DEV_CARGO = $(CARGO) +$(DEV_FAST_TOOLCHAIN) --config $(DEV_FAST_CONFIG)
# `$(file <…)` yields nothing for a missing file and strips to nothing for an
# empty one, and `cargo +` with nothing after it falls back to the default
# toolchain. The route would then compile with a toolchain the pin never
# names and report success, which is the one outcome the pin exists to
# prevent. The check lives here rather than in a file-wide `$(error)` for the
# same reason the host checks do: the standard gates read this variable too,
# and a broken development pin must not fail them.
DEV_FAST_TOOLCHAIN_CHECK = $(if $(DEV_FAST_TOOLCHAIN),,$(error tools/dev-fast/TOOLCHAIN is missing or empty, so the development route cannot pin a toolchain; restore the pinned nightly before running dev-build, dev-test, or install-dev-fast))
# An assigned RUSTFLAGS replaces every `rustflags` table, including the
# fragment's, so both development routes compose the fragment's flags into an
# inherited value rather than replacing it. Passing RUSTFLAGS to `dev-build`
# at all is what turns the substitution on: with it unset Cargo reads the
# fragment's own table, but with it set - even to an empty string - Cargo uses
# the assignment and silently drops the mold flag and both documentation
# denials. `$${RUSTFLAGS:+$$RUSTFLAGS }` therefore restates the fragment's
# flags exactly as `$(STANDARD_RUSTFLAGS)` restates `.cargo/config.toml`'s.
#
# The host probe is evaluated once, with its exit status. Defaulting the pair
# to `$(shell uname -s)` under `?=` re-ran the probe on every reference, so one
# recipe could pass the emptiness check and then select its flags from a second
# expansion that failed, dropping the linker flag while the target reported
# success. `:=` captures one answer for the whole run.
# The exit status is appended by the shell itself rather than read back from
# `.SHELLSTATUS`. That variable reports whichever `$(shell)` call ran last, so
# a read back is correct only while no other call intervenes between the probe
# and the read — an ordering this file satisfies today only because
# `BUILD_HOST_OS`'s call comes further down. Appending the status inside the
# probe binds it to its own answer, so the check cannot be broken by adding a
# shell call above or below.
DEV_FAST_HOST_PROBE := $(shell { uname -s; echo "DEV_FAST_PROBE_STATUS=$$?"; })
DEV_FAST_HOST_PROBE_OS := $(filter-out DEV_FAST_PROBE_STATUS=%,$(DEV_FAST_HOST_PROBE))
DEV_FAST_HOST_PROBE_STATUS := $(patsubst DEV_FAST_PROBE_STATUS=%,%,$(filter DEV_FAST_PROBE_STATUS=%,$(DEV_FAST_HOST_PROBE)))
DEV_FAST_HOST_OS ?= $(DEV_FAST_HOST_PROBE_OS)
# A caller-supplied value is checked for emptiness but not against the probe,
# so `DEV_FAST_HOST_OS=Linux` still works on a host where `uname` cannot run.
DEV_FAST_HOST_OS_IS_PROBED := $(filter file,$(origin DEV_FAST_HOST_OS))
# A failed probe yields an empty string, and an empty string is not Linux, so
# every `$(if $(filter Linux,...))` below would quietly select the non-Linux
# branch. A probe that prints a value and still exits non-zero is just as
# misleading: its answer would select the Linux branch while the command that
# produced it reported failure. The checks live in the development recipes
# rather than in a file-wide `$(error)`, because parse-time validation would
# also fail the standard gates, which do not use this route at all.
DEV_FAST_HOST_EMPTY_CHECK = $(if $(strip $(DEV_FAST_HOST_OS)),,$(error Cannot determine the development host OS: `uname -s` returned nothing. Set DEV_FAST_HOST_OS explicitly))
DEV_FAST_HOST_STATUS_CHECK = $(if $(DEV_FAST_HOST_OS_IS_PROBED),$(if $(filter 0,$(DEV_FAST_HOST_PROBE_STATUS)),,$(error Cannot determine the development host OS: `uname -s` exited $(DEV_FAST_HOST_PROBE_STATUS). Set DEV_FAST_HOST_OS explicitly)),)
DEV_FAST_HOST_CHECK = $(DEV_FAST_HOST_EMPTY_CHECK)$(DEV_FAST_HOST_STATUS_CHECK)
# Every development recipe needs both answers, so one name carries the pair.
DEV_FAST_CHECK = $(DEV_FAST_TOOLCHAIN_CHECK)$(DEV_FAST_HOST_CHECK)
DEV_FRAGMENT_RUSTFLAGS = $(strip -Dmissing_docs \
	-Dmissing_crate_level_docs \
	$(if $(filter Linux,$(DEV_FAST_HOST_OS)),-Clink-arg=-fuse-ld=mold))
DEV_TEST_RUSTFLAGS = $(strip -D warnings $(DEV_FRAGMENT_RUSTFLAGS))
# The poisoned-lock regressions panic while a lock guard is alive, then inspect
# the poison. That needs a backend that can unwind a panic; the opt-in
# Cranelift route aborts the process instead ("failed to initiate panic, error
# 5"). `dev-test` therefore excludes the named graph helper case and every case
# whose name carries the `poison_recovery` marker. The marker is a bare
# `test(...)` predicate, which nextest treats as a substring match, so one
# clause covers the regression family across crates. The standard `test` gate -
# which stays on the repository pin - deliberately excludes none of them, so
# every regression still runs at the merge gate.
POISONED_LOCK_TEST = hnsw::cpu::test_helpers::tests::graph_helpers_report_poisoning_without_reconfiguring
DEV_TEST_FILTER = not kind(bench) & not ((package(chutoro-core) & test(=$(POISONED_LOCK_TEST))) | test(poison_recovery))
WHITAKER ?= whitaker
BUILD_JOBS ?=
CLIPPY_FLAGS ?= --all-targets --all-features -- -D warnings
RUSTDOC_FLAGS ?= --cfg docsrs -D warnings
MDLINT ?= markdownlint-cli2
# `make fmt` and `make check-fmt` call mdtablefix directly. `--git` selects the
# Markdown files Git tracks and `--include-untracked` adds the untracked files
# Git does not ignore, so a new document is formatted before it is staged.
# Both modes need mdtablefix 0.6.0 or later; CI pins the version at the
# install-mdtablefix step.
MDTABLEFIX ?= mdtablefix
MDTABLEFIX_SELECT = --git --include-untracked
MDTABLEFIX_RULES = --wrap --renumber --breaks --ellipsis --fences
NEXTEST_PROFILE ?= $(if $(CI),ci,default)
NIXIE ?= nixie
UV ?= uv
UV_ENV = UV_CACHE_DIR=.uv-cache UV_TOOL_DIR=.uv-tools
LADING = $(UV_ENV) $(UV) run --python 3.14 --project tools/lading --locked lading
LADING_INSTALLED = $(UV_ENV) $(UV) run --python 3.14 --project tools/lading --no-sync lading
PUBLISHED_CRATES = chutoro-core chutoro-providers-dense chutoro-providers-text chutoro-cli
# Override Cargo's development linker configuration on release runners.
release_empty :=
RELEASE_RUSTFLAGS := $(release_empty) $(release_empty)

# The CV-005 CodeScene contracts live in shared-actions and run from a full
# commit, so a fix is a pin bump. `.github/cv005.toml` holds this repository's
# only parameters.
# The collector publishes to an orphan branch, so reading the series is a
# fetch and an archive extraction into an ignored directory. `CI_TELEMETRY_REF`
# names the local tracking ref the fetch writes; `CI_TELEMETRY_WINDOW` is the
# window the printed table covers.
CI_TELEMETRY_REF ?= refs/remotes/origin/ci-telemetry
CI_TELEMETRY_WINDOW ?= 7d
CI_TELEMETRY_SERIES_DIR ?= target/ci-telemetry-series

CV005_CONTRACTS_REF ?= 3754876bc4e94dc65c83af3def37828934f8f65e
CV005_CONTRACTS = $(UV_ENV) $(UV) tool run --python 3.13 \
	--from 'git+https://github.com/leynos/shared-actions@$(CV005_CONTRACTS_REF)\#subdirectory=packages/cv005-contracts' \
	cv005-contracts

TYPOS_CONFIG_BUILDER_VERSION ?= v0.1.3
TYPOS_CONFIG_BUILDER = $(UV_ENV) $(UV) tool run --python 3.14 --from \
	"git+https://github.com/leynos/typos-config-builder.git@$(TYPOS_CONFIG_BUILDER_VERSION)" \
	typos-config-builder

# Prover acquisition and execution belong to the shared rust-prover-tools
# package, pinned to a reviewed commit. It owns the bounded HTTPS downloader,
# the archive digests, extraction, and the install layout, so this repository
# keeps only the pins under `tools/`, the workflow wiring, and the runner
# parameters. `uv tool run` keeps a Rust contributor from needing a project
# virtual environment, and `UV_ENV` keeps uv's state beside the other helper
# tooling.
PROVER_TOOLS_SOURCE ?= git+https://github.com/leynos/rust-prover-tools@b7e3c3e1b42f74b0b4742367f2972f813f66d69c
PROVER_TOOLS_PYTHON ?= 3.14
PROVER_TOOLS ?= $(UV_ENV) $(UV) tool run --python $(PROVER_TOOLS_PYTHON) \
	--from $(PROVER_TOOLS_SOURCE) prover-tools

KANI_INSTALL_FLAGS ?=
VERUS_INSTALL_FLAGS ?=
# The legacy single-file override still names one proof; otherwise both edge
# harvest proofs run, in this order. Verus accepts one input filename per
# invocation, so the package verifies them one at a time and stops at the
# first failure.
VERUS_PROOF_FILES ?= $(if $(VERUS_PROOF_FILE),$(VERUS_PROOF_FILE),\
	verus/edge_harvest_proofs.rs verus/session_core_distance.rs \
	verus/session_refresh.rs verus/insertion_commit.rs \
	verus/cluster_selection.rs)
VERUS_PROOF_ARGS = $(foreach proof,$(VERUS_PROOF_FILES),--proof-file "$(proof)")

# All Kani wiring (the harness manifest, the run checker and both tiers) lives
# in one included fragment, so the prover surface has one owner and this file
# keeps its own targets and recipes readable.
include tools/kani/kani.mk


# Declared before `build`, so the default goal is stated rather than inherited
# from whichever target happens to appear first. GNU make takes the first
# ordinary target as the default, and `build` is the one a bare `make` must
# keep building.
.DEFAULT_GOAL := build


# The development build standard (concordat rule `rust-build-defaults`):
# the parallel `rustc` frontend on every target and the mold linker on Linux.
# The pin is a dated nightly, which is what makes `-Zthreads` available. An
# assigned RUSTFLAGS replaces every
# `rustflags` table in .cargo/config.toml, so each recipe that sets it
# composes this onto any inherited value (CI's setup-rust exports one),
# except coverage, which stays on the platform linker, and Whitaker, which runs
# under the toolchain its installer manages and takes none of the standard.
BUILD_HOST_OS := $(shell uname -s)
STANDARD_LINKER_FLAGS := $(if $(filter Linux,$(BUILD_HOST_OS)),-Clink-arg=-fuse-ld=mold)
STANDARD_THREADS_FLAG ?= -Zthreads=8
STANDARD_RUSTFLAGS := $(STANDARD_THREADS_FLAG) -Dmissing_docs -Dmissing_crate_level_docs $(STANDARD_LINKER_FLAGS)

build: target/debug/$(APP) ## Build debug binary
release: target/release/$(APP) ## Build release binary

all: release spelling test-workflow-contracts deny ## Default target builds release binary and checks spelling

clean: ## Remove build artefacts
	$(CARGO) clean

# Pay for the nested builds that three test binaries start inside their own
# timed bodies, with no wall-clock cap: on a saturated host the wait for a compile
# slot can outlast any fixed allowance, and the CI job ceiling bounds the run
# instead. The compile-contract tests are the only way to fill trybuild's
# scratch project and the fixture target directories, so they run here, once
# and serially, with all features (as `make test` does) and then with the
# default features (so a direct run without `--all-features` finds its
# feature-negative fixtures built). A failing warm-up fails with its own error.
# The build flags the warm-up uses. `make test` adds the gate's flags to any
# inherited `RUSTFLAGS`; a setup script that delegates here for a direct or
# coverage run passes `NESTED_WARMUP_INHERIT=1`, so the warm-up builds under
# exactly the flags the caller's nextest run will use (the environment is left
# untouched, so an unset `RUSTFLAGS` stays unset and `.cargo/config.toml`
# applies) and the timed tests reuse its artefacts.
WARMUP_ENV = $(if $(NESTED_WARMUP_INHERIT),,RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }-D warnings $(STANDARD_RUSTFLAGS)")

.PHONY: prepare-benches-build prepare-compile-contracts
prepare-benches-build: ## Warm the nested release build the benchmark smoke test starts
	$(CARGO) fetch --locked --target "$${CARGO_BUILD_TARGET:-host-tuple}"
	$(WARMUP_ENV) $(CARGO) bench --offline --locked -p chutoro-benches --benches --no-run $(BUILD_JOBS)

prepare-compile-contracts: ## Warm the nested builds the compile-contract tests start
	$(CARGO) fetch --locked --target "$${CARGO_BUILD_TARGET:-host-tuple}"
	$(WARMUP_ENV) $(CARGO) test --offline --locked --all-features --no-fail-fast -p chutoro-compile-contracts $(BUILD_JOBS) -- --test-threads=1
	$(WARMUP_ENV) $(CARGO) test --offline --locked --no-fail-fast -p chutoro-compile-contracts $(BUILD_JOBS) -- --test-threads=1

# The baseline end-to-end test builds this isolated Criterion workspace with
# its own target directory and replaces the repository's rustflags, so the
# warm-up must reproduce those exact conditions or the test rebuilds inside its
# timed body. `env -u` is required: an empty CARGO_ENCODED_RUSTFLAGS would
# still take precedence over RUSTFLAGS.
CRITERION_FIXTURE_TARGET = $(CURDIR)/target/benchmark-baseline-fixture
prepare-criterion-fixture: ## Warm the isolated Criterion fixture the baseline end-to-end test builds
	$(CARGO) fetch --locked --manifest-path chutoro-test-support/tests/fixtures/criterion_baseline_fixture/Cargo.toml --target "$${CARGO_BUILD_TARGET:-host-tuple}"
	env -u CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR="$(CRITERION_FIXTURE_TARGET)" RUSTFLAGS="-D warnings" \
		$(CARGO) bench --offline --locked --no-run $(BUILD_JOBS) \
		--manifest-path chutoro-test-support/tests/fixtures/criterion_baseline_fixture/Cargo.toml \
		--bench baseline

prepare-nested-builds: prepare-benches-build prepare-compile-contracts prepare-criterion-fixture ## Warm every nested build the tests start

test: prepare-nested-builds ## Run tests with warnings treated as errors
	$(CARGO) fetch --locked --target "$${CARGO_BUILD_TARGET:-host-tuple}"
	NESTED_BUILDS_PREPARED=1 RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }-D warnings $(STANDARD_RUSTFLAGS)" $(CARGO) nextest run --profile $(NEXTEST_PROFILE) --all-targets --all-features $(BUILD_JOBS) -E 'not kind(bench)'
	$(MAKE) test-doc

# `cargo nextest` does not run doctests, so `make test` runs this target as a
# second step and CI invokes it directly. Doctest snippets are compiled as
# external crates, which is what makes a public example a genuine API check.
test-doc: ## Compile and run workspace doctests
	RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }-D warnings $(STANDARD_RUSTFLAGS)" $(CARGO) test --doc --workspace --all-features $(BUILD_JOBS)

target/%/$(APP): ## Build binary in debug or release mode
	$(if $(findstring release,$(@)),RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }-Dmissing_docs -Dmissing_crate_level_docs",RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(STANDARD_RUSTFLAGS)") $(CARGO) build $(BUILD_JOBS) $(if $(findstring release,$(@)),--release) --bin $(APP)

# Interrogate measures docstring presence over every Python file the repository
# owns. Add a new Python directory to INTERROGATE_TARGETS. No `--python` pin: a
# managed interpreter would be downloaded, and a PyO3 build could link it.
INTERROGATE_VERSION ?= 1.7.0
INTERROGATE_TARGETS ?= scripts tests
# Level 2 prints a MISSED row per undocumented definition, which the
# `interrogate` target fails on: the rounded percentage alone passes a lone gap.
INTERROGATE_FLAGS ?= -vv --fail-under 100
INTERROGATE = $(UV) tool run \
	--from 'interrogate==$(INTERROGATE_VERSION)' interrogate

# Interrogate rounds its percentage to one decimal, so `--fail-under 100` alone
# passes a lone gap in a large repository; fail on any MISSED row as well.
interrogate: ## Enforce complete Python docstring coverage
	@report="$$($(INTERROGATE) $(INTERROGATE_FLAGS) $(INTERROGATE_TARGETS))"; \
	  status=$$?; \
	  printf '%s\n' "$$report"; \
	  test "$$status" -eq 0 || exit "$$status"; \
	  if printf '%s\n' "$$report" | grep -q '| *MISSED *|'; then \
	    printf '%s\n' 'interrogate: undocumented definitions remain; see the MISSED rows above' >&2; \
	    exit 1; \
	  fi

# The explicit development-speed names carry their own recipes rather than
# depending on `build` and `test`: those standard targets deliberately stay on
# the repository pin, so an alias would never select the fragment. They declare
# themselves phony here rather than in the file-wide list, so this opt-in
# feature owns its own declarations.
.PHONY: dev-build dev-test install-dev-fast

dev-build: ## Build the debug binary with the selected development backend
	$(DEV_FAST_CHECK)RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(DEV_FRAGMENT_RUSTFLAGS)" $(DEV_CARGO) build $(BUILD_JOBS) --bin $(APP)

dev-test: ## Run the tests with the selected development backend
	$(DEV_FAST_CHECK)RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(DEV_TEST_RUSTFLAGS)" $(DEV_CARGO) nextest run --config $(DEV_FAST_CONFIG) --profile $(NEXTEST_PROFILE) --all-targets --all-features $(BUILD_JOBS) -E '$(DEV_TEST_FILTER)'

install-dev-fast: ## Install pinned nightly components and the verified mold binary
	$(DEV_FAST_CHECK)rustup toolchain install $(DEV_FAST_TOOLCHAIN) --profile minimal --component rustfmt --component clippy --component rust-analyzer --component rustc-codegen-cranelift
ifeq ($(DEV_FAST_HOST_OS),Linux)
	scripts/install-mold.sh
else
	@echo 'mold is Linux-only; the platform linker remains selected'
endif

lint: interrogate lint-clippy lint-whitaker yamllint actionlint ## Run Clippy and the Whitaker Dylint suite with warnings denied

lint-clippy: ## Run rustdoc and Clippy with warnings denied
	RUSTDOCFLAGS="$(RUSTDOC_FLAGS)" RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(STANDARD_RUSTFLAGS)" $(CARGO) doc --workspace --no-deps
	RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(STANDARD_RUSTFLAGS)" $(CARGO) clippy $(CLIPPY_FLAGS)

# Whitaker runs under the toolchain its installer manages, not the repository's
# pin, so it takes none of the development standard (no parallel frontend, no
# `mold`, no backend). The literal `RUSTFLAGS` is the boundary: it displaces the
# `rustflags` tables and nothing else in the configuration reaches it. It also
# stays free of the project's documentation lints, which would fail the driver
# build. `RUSTFLAGS` is assigned to deny warnings.
lint-whitaker: ## Run the Whitaker Dylint suite with warnings denied
	RUSTFLAGS="-D warnings" $(WHITAKER) --all -- --all-targets --all-features

typecheck: ## Type-check all workspace targets and features
	RUSTFLAGS="$${RUSTFLAGS:+$$RUSTFLAGS }$(STANDARD_RUSTFLAGS)" $(CARGO) check --workspace --all-targets --all-features $(BUILD_JOBS)

fmt: ## Format Rust and Markdown sources
	$(CARGO) fmt --all
	$(MDTABLEFIX) --in-place $(MDTABLEFIX_SELECT) $(MDTABLEFIX_RULES)
	@unset FORCE_COLOR; $(MDLINT) --fix "**/*.md"

check-fmt: ## Verify formatting
	$(CARGO) fmt --all -- --check
	$(MDTABLEFIX) --check $(MDTABLEFIX_SELECT) $(MDTABLEFIX_RULES)

markdownlint: spelling ## Lint Markdown files and enforce spelling
	find . -type f -name '*.md' -not -path './target/*' -not -path './.verus/*' \
		-not -path './.uv-cache/*' -not -path './.uv-tools/*' -print0 | \
		xargs -0 $(MDLINT)

spelling: ## Enforce en-GB-oxendict spelling
	$(TYPOS_CONFIG_BUILDER) gate --repository .

# `--locked` and `--config` are cargo-deny's global options and must precede
# the `check` subcommand. The advisory database is fetched on every run, so CI
# does not cache it: a stale database would be a silent gap in the gate rather
# than a speed-up.
deny: ## Check advisories, licences, and duplicate crates
	$(CARGO) deny --locked --config deny.toml check advisories bans licenses

audit-unpinned: ## List every unpinned source declaration with its justification
	@set -eu; \
	printf '%s\n' '== Explicit Integrity::unpinned declarations (with justification) =='; \
	rg -n -U --type rust --glob '!**/target/**' \
		'Integrity::unpinned\s*\((?:[^()"]|"(?:[^"\\]|\\.)*")*\)|Integrity::Unpinned\s*\{(?:[^}{"]|"(?:[^"\\]|\\.)*")*\}' \
		chutoro-bench-datasets/src chutoro-bench-datasets/tests 2>/dev/null || \
		printf '%s\n' '(none)'; \
	printf '%s\n' '' '== Sources that inherit the unpinned default from a constructor =='; \
	rg -n --type rust --glob '!**/target/**' \
		'SourceSpec::(primary|with_role)\b' \
		chutoro-bench-datasets/src chutoro-bench-datasets/tests 2>/dev/null || \
		printf '%s\n' '(none)'; \
	printf '%s\n' '' 'Both lists above are unpinned sources. Every entry that is not a test' \
		'must declare Integrity::pinned or record why it is accepted unpinned.'

nixie: ## Validate Mermaid diagrams
	find . -type f -name '*.md' -not -path './target/*' -not -path './.verus/*' \
		-not -path './.uv-cache/*' -not -path './.uv-tools/*' -print0 | \
		xargs -0 $(NIXIE) --no-sandbox

install-kani: ## Install the pinned Kani verifier
	@$(PROVER_TOOLS) kani install $(KANI_INSTALL_FLAGS) || \
		{ status=$$?; printf 'install-kani failed (exit %s)\n' "$$status" >&2; exit "$$status"; }

install-verus: ## Install the pinned Verus verifier
	@$(PROVER_TOOLS) verus install $(VERUS_INSTALL_FLAGS) || \
		{ status=$$?; printf 'install-verus failed (exit %s)\n' "$$status" >&2; exit "$$status"; }

kani-check: ## Check the installed Kani verifier against its pin
	@$(PROVER_TOOLS) kani check-version --kani-command "$(CARGO) kani" || \
		{ status=$$?; printf 'kani-check failed (exit %s)\n' "$$status" >&2; exit "$$status"; }


verus: ## Run Verus proofs for edge harvest primitives
	@$(PROVER_TOOLS) verus run $(VERUS_PROOF_ARGS) || \
		{ status=$$?; printf 'verus proofs failed (exit %s)\n' "$$status" >&2; exit "$$status"; }

bench: ## Run Criterion benchmarks
	$(CARGO) bench -p chutoro-benches

# GUNGRAUN_ARGS selects the baseline, for example
# `GUNGRAUN_ARGS=--save-baseline=main`, then `GUNGRAUN_ARGS=--baseline=main`.
.PHONY: bench-instructions
bench-instructions: ## Count instructions under Valgrind (needs gungraun-runner)
	$(CARGO) bench --locked -p chutoro-benches --features instruction-counts \
		--bench instruction_counts -- $(GUNGRAUN_ARGS)

# The telemetry branch is generated by .github/workflows/ci-telemetry.yml. The
# extraction target is under `target/`, so the archive never enters the working
# tree and no generated file is ever staged by accident.
ci-telemetry-series: ## Summarize the published runner-placement series
	@rm -rf "$(CI_TELEMETRY_SERIES_DIR)"
	@mkdir -p "$(CI_TELEMETRY_SERIES_DIR)"
	git fetch origin "ci-telemetry:$(CI_TELEMETRY_REF)" || \
		{ printf 'ci-telemetry-series: origin has no ci-telemetry branch\n' >&2; exit 1; }
	git archive "$(CI_TELEMETRY_REF)" | tar -x -C "$(CI_TELEMETRY_SERIES_DIR)"
	$(CARGO) run --locked -q -p chutoro-test-support --bin ci_telemetry -- \
		series --dir "$(CI_TELEMETRY_SERIES_DIR)" --window "$(CI_TELEMETRY_WINDOW)"

.PHONY: package-crates install-lading publish-crates test-release-scripts publish-check

# Cargo resolves workspace dependencies from the packages built here rather than from
# crates.io, so this works whether or not the workspace version is published.
package-crates: ## Package and verify every published crate from a clean checkout
	RUSTFLAGS="$(RELEASE_RUSTFLAGS)" $(CARGO) package --locked $(addprefix -p ,$(PUBLISHED_CRATES))

install-lading: ## Install the locked release tool without running it
	$(UV_ENV) $(UV) sync --python 3.14 --project tools/lading --locked

# Use after testing the release commit and obtaining a short-lived token.
# `--no-sync` keeps uv from syncing lading's environment.
# Cargo can fetch dependencies and run build scripts while the token is
# present. An upload without the candidate digests is refused before Lading
# starts.
#
# The tagged workflow publishes the checkout it just verified, so the default
# refuses a dirty tree. A local bootstrap rewrites lading.toml to select one
# crate; it passes `LADING_DIRTY_FLAG=--no-forbid-dirty` only after proving
# that file is the sole tracked change and that every archive matches the
# retained candidate.
WORKSPACE_ROOT ?= .
LADING_DIRTY_FLAG ?= --forbid-dirty
publish-crates: ## Publish the digest-checked workspace to crates.io
	$(if $(strip $(EXPECTED_DIGESTS)),,$(error publish-crates needs EXPECTED_DIGESTS, the candidate's archive digests))
	RUSTFLAGS="$(RELEASE_RUSTFLAGS)" $(LADING_INSTALLED) publish --workspace-root "$(WORKSPACE_ROOT)" --live $(LADING_DIRTY_FLAG) --skip-preflight --expect-digests "$(EXPECTED_DIGESTS)"

# Python 3.14 matches the release workflow. Doctests run too, so each module's
# examples stay true.
test-release-scripts: ## Test the scripts that authorize and verify a release
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/release:scripts/release/tests \
		$(UV) run --no-project --python 3.14 --with 'pytest>=8' --with 'hypothesis>=6' \
		pytest -q -p no:cacheprovider --doctest-modules scripts/release

# Resolves workspace dependencies from crates.io, as a release does, so it needs a
# workspace version that is not published yet. See docs/releasing-crates.md.
publish-check: ## Rehearse the release with lading, without uploading anything
	RUSTFLAGS="$(RELEASE_RUSTFLAGS)" $(LADING) publish --workspace-root .$(if $(strip $(EXPECTED_DIGESTS)), --expect-digests "$(EXPECTED_DIGESTS)")

# `--doctest-modules` is what makes the documented examples load-bearing.
# The support modules carry their examples as doctests, but nothing ran
# them, so `_fraction_nanoseconds` had shipped an example that does not
# produce what it claims. An example nobody executes is a comment that
# looks like evidence.
#
# `-rs` names every skip and its reason. These contracts skip when a
# prerequisite is absent, so a bare count cannot tell a provisioned host from
# an unprovisioned one, and a CI log with only "N skipped" cannot show which
# contracts actually ran.
# The suite runs under pytest-xdist (`-n auto`). `--dist loadfile` keeps each
# module on one worker, so module-scoped fixtures and the real-Cargo contracts
# are not shared across workers.
test-workflow-contracts: ## Validate the CI workflow contracts
	$(CV005_CONTRACTS) check --repository .
	uv run --with 'pytest>=8' --with 'pytest-xdist>=3' --with 'pyyaml>=6' \
		--with 'pathspec>=0.12' --with 'hypothesis>=6' pytest tests/workflow_contracts \
		--doctest-modules -q -rs -n auto --dist loadfile

# Installs and uses the declared minimum Rust version, not the pinned nightly.
test-msrv: ## Check the published crates on the minimum Rust version
	./scripts/check-msrv.sh

# The two regressions are the runtime scheduling evidence for the insertion
# critical section. A filter that matches nothing passes by default, so
# `--no-tests=fail` keeps a rename from silently retiring that evidence.
# Each regression runs in its own invocation: one filter cannot vouch for a
# name the other still selects. Default features are deliberate: the
# regressions are feature-independent, and this target must not depend on the
# coverage action's feature set.
test-scheduling-contract: ## Run the HNSW critical-section scheduling regressions
	$(CARGO) nextest run -p chutoro-core --lib --profile $(NEXTEST_PROFILE) \
		-E 'test(=hnsw::cpu::trim_tests::insertion_path::insertion_trim_scoring_runs_on_the_insert_mutex_holder)' \
		--no-tests=fail
	$(CARGO) nextest run -p chutoro-core --lib --profile $(NEXTEST_PROFILE) \
		-E 'test(=hnsw::cpu::trim_tests::direct_trim_scoring_stays_on_the_calling_worker)' \
		--no-tests=fail

# `grep` prefixes each match with the file it came from once more than one
# file is named, and `$(MAKEFILE_LIST)` is always at least two files now that
# the Kani wiring is an included fragment. `-h` suppresses that prefix, so the
# columns stay target-and-description whatever the include list grows to.
help: ## Show available targets
	@grep -hE '^[a-zA-Z_-]+:.*?##' $(MAKEFILE_LIST) | \
	awk -F'##' 'BEGIN { printf "Available targets:\n" } { split($$1, name, ":"); printf "  %-20s %s\n", name[1], $$2 }'

YAMLLINT ?= yamllint
ACTIONLINT ?= actionlint

.PHONY: yamllint actionlint

# yamllint reads `.yamllint.yml`, which extends `.yamllint-estate.yml`, and
# resolves that path against the current directory, so run it from the root.
yamllint: SHELL := bash
yamllint: .SHELLFLAGS := -eo pipefail -c
yamllint: ## Lint every tracked YAML file strictly
	git ls-files -z '*.yml' '*.yaml' | xargs -0 -r $(YAMLLINT) --strict --

actionlint: ## Lint the GitHub Actions workflows (and their shell scripts when ShellCheck is on PATH)
	$(ACTIONLINT)
