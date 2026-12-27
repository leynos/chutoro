# Releasing the Chutoro crates

One version covers the five crates in [lading.toml](../lading.toml). Publish
core before the dense and text providers, then the `chutoro` facade, which
re-exports them, then the CLI. The test support crate, benchmarks, dataset
tools, and compile-contract tests stay in the repository.
[ADR 0014](adrs/adr-0014-trusted-workspace-publishing.md) records why
packaging, publication, verification, and the announcement are separate jobs.

## The candidate contract

`lading.toml`'s `publish.order` is the one allowlist. On every run the release
driver checks it against three other facts:

- the workspace's publishable members, so a missing or extra crate stops the
  run;
- the dependency order, so no crate is published before a sibling it requires;
- `target/package`, which must hold exactly the archives for that version and
  no others.

The driver also opens each packaged `Cargo.toml`. Cargo has resolved workspace
inheritance and removed path dependencies there, so the check refuses a
dependency on a private crate, a sibling at another version, an unresolved
path, or an archive whose licence, description, declared README, or build input
is missing. `chutoro-core` must ship `docs/session-refresh-example.md`, which
its build script reads.

`make package-crates` builds all five archives together, so Cargo can resolve
their workspace dependencies locally. `make publish-check` rehearses them with
the pinned lading tool. The recording step writes a version- and SHA-bound
`candidate.json` beside copies of the five archives, and `digests` renders the
same record for lading's `--expect-digests`. The rehearsal writes its report
and digest file into that directory too, so the `release-candidate` artefact
carries the archives, the inventory, the digests, and lading's outcome. Every
later job downloads it and refuses a record for another commit or tag. It also
refuses a version or tag that carries `+` build metadata.

`make test-workflow-contracts` holds the workflow boundaries, and
`make test-release-scripts` covers the candidate, registry, and consumer
modules. `make test-release-scripts` is part of the blocking `build-test` job.

## Rehearse on a pull request

`release-dry-run.yml` runs the read-only `release-package.yml` for every pull
request. It packages the workspace, records the candidate for the tested merge
commit (GitHub's `github.sha` for a pull request), surveys crates.io, and—when
the version is not yet published—runs lading's dry-run rehearsal. The rehearsal
is skipped when the workspace still carries an already published version, which
is most pull requests, because Cargo would resolve the sibling crate to that
older release. `make package-crates` still runs in that case.

A green rehearsal qualifies the machinery at that merge commit. It does not
publish anything and does not prove that a reader can install the release.
Record the run link for the proposed release in the pull request; the tag run
records its own candidate at the tagged commit, because Cargo writes that
commit into every archive.

### The consumer against the packaged candidate

On every run, rehearsal or not, `release-package.yml` also runs
`consumer-smoke.sh <version> <candidate-directory>`. The script materializes
the consumer as it does for a published release, unpacks the core, provider,
and facade archives that the candidate retains, and points Cargo at them with
`--config` patches, refusing an archive that does not unpack to its own crate
and version directory. It then builds and runs every complete README and
users'-guide Rust example. The consumer manifest itself still holds no path or
patch entry. Materialization refuses an example that names a crate the manifest
does not declare, and `make test-release-scripts` checks the same rule on every
pull request without building anything.

This check needs nothing published, so an example that cannot build fails
before the upload. It does not install the CLI, replay the text runs, or check
the minimum Rust version; those wait for the registry release. Dependencies
outside the workspace resolve from crates.io, without this repository's
lockfile.

## The two packaging checks

`make package-crates` and `make publish-check` package the same five crates,
but they answer different questions:

| Target                | Sibling crates come from   | Needs an unpublished version |
| --------------------- | -------------------------- | ---------------------------- |
| `make package-crates` | The packages just built    | No                           |
| `make publish-check`  | crates.io, as in a release | Yes                          |

`make package-crates` runs `cargo package --locked` for all five crates
together and verifies each from its own package. It catches a file left out of
a package and code that only builds inside the repository, and is meaningful on
any commit.

`make publish-check` runs `lading publish` as a dry run. While the workspace
version is still a published one, Cargo resolves a sibling to that older
release, so the rehearsal belongs after the version bump. Then the siblings are
not on crates.io yet, and lading may report the providers, the facade, and the
CLI as `unverified`, meaning it downgraded Cargo's failure to a warning and
built no archive for them. `check-rehearsal` accepts that only for a crate
after the first: `chutoro-core` must verify, or match an existing release. Only
`make package-crates` shows that the dependent crates build before core is
published.

### lading's pre-flight

`make publish-check` first runs lading's pre-flight: a workspace check and the
unit tests (`lading.toml` sets `unit_tests_only`). When the suite has already
passed on the same commit, skip it:

```sh
LADING_SKIP_PREFLIGHT=1 make publish-check
```

The pull-request rehearsal sets the same variable in `release-package.yml`, and
`make publish-crates`, which the tag run uses, passes `--skip-preflight`.

One hazard is known. The pre-flight runs the tests with plain `cargo test`,
where tests share a process, whereas this repository's suite runs under
nextest, which gives each test its own. Tests that install process-wide state
can then collide and fail the pre-flight although the suite passes.
[pgtestkit issue 563](https://github.com/leynos/pg-embed-setup-unpriv/issues/563),
still open when this was written, records that failure there.

## Prepare a release candidate

1. Set the release version with the pinned lading:

   ```sh
   uv run --python 3.14 --project tools/lading --locked \
     lading bump "${release_version:?set the version to release}" --workspace-root .
   ```

   lading rewrites `[workspace.package] version` and the internal dependency
   requirements in the member manifests, and refreshes the tracked `Cargo.lock`
   files. It changes no documentation here, so update the release notes and the
   documented install commands by hand.
2. Run `make check-fmt`, `make lint`, `make test`, `make test-doc`,
   `make markdownlint`, and `make nixie`.
3. Merge the reviewed release pull request and record the landing commit.
4. Confirm the rehearsal and every required check passed on the pull
   request's final head; the tag run records its own candidate.

## Configure publishing once

Verify, for **each** of the five crate names:

- the name is registered to the expected owner, and no other account owns it;
- the maintainer can publish it;
- whether the registry offers Trusted Publishing for it yet.

[crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing)
requires an existing crate. A crate that has never been published needs one
token-based upload first; see
[Bootstrap the first publication](#bootstrap-the-first-publication). After that
upload, register a Trusted Publisher for the crate with owner `leynos`,
repository `chutoro`, workflow `release.yml`, and environment `crates-io`.
Those four values are the whole scope: a different workflow file or environment
cannot exchange an OIDC token for that crate.

The first upload of a crate name cannot use Trusted Publishing: the crates.io
documentation says that "initial publish requires an API token" (read on
2026-12-24). Check [that page](https://crates.io/docs/trusted-publishing) again
before relying on the rule, since it may be relaxed.

Create the GitHub environment named `crates-io`, with a required reviewer and a
deployment rule for version tags, **before pushing the first tag**: GitHub
creates a missing environment without any protection. Once a crate has its
Trusted Publisher, its settings on crates.io can optionally require Trusted
Publishing for new versions, which disables publishing that crate with an API
token. Set the repository Actions variable `CRATES_IO_RELEASE_ENABLED` to
`true` only when the environment is ready; the `require-main` job refuses to
open the environment without it. The tagged workflow has no API-token fallback:
if a crate is not registered for Trusted Publishing, the OIDC exchange fails
rather than silently using a secret.

## Bootstrap the first publication

This section covers a workspace of which nothing is published yet. When a later
release adds a crate name, follow
[Introduce a new crate name](#introduce-a-new-crate-name) instead.

Build the candidate from the exact commit that will be tagged, from a clean
standalone clone with a `.git` directory:

```sh
set -e
git fetch origin main
release_commit=$(git rev-parse HEAD)
git merge-base --is-ancestor "$release_commit" origin/main
make install-lading
make package-crates
candidate_dir=$(mktemp -d)
version=$(uv run --no-project --python 3.14 python -c \
  'import tomllib; print(tomllib.load(open("Cargo.toml", "rb"))["workspace"]["package"]["version"])')
release_tag="v$version"
uv run --no-project --python 3.14 scripts/release/release_workspace_cli.py record \
  --candidate "$candidate_dir/candidate.json" --package-directory target/package \
  --workspace-root . --commit "$release_commit" --tag "$release_tag"
```

Then publish exactly one crate at a time, in order. The bootstrap command
verifies the retained archives, the workspace, and the record against the named
commit and tag, surveys crates.io, refuses to select anything but the next
absent crate, writes a temporary lading configuration for that crate, proves
that `lading.toml` is the only tracked change, runs the same digest-checked
uploader the tag workflow uses, and downloads the published archive to compare
its digest.

```sh
for crate in chutoro-core chutoro-providers-dense chutoro-providers-text chutoro chutoro-cli; do
  CARGO_REGISTRY_TOKEN="$SCOPED_TOKEN" \
    uv run --no-project --python 3.14 scripts/release/release_workspace_cli.py bootstrap \
    --candidate "$candidate_dir/candidate.json" \
    --package-directory "$candidate_dir" \
    --workspace-root . \
    --commit "$release_commit" \
    --tag "$release_tag" \
    --crate "$crate" \
    --config "$candidate_dir/lading.bootstrap.toml" \
    --digests "$candidate_dir/expected-digests" \
    --upload
done
```

Use a crates.io token scoped to the five crate names with only `publish-new`
for this first bootstrap, set to expire. Do not pass it on a command line,
write it to a file, or add it to GitHub. It reaches only `make publish-crates`
through `CARGO_REGISTRY_TOKEN`; lading redacts credential values from its
diagnostics. Revoke the token when the five crates exist, then register the
Trusted Publishers above.

If a bootstrap run stops partway, rerun the loop. An earlier crate reported as
already published with identical bytes is a verified no-op, and lading skips a
version whose archive digest matches. A mismatch, a yank, or an unexpected name
stops the loop and requires a new version.

A SIGTERM, SIGKILL, or power loss after `upload` replaces `lading.toml` may
bypass its `finally` block: the default SIGTERM handler terminates the
interpreter without unwinding, so the restore does not run. Restore the
committed file with `git checkout -- lading.toml` before rerunning the loop;
the clean-tree check then passes and no crate is published twice.

## Introduce a new crate name

A release that adds a crate, as `0.1.0-alpha2` adds `chutoro`, needs one
token-based upload of that name before its tag is pushed. The bootstrap command
refuses to skip an absent earlier crate, so the upload includes every crate up
to and including the new one in `publish.order`: core, the dense provider, the
text provider, then `chutoro`. The new crate need not wait for the crates after
it, such as `chutoro-cli`, on which it does not depend.

1. From the merged release commit, build and record the candidate as in
   [Bootstrap the first publication](#bootstrap-the-first-publication). First
   set `export RUSTUP_TOOLCHAIN=1.100.1`, the compiler the release workflow
   names, and keep it for the upload. The tag run accepts these uploads only if
   it packages the same bytes.
2. Create a short-lived crates.io token scoped to the crates to be uploaded,
   with `publish-update` for those that exist and `publish-new` for the new one.
3. Run the bootstrap loop over those crates only, replacing its first line:

   ```sh
   for crate in chutoro-core chutoro-providers-dense \
     chutoro-providers-text chutoro; do
   ```

4. Revoke the token, and register the new crate's Trusted Publisher, as in
   [Configure publishing once](#configure-publishing-once).
5. [Push the tag](#publish-a-tagged-release). The workflow verifies that the
   crates already published hold the candidate's bytes, leaves them as they
   are, and publishes the rest through Trusted Publishing.

A crate whose crates.io settings require Trusted Publishing refuses a token
upload. Clear that setting on each existing crate for the bootstrap, and
restore it afterwards. If the tag run reports a conflict for an uploaded crate,
its bytes differ; the version cannot be reused, so release a new one.

## Publish a tagged release

Use the reviewed landing commit and its manifest version when creating the
annotated tag. Confirm the commit is on `main` before pushing it.

```sh
git fetch origin main
release_pr=123 # Substitute the number of the merged release PR.
release_commit=$(gh pr view "$release_pr" --json mergeCommit --jq .mergeCommit.oid)
git merge-base --is-ancestor "$release_commit" origin/main &&
  version=$(git show "$release_commit:Cargo.toml" |
    uv run --no-project --python 3.14 python -c \
      'import sys, tomllib; print(tomllib.loads(sys.stdin.read())["workspace"]["package"]["version"])') &&
  release_tag="v$version" &&
  git tag -a "$release_tag" -m "Chutoro $release_tag" "$release_commit" &&
  git push origin "$release_tag"
```

`release.yml` then runs these jobs in order:

1. `package` records the candidate for the tag, builds the documented examples
   [against it](#the-consumer-against-the-packaged-candidate), and retains it.
2. `require-main` proves the tag resolves to `GITHUB_SHA`, the commit is an
   ancestor of `origin/main`, and releases are enabled.
3. `prepare-crates-io` holds only `contents: read`. It downloads the
   candidate, repackages it, proves byte identity, downloads and verifies every
   crate the registry already serves, writes the expected digests, and installs
   lading. It retains the verified archives and the installed tool as the
   `release-prep` artefact. This job runs build scripts and dependency
   installation, so it must not hold `id-token: write`.
4. `publish-crates-io` is the protected `crates-io` environment job. It
   restores the prepared release, checks the prepared archives against the
   candidate record without rebuilding, exchanges its GitHub identity for a
   short-lived token, and publishes in the configured order. A resumed release
   therefore accepts an existing version only when the archive itself hashes to
   the candidate, not merely when the index says so.
5. `verify-crates-io` downloads all five published archives and compares
   their SHA-256 digests, builds every complete README and users'-guide Rust
   example against the registry crates, installs the exact CLI version, replays
   the documented text-cluster commands, and repeats the build and the install
   on the
   [declared minimum Rust version](#the-consumer-on-the-minimum-rust-version).
   It retains `consumer-evidence.txt` and holds no credential.
6. `github-release` creates the release last, attaches the five archives and
   `SHA256SUMS`, and marks a hyphenated version as a prerelease.

A packaging pass does not replace the required checks. The publish job skips
lading's compilation-heavy pre-flight because the commit reached `main` through
them, and it reproduces the candidate before the token exists.

### The consumer on the minimum Rust version

A published crate can build on the release compiler and still fail for a reader
on the minimum one, because a consumer resolves its own dependency versions
without this repository's lockfile. `consumer-smoke.sh` therefore reads
`rust-version` from `[workspace.package]`, installs that toolchain, and records
three outcomes, each `passed` or `FAILED`:

- every documented Rust example, checked under resolver 3, which prefers
  dependency versions that declare support for the minimum;
- the same examples under resolver 2, which takes the newest compatible
  versions whatever they declare, so that resolver 3 cannot hide a failure that
  a resolver-2 project would meet;
- `cargo install --locked` of the exact CLI version.

Any failure fails the script, so the release is not announced. The crates are
already uploaded by then: the remedy is a new version.

## Resume a partial publication

Rerun the same tag. The survey accepts a published version only when its bytes
match the candidate; an absent crate resumes publication. Lading's
`--expect-digests` skips a version whose archive matches and stops on one that
differs. A yanked version, a digest mismatch, an unexpected inventory, or a
commit that is not the tagged one refuses the run and requires a new version. A
completed release reports `skip` and asks for no credential.

## Post-publication checks

The release is announced only after all of these succeed:

- `release_workspace_cli.py verify` reports a matching digest for every
  archive;
- `consumer-smoke.sh` reports every documented Rust example ran, both providers,
  core, and the facade each resolved exactly once from crates.io, the CLI
  installed at the exact version, every documented text run matched its
  published output, and every check on the minimum Rust version passed;
- the `consumer-evidence` artefact is attached to the workflow run;
- the GitHub release lists the five `.crate` files and `SHA256SUMS`, marked as
  a prerelease.

Keep the publication run, the rehearsal run on the release commit, and the
consumer-evidence artefact link on the release issue. A green rehearsal
qualifies the machinery; the published-consumer evidence is what completes
roadmap 8.2.1. This repository's release tooling lands before the first tag, so
that evidence is necessarily recorded after the maintainer publishes.

## Weekly fresh-consumer check

A release that passed on the day can stop building later, when a dependency
publishes a newer version. `fresh-consumer.yml` runs weekly and on
`workflow_dispatch`, and is not a required check. It asks crates.io for the
newest unyanked version of the crates in `lading.toml`, then runs that
version's own `consumer-smoke.sh` from its `v<version>` tag, so the examples
and the minimum Rust version are the ones the release documented.

While no crate has a published version, the survey reports a
`Fresh consumer skipped` notice and the run succeeds. A registry that cannot be
read is a failure, never a skip. A failed scheduled run raises an issue, as the
other scheduled workflows do. A newest version without its tag, or held by only
some of the crates, also fails the run.

## Negative coverage

The workflow contracts include the failure cases that would otherwise be found
by a broken release: a tag that names another version, a tag that names another
commit, a commit that is not on `main`, a missing or extra archive, an
allowlist that drifts from the workspace, a packaged dependency on a private
crate or another version, a published digest mismatch, and a partial
publication that resumes at the next crate.
