# Releasing the Chutoro crates

One version covers the four crates in [lading.toml](../lading.toml). Publish
core before the dense and text providers, then publish the CLI. The test
support crate, benchmarks, dataset tools, and compile-contract tests stay in
the repository.

## Prepare a release candidate

1. Set the release version in the workspace manifest, each published crate,
   and their versioned workspace dependency requirements. Refresh `Cargo.lock`
   and update the release notes.
2. Run `make check-fmt`, `make lint`, `make test`, and `make test-doc`. Commit
   the result and run the packaging checks from a clean standalone clone with a
   `.git` directory. Lading's staging copy retains that directory so Cargo
   selects the same tracked files and records the same source commit. The
   staging copy omits build output and tool caches.
3. Run `make package-crates` and `make publish-check`. The first builds the
   archives together so Cargo can resolve their workspace dependencies locally.
   The second uses the pinned lading tool to rehearse publishing to crates.io.
   On a new version, lading can report a dependent crate as unverified until
   the registry can serve its prerequisite. The PR workflow checks that the
   package build succeeded and lading reported an outcome for every crate.
4. Merge the reviewed release PR. Record its landing commit for the release.

`make publish-check` normally checks the workspace and runs its unit tests. Use
`LADING_SKIP_PREFLIGHT=1` only if the same commit already passed those checks.
To update the lading pin, edit
[its project manifest](../tools/lading/pyproject.toml), run
`uv lock --project tools/lading`, and commit both files.

## Configure publishing

Set up a GitHub environment named `crates-io` with a required reviewer and a
deployment rule for version tags. GitHub can create a missing environment
without protection. Once the environment is set up, set the repository Actions
variable `CRATES_IO_RELEASE_ENABLED` to `true` to permit the release workflow
to proceed past its configuration check.

[crates.io Trusted Publishing](https://crates.io/docs/trusted-publishing)
requires an initial token-based upload for a crate that has never been
published. For the first release, an owner uses an expiring crates.io API token
from a clean standalone clone of the reviewed release commit. Keep the token
out of GitHub and run the same digest-checked lading publication used by CI.

```sh
set -e
git fetch origin main
release_commit=$(git rev-parse HEAD)
git merge-base --is-ancestor "$release_commit" origin/main
make install-lading
make package-crates
candidate_dir=$(mktemp -d)
release_tag=v0.1.0-beta1
uv run --no-project --python 3.14 scripts/release/release_workspace_cli.py record \
  --candidate "$candidate_dir/candidate.json" --package-directory target/package \
  --commit "$release_commit" --tag "$release_tag"
uv run --no-project --python 3.14 scripts/release/release_workspace_cli.py digests \
  --candidate "$candidate_dir/candidate.json" --output "$candidate_dir/expected-digests"
make publish-crates EXPECTED_DIGESTS="$candidate_dir/expected-digests"
```

Set `CARGO_REGISTRY_TOKEN` only for the final command. Revoke it after
bootstrap and register a Trusted Publisher for each crate using owner `leynos`,
repository `chutoro`, workflow `release.yml`, and environment `crates-io`.

## Publish a tagged release

Use the reviewed release commit and its manifest version when creating the
annotated tag. Confirm the commit is on `main` before pushing it.

```sh
git fetch origin main
release_pr=123 # Substitute the number of the merged release PR.
release_commit=$(gh pr view "$release_pr" --json mergeCommit --jq .mergeCommit.oid)
release_tag=v0.1.0-beta1
git merge-base --is-ancestor "$release_commit" origin/main &&
  git tag -a "$release_tag" -m "Chutoro $release_tag" "$release_commit" &&
  git push origin "$release_tag"
```

The workflow builds a candidate, checks the commit and tag, and surveys
crates.io. If publication is needed, approve the environment deployment. The
job reproduces the candidate archives before exchanging its identity for a
short-lived token. After publication, it downloads each archive and checks its
SHA-256 digest, builds a core consumer at the declared minimum Rust version,
and builds and runs the verified CLI archive on the release toolchain. The
GitHub release comes last and includes the crate archives and a `SHA256SUMS`
file.

If a run fails, rerun it at the same tag. The workflow can resume after a
partial upload and skip crates whose published bytes match the candidate. A
yanked version or a digest mismatch requires a new version. Review the
[release ADR](adrs/adr-0012-trusted-workspace-publishing.md) for the upload
boundary and recovery guarantees.
