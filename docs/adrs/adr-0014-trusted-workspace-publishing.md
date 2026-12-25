# Architectural decision record (ADR) 0014: Trusted workspace publishing

## Status

Accepted (2026-12-24): publish the workspace from version tags through Trusted
Publishing, with packaging, publication, verification, and the announcement as
separate jobs. The first publication, its registry bootstrap, and the
published-consumer evidence are still outstanding.

## Date

2026-12-02.

## Context and problem statement

The first Chutoro release publishes four related crates at one version. An
upload is irreversible, but Cargo processes a workspace one crate at a time. A
failure part-way through must leave enough evidence to resume and verify the
release. crates.io cannot exchange an OIDC token for a crate that has never
been published, so the first upload needs a different, tightly scoped route.

## Decision drivers

- Rehearse packaging on pull requests with read-only permissions.
- Bind release archives to the reviewed commit and version.
- Use short-lived publishing credentials after the first upload.
- Verify the bytes on crates.io and exercise the documented consumer workflow
  before announcing the release.
- Recover from a partial publication without republishing a different version.

## Options considered

A manual `cargo publish --workspace` needs less automation, but leaves archive
identification, registry verification, and partial-release recovery to the
operator. Importing Wireframe's release infrastructure gives Chutoro a tested
package and publish sequence that already distinguishes rehearsals from tag
runs. Uploading a retained archive directly through the Cargo registry publish
protocol would remove Cargo's repackaging step, but would require this
repository to reproduce Cargo's normalized manifest metadata; proving byte
identity with the pinned uploader is smaller and testable.

## Decision outcome

Adapt Wireframe's packaging, publication, and verification workflows at
[commit 20c5d49](https://github.com/leynos/wireframe/tree/20c5d4914f82bd8579075462a4b7ef0386479609).
The [release scripts](../../scripts/release/README.md) own candidate
recording, inventory checks, registry observation, byte verification, and the
consumer smoke. The workflow contracts enforce the publish order, version
alignment, permissions, and tag identity. The
[release guide](../releasing-crates.md) owns the operator procedure and
first-release bootstrap.

The candidate contract treats `lading.toml`'s `publish.order` as the one
allowlist. Recording a candidate compares that order with the workspace's
publishable members, the dependency order, and the archives Cargo produced. It
also reads each packaged manifest, where Cargo has resolved workspace
inheritance and removed path dependencies, and refuses a dependency on a
private crate, a sibling at another version, an unresolved path, or a missing
build input. The publishing job repeats both checks on its own reproduction
before the token exists.

The tag workflow requires the tag to resolve to `GITHUB_SHA` and the commit to
be on `main`. A preparation job without `id-token: write` reproduces the
recorded candidate, reconciles the registry, writes the digests, and installs
lading, then retains the verified archives and the installed tool. The protected
`crates-io` job restores that artefact, checks the prepared archives against
the record, and only then exchanges its identity for a token. Build scripts and
dependency installation therefore run outside the job that can request the
publishing identity; the pinned setup actions and Cargo's own packaging during
publication remain inside the environment's approval boundary. Lading checks
each staged archive before invoking Cargo and also checks the archive Cargo
produced during the actual upload. The latter check can detect a mismatch only
after the upload. Cargo can run build scripts while the scoped token is present.

The registry survey distinguishes missing crates from identical existing bytes
and rejects conflicting or yanked versions during tagged releases. A partial
publication resumes at the first absent crate; lading skips a version whose
archive matches. The GitHub release depends on registry verification and the
published-consumer checks, including for a release whose crates were already
uploaded from the same commit.

A crate's first version is published through
`release_workspace_cli.py bootstrap`. It verifies the record against the named
commit and tag, selects the next absent crate, refuses anything but the next
one, writes a one-crate lading configuration, proves that file is the only
tracked change, and drives the same digest-checked uploader. There is no
permanent token path in the tagged workflow: the bootstrap is a documented,
one-time operator action with a token scoped to the four crate names and
revoked afterwards. Diagnostics never receive the token; lading redacts
credential values.

The verification job downloads every published archive and compares its SHA-256
digest. It then builds every complete README and users'-guide Rust example in a
consumer outside the checkout, installs the exact CLI from crates.io, replays
the documented text-cluster commands, and asserts that core and both providers
resolve exactly once from the registry with no path or patch. Its evidence is
retained as an artefact before the release is announced.

## Amendments

- 2026-12-25: The minimum Rust version checks, which the consumer smoke test
  runs on the floor declared in `[workspace.package]`, are made after the
  crates are published, not before. The decision above is unchanged, and the
  floor checks stay in the `verify-crates-io` job, which the GitHub release
  waits for. The consumer resolves its dependencies from crates.io without this
  repository's lockfile, so the result depends on the newest compatible
  releases in the registry. The consumer also pins the chutoro crates from the
  registry, so it cannot be built before they exist. A floor failure is
  therefore found only after the upload, which cannot be withdrawn. The
  announcement is withheld, and the remedy is a new version, not a republish.
  The weekly `fresh-consumer.yml` check repeats the floor checks on the newest
  published release, so a later dependency release that needs a newer compiler
  than the floor surfaces there. The [release guide](../releasing-crates.md)
  owns the operator procedure.
- 2026-12-25: The documented Rust examples are now also built and run before
  publication, against the packaged candidate, by a `consumer-smoke.sh` step in
  `release-package.yml`. It redirects the linked libraries to their unpacked
  archives with Cargo's `--config` patches, and leaves the consumer manifest
  unchanged. This replaces the previous amendment's statement that the consumer
  cannot be built before the crates exist; the decision to make the minimum
  Rust version checks after publication stands. The change follows the
  `0.1.0-alpha1` release run, where an example naming an undeclared crate
  failed only after the upload.
- 2026-12-25: A fifth crate, the `chutoro` facade, joins the publication at
  0.1.0-alpha2. It only re-exports `chutoro-core` and, behind features, the two
  providers, so it follows the providers in `publish.order`. It is a new crate
  name, so its first version needs the token-based bootstrap described above,
  run after the crates before it in that order exist at that version. The
  consumer links the facade beside core and the providers, so the candidate run
  patches it too, and the registry assertion covers the facade as well as core
  and both providers: each must resolve exactly once. References above to four
  crates describe the first release.
