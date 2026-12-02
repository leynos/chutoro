# Architectural decision record (ADR) 0012: Trusted workspace publishing

## Status

Proposed. The first publication still requires registry setup and an initial
token-based upload.

## Date

2026-12-02.

## Context and problem statement

The first Chutoro release publishes four related crates at one version. An
upload is irreversible, but Cargo processes a workspace one crate at a time. A
failure part-way through must leave enough evidence to resume and verify the
release.

## Decision drivers

- Rehearse packaging on pull requests with read-only permissions.
- Bind release archives to the reviewed commit and version.
- Use short-lived publishing credentials after the first upload.
- Verify the bytes on crates.io before announcing the release.

## Options considered

A manual `cargo publish --workspace` needs less automation, but leaves archive
identification, registry verification, and partial-release recovery to the
operator. Importing Wireframe's release infrastructure gives Chutoro a tested
package and publish sequence that already distinguishes rehearsals from tag
runs.

## Decision outcome

Adapt Wireframe's packaging, publication, and verification workflows at
[commit 20c5d49](https://github.com/leynos/wireframe/tree/20c5d4914f82bd8579075462a4b7ef0386479609).
The [release scripts](../../scripts/release/README.md) own candidate
recording, registry observation, and byte verification. The workflow contracts
enforce the publish order, version alignment, and permissions. The
[release guide](../releasing-crates.md) owns the operator procedure and
first-release bootstrap.

The tag workflow requires the candidate commit on `main`. The publish job
reproduces the recorded candidate before requesting the token in the protected
environment. Lading checks each staged archive before invoking Cargo and also
checks the archive Cargo produced during the actual upload. The latter check
can detect a mismatch only after the upload. Cargo can run build scripts while
the scoped token is present.

The registry survey distinguishes missing crates from identical existing bytes
and rejects conflicting or yanked versions during tagged releases. The GitHub
release depends on registry verification and consumer checks, including for a
release whose crates were already uploaded from the same commit.
