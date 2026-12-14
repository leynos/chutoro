# Architectural decision record (ADR) 0011: Resumable download verification trust model

## Status

Accepted (2026-12-14), approved with the 10.1.2 ExecPlan. This record settles
how roadmap 10.1.2 verifies a download that resumed after an interruption. It
replaces the chunked-digest proposal from issue #210 and the
checkpointed-hasher-midstate revision that followed it. Implementation remains
subject to the ExecPlan's gates.

## Date

2026-11-23.

## Context and problem statement

Roadmap 10.1.2 adds resumable transfers to `chutoro-bench-datasets`. A recipe
pins a source URL, a byte length, and a whole-file SHA-256 digest, and the
crate must not publish bytes that fail that pin. A transfer can be interrupted
at any point, including between processes.

The originating ticket, issue #210, observed correctly that `sha2 0.10` cannot
serialize a hasher midstate, and proposed per-chunk staging digests so that a
resume re-hashes at most one partial chunk.[^1] Two premises need correction.
First, the lockfile no longer resolves `sha2 0.10`: it resolves `sha2 0.11.0`,
`digest 0.11.3`, and `crypto-common 0.2.2` through
`rstest-bdd -> rust-embed -> rust-embed-utils`, and `sha2::Sha256` implements
`crypto_common::hazmat::SerializableState` there.[^2][^3] Second, per-chunk
digests cannot be combined into the pinned whole-file SHA-256, so they do not
remove the need for a final whole-file verification.

The design question is therefore not whether hasher state can be persisted. It
is what a resumed process may trust about the staged prefix, and what
verification must precede publication.

## Decision drivers

- Published bytes must match the pinned whole-file digest, not merely the
  digest of bytes this process once wrote.
- Resume cost must be linear in artefact size and independent of the number of
  resumes.
- The uninterrupted path must pay no read-back at all.
- The design must not add a second trust root beside the pin.
- Sidecars must not hold sensitive cryptographic state.
- The resume path must survive a fresh process, a changed upstream
  representation, and a corrupt or tampered staged prefix.
- The 100 GB-plus datasets in roadmap 10.3 must have a scale path.

## Options considered

| Option                                                                             | Consequence                                                                                                                                                                      | Disposition |
| ---------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| Persist a hasher midstate in the staging sidecar                                   | Restores hash state across processes, but proves only what was hashed in the past; adds a `hazmat` dependency, a sensitive-state sidecar field, and a `0.x` compatibility hazard | Deferred    |
| Store per-chunk digests in the staging sidecar                                     | Bounds a resume re-read to one chunk, but cannot be combined into the pinned whole-file digest and authenticates nothing against the pin                                         | Rejected    |
| Re-hash the complete staged file once, under the advisory lock, before publication | Linear cost bounded by one pass, verifies the bytes actually present, and requires no persisted hash state                                                                       | Adopted     |
| Re-read the whole prefix on every resume, without chunking                         | The ticket's cost model, quadratic in resume count                                                                                                                               | Rejected    |

_Table 1: Verification options for a resumed download._

## Decision outcome

No hash state crosses an interruption. The trust boundary is the process.

The advisory lock spans one transfer attempt, for both paths. It is acquired
before the attempt inspects or modifies the staged slot, and held from before
the first staged byte is written until the attempt ends: after the publishing
rename, after the discard, or when a transient error returns control to a retry
loop. An attempt that leaves a slot for a later attempt releases the lock; the
next attempt reacquires it before inspecting or modifying the slot. The
operating system releases the lock if the process dies. An uninterrupted
transfer streams every byte through a `DigestSink` as it is written and
verifies the result on completion. It performs no read-back. Holding the lock
from the first write matters here: a writer that could interleave between the
streamed digest and the rename would make the published bytes differ from the
ones the digest covered, and no read-back would expose that.

A transfer that resumes from a non-zero durable offset discards streaming
continuity. Resume requires an eligible strong validator. Equal weak entity
tags do not establish byte identity, so a weak or absent validator, or one that
differs from the recorded value, starts a fresh transfer instead of reusing the
staged prefix; that is the full-response fallback described below. Given a
strong validator, resume re-hashes no prefix: it needs only the sidecar's
`durable_offset`, truncation of the staged file to that offset, and a check of
the recorded validator against the current representation's validator. The
pinned whole-file digest remains the only integrity check, applied before
publication. After the final data fsync the transfer re-hashes the complete
staged file from offset zero through a fresh read handle, under the lock held
by the current attempt, so nothing this crate controls can change the file
between verification and publication. Publication happens only on a match. A
transfer that restarts at offset zero has no durable bytes to distrust, so it
streams and reads back nothing.

A full-length mismatch on a resumed transfer earns exactly one clean restart. A
restart that itself completes uninterrupted adds at most one further transfer
and one further streaming hash. A restart that is itself interrupted and then
resumed from a non-zero durable offset follows the same rule as any other
resumed transfer: after it completes, it pays one full read-back of
`expected_size` bytes rather than a streaming hash, because its streamed digest
no longer covers the whole file. A mismatch on the restart is fatal. The spent
restart is recorded durably in the staging sidecar as a `clean_restarts`
counter, and restart _intent_ is recorded separately as a `transition` marker.
Both survive downloader recreation. The clean restart's durable updates have a
fixed order:

1. Atomically set the sidecar's `transition` to `CleanRestart`, via
   temp-and-rename followed by a directory fsync.
2. Truncate the staged data to zero and fsync it.
3. Atomically set `durable_offset = 0`,
   `clean_restarts = clean_restarts + 1`, the current representation's
   validator, and `transition = None`.
4. Continue the transfer from offset zero.

Recording intent before the data shrinks is what lets a recreated downloader
tell an interrupted restart from an unrelated short file. On recovery:

- `transition = CleanRestart`: apply step 3 in full, then stream from zero. The
  restart is spent because the intent is durable, even if no byte of the
  rewrite had been written.
- `transition = None` with `staged_len < durable_offset`: the slot was
  shortened without a recorded transition. That is local corruption or
  tampering, not a restart. Do not consume the budget: truncate to zero, record
  `durable_offset = 0` and the current validator, and stream fresh. A later
  full-length mismatch can still use the one clean restart. Publication remains
  guarded by the pinned digest, so this recovery cannot publish unverified
  bytes.

Recording the validator in step 3 matters because a restart is typically earned
by an expectation change, which includes a validator change; leaving the stale
value behind would make a later non-zero resume reject a prefix written under
the current representation, discarding it again. Incrementing the counter
before recording intent would mark a restart spent that never began; recording
intent first, but incrementing only after truncation, keeps the counter tied to
a completed transition while still letting a recreated downloader finish an
interrupted one. Without a durable counter, a process started after an
interrupted restart could spend a second one, breaking the limit and the cost
bound. A mismatch observed with the counter already at one is fatal even if the
restart itself was interrupted.

### Full-response fallback

A ranged request that receives the whole representation instead of a partial
response is a normal protocol outcome, not an integrity failure: the server
ignored the range, or the representation changed. The transfer truncates the
staged file and rewrites it from zero, and that transition does **not** consume
`clean_restarts`. The budget is reserved for a full-length digest mismatch;
charging an ordinary fallback against it would make a later genuine mismatch
fatal.

The fallback's durable order is the reverse of the clean restart's, because it
has no counter to protect:

1. Atomically update the sidecar to `durable_offset = 0` and the current
   representation's validator, or clear the validator when the response carries
   none, via temp-and-rename followed by a directory fsync.
2. Truncate the staged data to zero and fsync it.
3. Stream the response from zero.

Recording the offset first means the data file is never shorter than the
recorded offset: before step 2 it is longer, and the ordinary resume rule
truncates it to zero. A process that stops between steps 1 and 2 is therefore
classified as a zero-offset transfer, not as a short or tampered slot, and it
reads nothing back. A process that stops between steps 2 and 3 starts from zero
with an empty file. Neither interruption touches the counter, so the fallback
preserves whatever `clean_restarts` value the slot already had. Once the
rewrite completes, a later full-length mismatch follows the clean-restart rule
at that value: with the counter at zero it grants the one clean restart, and
with the counter at one it is fatal. The fallback has not spent a restart
itself.

The read-back budget is stated per verification attempt. An attempt that
streams from offset zero reads back `0` bytes, and so does a transfer that
restarts from zero and never later resumes from a non-zero durable offset. An
interruption before any non-zero offset becomes durable does not change that:
the next attempt still starts at zero. A transfer resumed from a non-zero
durable offset reads back the bytes its completed verification pass consumes,
which is `expected_size` for a pass that runs to the end of the file.
Interruptions that fall in the data-transfer phase do not add attempts, however
many resumes occurred. An interruption during verification abandons that
attempt part-way, and the next process starts a fresh pass from zero, because
resuming a verification would require exactly the hash state this record
rejects.

A **verification attempt** opens when the transfer starts reading the staged
file to hash it and closes when it either abandons that read or holds the
result. Its second case extends past the last byte of the read to the
publishing rename, because a pass that completes reading and then stops before
that rename leaves a staged file no reader may trust. The next process
therefore verifies the whole file again, exactly as if the read had been
abandoned. That interval, from the first verification read to the publishing
rename, is the **verification window** the cost bound refers to. An
interruption anywhere inside it costs at most one further pass, whether it fell
before, during, or after the pass's final read.

Total read-back is therefore the sum of the bytes each verification attempt
actually reads. An abandoned attempt contributes only the bytes it read before
the interruption, not a full pass, so a 100-byte file interrupted after 10
bytes and then verified costs 110 bytes, not 200. A pass that completed its
read and then stopped before the rename contributes the full pass, plus
`expected_size` for the replacement. The sum is bounded above by
`verification_attempts * expected_size`, which is linear in the number of
interruptions landing anywhere inside a verification window and independent of
the number of transfer resumes. Both the sum and its bound are acceptance
properties, not only cost estimates.

Per-chunk staging digests are rejected in every hasher generation. A chunk
digest computed from bytes this process wrote describes the past, cannot be
combined into the pinned whole-file digest, and leaves final verification
reading the whole file. It would add sidecar state and a second, weaker trust
root without removing any read.

### Scale path

Large single-object retries are addressed by publication structure, not by a
staging digest vector. Prepared shards carry per-shard checksum manifests under
roadmap 10.1.3 and 10.3.13, and object-store transfers use multipart uploads
under roadmap 10.1.4 and 10.3.13.[^4] A chunked transfer is a set of separately
pinned source shards or a multipart object-store operation. Every assembled
artefact is verified against the pinned whole-file SHA-256 before use, because
per-shard pins cannot detect shards assembled in the wrong order. Per-shard
pins are sufficient only when the shards are consumed as separate artefacts,
each with its own object key, and a manifest defines their order.

## Verification and acceptance

The planned `proptest` resume state machine counts every staged-file read,
including reads performed by the data-transfer path, not only the verifier's
read source. It asserts that resuming a transfer adds no staged-file reads. It
also asserts `0` for an uninterrupted transfer and for a transfer that restarts
from offset zero and never later resumes from a non-zero durable offset,
including one interrupted before any non-zero offset became durable. It asserts
`expected_size` for a transfer resumed from a non-zero durable offset whose
verification completes, for any interruption sequence that falls in the
data-transfer phase. For a sequence that also interrupts the verification
window, it asserts the sum of the bytes each attempt actually read, and that
the sum never exceeds `verification_attempts * expected_size`. It includes a
stop after a completed pass and before the rename, which must charge that pass
plus its replacement. This runs against the shipped functions, not a
transcription.

Behavioural scenarios must cover:

- An interruption, then publication, with exactly one verification pass.
- At least two interruptions with the downloader recreated between attempts,
  still producing one verification pass and one read-back of `expected_size`
  bytes.
- A clean restart that streams from offset zero and completes without a later
  resume: `0` read-back bytes, asserted through the read counter.
- A clean restart interrupted after some bytes become durable, then resumed
  from that non-zero offset: `expected_size` read-back bytes on completion.
- A one-byte corruption in the staged prefix before a resume: publication is
  refused with `IntegrityFailure`, and the permitted clean restart succeeds.
- A clean restart that is itself interrupted, recreated in a fresh downloader,
  then mismatches again: publication is refused with `IntegrityFailure`, and no
  second clean restart is granted. The scenario must show the `clean_restarts`
  sidecar counter persisting across the recreation.
- A crash after the `CleanRestart` marker is recorded but before any
  truncation, with a recreated downloader: the restart is spent,
  `durable_offset` is reset to zero, the current validator is recorded, and the
  transfer streams from zero.
- A crash after truncation but before step 3 completes, with a recreated
  downloader: step 3 is applied in full, the restart is spent, and the transfer
  streams from zero.
- A verification pass that completes its read but stops before the publishing
  rename, followed by recreation: the next process reads the whole staged file
  again, and the total is charged as two passes.
- A ranged request answered with the full representation: the fallback rewrites
  from zero, publishes on a digest match, and leaves `clean_restarts` unchanged.
- A full-response fallback that stops between its sidecar reset and its
  truncation, then a recreated downloader: the slot is treated as a zero-offset
  transfer, the counter is unchanged, and the rewrite completes and publishes.
- A full-response fallback that stops between its truncation and its rewrite,
  then a recreated downloader: the transfer starts from zero, the counter is
  unchanged, and the rewrite completes.
- A full-length mismatch after a completed fallback: the fallback preserved the
  counter, so with `clean_restarts = 0` exactly one clean restart is still
  granted, and with `clean_restarts = 1` the mismatch is fatal.
- A resume attempt whose recorded and current entity tags are equal but weak:
  no merge of the staged prefix occurs, the transfer starts fresh, and the
  fallback does not consume a restart.
- A short staged file with no `transition` marker: the prefix is discarded, the
  restart budget is not spent, and the transfer streams fresh. With
  `clean_restarts = 0`, a later full-length mismatch still grants one clean
  restart; with `clean_restarts = 1`, that mismatch is fatal.
- A transient error inside a live process, followed by a retry: the attempt
  releases the lock, the retry reacquires it before touching the slot, and a
  resumed retry still pays exactly one read-back.
- An interruption during verification, followed by recreation and a further
  attempt: that attempt reads the whole staged file again.
- An uninterrupted transfer that performs no read-back, asserted through the
  `PartialStore` test double's read counter.

Cost bound at DEEP1B scale (about 512 GB): one read-back takes about 0.3 h on
NVMe or 1.2 h at EBS gp3 baseline throughput, against an 11-hour transfer and
only when a resume occurred. Repeating the prefix read on every resume, as the
ticket's model implies, totals about 2.8 TB, or roughly 1.6 h on NVMe and 6.3 h
on EBS gp3.

## Known risks and limitations

- A resumed transfer pays one full read of the staged artefact. At DEEP1B
  scale that is a material but bounded fraction of the transfer.
- An interruption that lands during verification abandons that pass and pays
  for another. The cost is bounded by the number of verification attempts, not
  by transfer resumes, but a pathological sequence of interrupts timed to the
  verification window can multiply the read cost.
- The advisory lock only coordinates writers that take it. An external writer
  that ignores advisory locking, or storage corruption that occurs after the
  re-hash, is outside the guarantee. The decision verifies bytes present at
  publication time; it does not claim durability against arbitrary storage
  faults.
- The single clean restart adds a second transfer, and either a second
  streaming hash or, if the restart is itself interrupted, one more read-back
  pass. The alternative is a permanent wedge after a pin change.
- `crypto_common::hazmat::SerializableState` remains deferred, not impossible.
  Revisiting it requires both a material measured read-back cost on supported
  hardware and an ADR accepting a weaker trust rule for bytes recovered from
  the local cache.

## References

[^1]: [Issue #210](https://github.com/leynos/chutoro/issues/210), on
      `sha2 0.10` and hasher midstate.
[^2]: [Roadmap item 10.1.2 ExecPlan, PR #199](https://github.com/leynos/chutoro/blob/10-1-2-shared-download-primitives/docs/execplans/10-1-2-shared-download-primitives.md).
      The original chunked-digest design is commit `cfb4354`.
[^3]: [`crypto_common::hazmat::SerializableState`](https://docs.rs/crypto-common/0.2.2/crypto_common/hazmat/trait.SerializableState.html),
      including its compatibility and security-warning sections.
[^4]: [Benchmark dataset retrieval](../benchmark-dataset-retrieval.md) §5,
      §7.13, and §9.
