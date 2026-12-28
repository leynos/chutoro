# Architectural decision record (ADR) 0023: count-triggered session refresh

## Status

Accepted - 2026-12-26: `ClusteringSession::append` refreshes at most once per
call, when the points the published snapshot does not cover reach the
configured threshold, by calling the existing `refresh()`. `append` decides
only whether to refresh; `refresh()` alone decides which refresh mode runs. A
failed automatic refresh returns its error from `append` and loses no inserted
point. None of this is implemented yet; roadmap items 11.2.3 and 11.2.4 track
that work.

**Implementation update (2026-12-28).** [Roadmap](../roadmap.md) item 11.2.3
now implements count-triggered refresh. Full refresh remains pending under item
11.2.4. The retry idiom below assumes a usable session. Rebuild if a structural
failure may have partially updated the graph. The accepted decision is
unchanged.

## Date

2026-12-28

## Context and problem statement

`SessionRefreshPolicy::refresh_every_n` is carried by `SessionConfig`, but
nothing reads it, so a session refreshes only when the caller calls
`refresh()`. Roadmap item 11.2.3 makes `append` apply the threshold. The design
document (`docs/chutoro-design.md` §12.6) says only that `append` refreshes
"after every N accumulated points", which leaves four questions open: what is
counted, when within a call the check runs, what `append` returns when the
refresh fails, and whether any new state is needed.

Roadmap item 11.2.4 adds a second refresh mode, a full pass that recomputes
every core distance, and chooses the mode inside `refresh()`. Once both items
exist, an `append` that looks cheap can start a full pass. The two items change
the same call path (`append`, then `refresh()`, then publication), so each
one's guarantees hold only if the other honours them. This record therefore
also fixes how the two compose. The thresholds, baseline and drift test of
roadmap item 11.2.4 are for that item's own record, which builds on this one.

## Decision drivers

- Publication must stay on the single path of
  [ADR 0017](adr-0017-session-snapshot-publication.md), and a refresh must stay
  all-or-nothing as [ADR 0010](adr-0010-incremental-refresh-domain-boundary.md)
  requires.
- A failed refresh must not lose points or lose the fact that a refresh is
  owed.
- The public surface should not grow: no new type, method, error variant or
  signature change for the count trigger.
- A session without a threshold must behave, and cost, exactly as it does
  today.
- The caller must be able to tell what one `append` can cost.

## Decision outcome

### The count trigger

1. **What is counted.** The _backlog_ is `point_count()` minus the number of
   labels in the published snapshot. It is derived on demand. No counter of
   unpublished points is stored, and the never-read `last_refresh_len` field is
   deleted.
2. **When the check runs.** `append` inserts every index of the call, then
   compares the backlog with the threshold once. If the backlog is at or above
   the threshold, `append` calls `refresh()` once. A batch that crosses several
   multiples of the threshold still causes one refresh. The check is
   level-triggered: it reads the backlog, not the size of the call, so
   `append(&[])` refreshes when a refresh is owed.
3. **The decision point.** The test is a boolean predicate on the policy
   value. Only `append` consults it, through one private helper. Any later
   trigger that decides whether `append` refreshes extends that one point.
4. **Refresh failure.** `append` returns the refresh error unchanged. Every
   index of the call stays inserted; the published snapshot, version, backbone
   and pending edges are unchanged; and the backlog stays at or above the
   threshold, so the next `append` whose insertions succeed, or an explicit
   `refresh()`, retries. `point_count()` is the witness: if it grew by the
   length of the call, every index was inserted and the refresh failed. The
   retry idiom is `append(&indices[inserted..])`, which resumes at the failing
   index after an insertion failure and retries the owed refresh after a
   refresh failure.
5. **Insertion failure.** `append` returns that error at once and attempts no
   refresh, even when one is owed.
6. **No back-off.** A failed automatic refresh is retried by the next eligible
   call. No retry state is kept.

After an `append` that returns `Ok` on a session with threshold `N`, the
backlog is below `N`. With no threshold, `append` never refreshes.

### Composition with refresh-mode selection

1. **Two questions, two owners.** The count trigger decides whether `append`
   refreshes. Mode selection, inside `refresh()`, decides whether that refresh
   is incremental or full. The count predicate never reads full-refresh state,
   and mode selection never reads the threshold. `append` never calls
   `refresh_full()`.
2. **One of each per call.** One `append` performs at most one refresh, at
   most one full pass and one publication. When the count trigger and a
   full-refresh condition both hold, the result is one full refresh.
3. **Two quantities.** The backlog falls to zero at every successful refresh.
   The count of points appended since the last full pass, owned by roadmap item
   11.2.4, falls to zero only at a successful full refresh. Neither item stores
   the other's quantity.
4. **One failure rule.** A failed refresh of either mode, automatic or manual,
   returns its error and publishes nothing; the version, labels, backbone,
   pending edges and full-refresh state are unchanged. A full pass commits all
   of its core distances or none. Core distances that the incremental stage
   committed before a later step failed are kept, as they are today.
5. **Retry mode is not remembered.** The mode is a function of current state.
   A retry from the same state selects the same mode; after further appends the
   mode is decided afresh.
6. **Prediction.** `full_refresh_due()` reads current state, so it cannot say
   whether an `append` will start a full pass when that call's own points cross
   the fraction threshold. Roadmap item 11.2.4 adds
   `full_refresh_due_after(additional_points)` for that purpose.
7. **Frequency is not cost.** With threshold `N`, at most one automatic
   refresh succeeds per `N` appended points. That bounds how often refreshes
   happen. It does not bound what they cost: every refresh reprocesses the
   whole candidate edge set, a full refresh also runs one search per point, and
   failed attempts are not counted at all.

## Options considered

| Topic             | Chosen                              | Rejected                                                                                    |
| ----------------- | ----------------------------------- | ------------------------------------------------------------------------------------------- |
| Trigger reading   | One refresh at the end of the call  | A refresh at every N-th point inside a batch: many publications from one call               |
| Who refreshes     | `append` calls `refresh()`          | A `refresh_due()` query that leaves the call to the caller: the policy would do nothing     |
| Backlog           | Derived from the published snapshot | A stored counter: a second source of truth that every refresh path must reset               |
| Refresh failure   | Return the refresh error unchanged  | A wrapper error variant, or an outcome return type: new public surface for a visible state  |
| Failed full pass  | Return the error, publish nothing   | Publish the incremental result and return `Ok`: a second failure contract, hidden from view |
| Retry after error | Decide the mode from state          | A sticky "full refresh owed" flag: new state that every path must clear                     |
| Mode selection    | Inside `refresh()` only             | `append` choosing the mode: two decision points for one publication                         |

_Table 1: Options considered for the count trigger and its composition._

## Goals and non-goals

- Goals:
  - Make `refresh_every_n` take effect, with a contract a caller can program
    against.
  - Fix how the count trigger and refresh-mode selection compose before either
    is implemented.
- Non-goals:
  - The full-refresh thresholds, the baseline and the drift test (roadmap item
    11.2.4).
  - Time-triggered refresh, which the design document excludes from version 1.
  - A wall-clock bound on `append`.

## Known risks and limitations

- A small threshold with single-point appends is expensive, because each
  refresh reprocesses the whole edge set.
- An `append` that crosses the threshold may take as long as a `refresh()`,
  and once roadmap item 11.2.4 lands that refresh may be a full one. A caller
  who needs bounded `append` latency uses the manual policy and schedules
  refreshes itself.
- A refresh that fails persistently makes every later `append` on a
  count-triggered session return an error while still inserting its points,
  because the trigger stays due and the policy cannot be changed after
  construction. A skipped index has this effect today; with roadmap item
  11.2.4, so does a stored row that can no longer be read once a full pass is
  due. The failure is loud and loses nothing, and the first refresh after the
  cause is removed succeeds.
- The verification plan calls for a proof of the amortization bound over an
  abstract trigger model. A model-based test will sample the connection between
  that model and production code.

[Issue #597](https://github.com/leynos/chutoro/issues/597) tracks whether to
check index contiguity before recomputing core distances and how that would
affect error precedence.

## Architectural rationale

The policy value and its predicate are pure domain logic with no knowledge of
the session. `append` is the imperative shell that reads state, asks the
predicate and invokes the existing refresh command. Keeping "whether" and
"which mode" at separate decision points, with one orchestration path and one
publication path beneath them, lets each roadmap item be implemented, tested
and reasoned about without the other's code.
