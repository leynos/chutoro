//! Bound successful automatic publications over every finite session history.
//!
//! This proof covers a natural-number model with a fixed positive threshold.
//! It counts successful refreshes only. It places no bound on attempts, time,
//! or the cost of rebuilding the clustering. Contiguous source indices justify
//! publishing one label per inserted point. We omit the non-contiguous failure
//! state and version saturation. The ghost counts auto and manual correspond
//! to the single production snapshot_version = auto + manual.
//!
//! The count_refresh_model test samples the connection to ClusteringSession
//! append and refresh. No refinement theorem connects this model to Rust.

use vstd::prelude::*;

fn main() {}

verus! {

struct State {
    points: nat,
    published: nat,
    auto: nat,
    manual: nat,
}

/// An append of length k with j successful insertions is represented by
/// inserted = j and remaining = k - j. This allows exactly 0 <= j <= k.
enum Operation {
    Append { inserted: nat, remaining: nat, refresh_ok: bool },
    Refresh { refresh_ok: bool },
}

spec fn initial() -> State {
    State { points: 0, published: 0, auto: 0, manual: 0 }
}

spec fn step(n: nat, s: State, op: Operation) -> State {
    match op {
        Operation::Append { inserted, remaining, refresh_ok } => {
            let points = s.points + inserted;
            if remaining == 0 && points >= s.published + n && refresh_ok {
                State { points, published: points, auto: s.auto + 1, manual: s.manual }
            } else {
                State { points, ..s }
            }
        },
        Operation::Refresh { refresh_ok } => {
            if refresh_ok {
                State { published: s.points, manual: s.manual + 1, ..s }
            } else {
                s
            }
        },
    }
}

spec fn bounded(n: nat, s: State) -> bool {
    n * s.auto <= s.published && s.published <= s.points
}

spec fn run(n: nat, ops: Seq<Operation>) -> State
    decreases ops.len(),
{
    if ops.len() == 0 {
        initial()
    } else {
        step(n, run(n, ops.drop_last()), ops.last())
    }
}

/// A successful automatic refresh consumes at least n unpublished points.
proof fn preserve_bound(n: nat, s: State, op: Operation)
    requires n > 0, bounded(n, s),
    ensures bounded(n, step(n, s, op)),
{
    assert(n * (s.auto + 1) == n * s.auto + n) by (nonlinear_arith);
}

/// Every finite prefix ends in a state satisfying the amortization bound.
proof fn trace_bound(n: nat, ops: Seq<Operation>)
    requires n > 0,
    ensures bounded(n, run(n, ops)),
    decreases ops.len(),
{
    if ops.len() > 0 {
        trace_bound(n, ops.drop_last());
        preserve_bound(n, run(n, ops.drop_last()), ops.last());
    }
}

/// Two consecutive threshold-sized batches attain equality.
proof fn tight_witness()
    ensures ({
        let batch = Operation::Append { inserted: 2, remaining: 0, refresh_ok: true };
        let end = run(2, seq![batch, batch]);
        end.auto == 2 && end.published == 4 && end.points == 4
    }),
{
    let batch = Operation::Append { inserted: 2, remaining: 0, refresh_ok: true };
    assert(seq![batch, batch].drop_last() =~= seq![batch]);
    assert(seq![batch].drop_last() =~= Seq::<Operation>::empty());
    reveal_with_fuel(run, 3);
}

} // verus!
