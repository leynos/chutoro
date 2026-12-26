//! Weekly HNSW property timeout contracts.
//!
//! The weekly lane runs these properties at 25,000 forked cases under the `ci`
//! profile. One without its own allowance inherits the 60-second base, which
//! stopped the reachability property before it finished (#332).

use rstest::rstest;

use super::has_override_with_fragments;

/// Verifies each property that the weekly lane runs through nextest keeps an
/// allowance sized for that workload.
#[rstest]
#[case("hnsw_search_matches_brute_force_proptest", "1500s")]
#[case("hnsw_mutations_preserve_invariants_proptest", "1500s")]
#[case("hnsw_idempotency_preserved_proptest", "600s")]
#[case("sequential_insertions_preserve_base_layer_invariants", "600s")]
fn weekly_hnsw_properties_keep_their_allowance(#[case] property: &str, #[case] period: &str) {
    assert_override_present!(
        "ci",
        [
            &format!("filter = \"test(/{property}/)\""),
            &format!("period = \"{period}\""),
            "terminate-after = 1",
        ],
    );
}
