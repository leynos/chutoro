//! Unit tests for the mutation evaluator's parameter derivation.
//!
//! Covers the initial population bounds and monotonic reconfiguration.

use super::*;
use rstest::rstest;

#[rstest]
fn derive_initial_population_respects_bounds() {
    assert_eq!(derive_initial_population(0, 4), 1);
    assert_eq!(derive_initial_population(5, 4), 1);
    assert_eq!(derive_initial_population(6, 7), 3);
}

#[rstest]
fn derive_initial_population_edge_cases() {
    assert_eq!(derive_initial_population(0, 0), 0);
    assert_eq!(derive_initial_population(1, 0), 0);
    assert_eq!(derive_initial_population(10, 0), 0);

    for hint in [0_u16, 1, 4, 10, u16::MAX] {
        assert_eq!(
            derive_initial_population(hint, 1),
            1,
            "expected 1 initial element for len=1 and hint={hint}",
        );
    }
}

#[rstest]
fn reconfigure_never_decreases_max_connections() {
    let current = HnswParams::new(8, 32).expect("params");
    let seed = HnswParamsSeed {
        max_connections: 2,
        ef_construction: 4,
        level_multiplier: 0.5,
        max_level: 6,
        rng_seed: 11,
    };
    let params = next_reconfigure_params(&current, &seed).expect("reconfigure");
    assert_eq!(params.max_connections(), 8);
    assert!(params.ef_construction() >= params.max_connections());
}
