//! Unit tests for the benchmark command and deterministic helpers.

use super::*;

/// Builds owned argument strings from borrowed literals.
fn args(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

#[test]
fn parse_fixed_work_reads_every_option() {
    let parsed = parse_fixed_work(&args(&[
        "--fixed-work",
        "--candidates",
        "8",
        "--dimensions",
        "16",
        "--repetitions",
        "3",
        "--seed",
        "7",
        "--mode",
        "packed",
        "--expect-backend",
        "any",
    ]))
    .expect("the complete command must parse");

    assert_eq!(parsed.candidates, 8);
    assert_eq!(parsed.dimensions, 16);
    assert_eq!(parsed.repetitions, 3);
    assert_eq!(parsed.seed, 7);
    assert_eq!(parsed.mode, Mode::Packed);
    assert_eq!(parsed.expect_backend, "any");
}

#[test]
fn parse_fixed_work_ignores_the_cargo_bench_flag() {
    let parsed = parse_fixed_work(&args(&[
        "--fixed-work",
        "--candidates",
        "2",
        "--dimensions",
        "1",
        "--repetitions",
        "1",
        "--bench",
    ]))
    .expect("Cargo's harness flag must not be rejected");

    assert_eq!(parsed.candidates, 2);
    assert_eq!(parsed.dimensions, 1);
    assert_eq!(parsed.repetitions, 1);
}

#[test]
fn parse_fixed_work_applies_defaults() {
    let parsed = parse_fixed_work(&args(&[
        "--fixed-work",
        "--candidates",
        "2",
        "--dimensions",
        "1",
        "--repetitions",
        "1",
    ]))
    .expect("the minimal command must parse");

    assert_eq!(parsed.seed, DEFAULT_SEED);
    assert_eq!(parsed.mode, Mode::Complete);
    assert_eq!(parsed.expect_backend, "avx2");
}

#[test]
fn parse_fixed_work_rejects_unknown_or_missing_input() {
    assert!(parse_fixed_work(&args(&["--fixed-work", "--bogus"])).is_err());
    assert!(parse_fixed_work(&args(&["--fixed-work", "--candidates"])).is_err());
    assert!(
        parse_fixed_work(&args(&[
            "--fixed-work",
            "--candidates",
            "8",
            "--dimensions",
            "16",
            "--repetitions",
            "1",
            "--mode",
            "sideways",
        ]))
        .is_err()
    );
    assert!(
        parse_fixed_work(&args(&[
            "--fixed-work",
            "--candidates",
            "8",
            "--dimensions",
            "16",
            "--repetitions",
            "1",
            "--expect-backend",
            "quantum",
        ]))
        .is_err()
    );
}

#[test]
fn mode_and_backend_reject_unknown_spellings() {
    assert!(Mode::parse("sideways").is_err());
    assert!(parse_backend("quantum").is_err());
    assert_eq!(
        Mode::parse("mixed").expect("mixed is valid").name(),
        "mixed"
    );
    assert_eq!(parse_backend("neon").expect("neon is valid"), "neon");
}

#[test]
fn generate_rows_is_deterministic_and_sized() {
    let first = generate_rows(3, 4, DEFAULT_SEED).expect("the shape is representable");
    let second = generate_rows(3, 4, DEFAULT_SEED).expect("the shape is representable");
    let other = generate_rows(3, 4, DEFAULT_SEED + 1).expect("the shape is representable");

    assert_eq!(first.len(), 12);
    assert_eq!(first, second);
    assert_ne!(first, other);
}

#[test]
fn pair_builders_keep_the_query_orientation() {
    let shared = shared_query_pairs(3);
    assert_eq!(shared.len(), 3);
    assert!(shared.iter().all(|pair| pair.left() == 0));
    assert_eq!(
        shared
            .iter()
            .copied()
            .map(PointPair::right)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );

    let alternating = alternating_pairs(3);
    assert_eq!(alternating.len(), 3);
    assert_eq!(
        alternating,
        [
            PointPair::new(0, 1),
            PointPair::new(2, 0),
            PointPair::new(0, 3),
        ]
    );
}

#[test]
fn fold_checksum_is_order_sensitive() {
    let ascending = fold_checksum(&[1.0, 2.0], 0);
    let descending = fold_checksum(&[2.0, 1.0], 0);

    assert_ne!(ascending, descending);
    assert_eq!(fold_checksum(&[], 9), 9);
}

#[test]
fn fold_checksum_does_not_cancel_repeated_distinct_batches() {
    let ones = [1.0_f32; 8];
    let twos = [2.0_f32; 8];
    let mut one_checksum = 0_u64;
    let mut two_checksum = 0_u64;

    for _ in 0..128 {
        one_checksum = fold_checksum(&ones, one_checksum);
        two_checksum = fold_checksum(&twos, two_checksum);
    }

    assert_ne!(one_checksum, two_checksum);
}

#[test]
fn elapsed_nanoseconds_counts_milliseconds() {
    assert_eq!(
        elapsed_nanoseconds(Duration::from_millis(2)).expect("two milliseconds fit"),
        2_000_000
    );
}

#[test]
fn observation_json_writes_every_field() {
    let observation = Observation {
        mode: "complete",
        candidates: 8,
        dimensions: 16,
        repetitions: 2,
        elapsed_ns: 1234,
        checksum: 0x0000_0000_00ab_cdef,
        backend: "avx2",
    };

    assert_eq!(
        observation_json(&observation),
        concat!(
            "{\"mode\":\"complete\",\"candidates\":8,\"dimensions\":16,",
            "\"repetitions\":2,\"elapsed_ns\":1234,",
            "\"checksum\":\"0000000000abcdef\",\"backend\":\"avx2\"}",
        )
    );
}
