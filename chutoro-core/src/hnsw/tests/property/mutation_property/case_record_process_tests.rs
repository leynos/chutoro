//! Tests that run the forked property lane in a process of its own.
//!
//! Each one re-executes this test binary with its own environment, because the
//! lane takes its settings from the environment and tests must not change theirs.

use std::process::{Command, Output};
use std::time::Duration;

use mockable::DefaultEnv;
use proptest::test_runner::{RngSeed, TestRunner};
use rstest::rstest;

use super::super::{
    case_input::{FIRST_FAILURE_FILE, LAST_CASE_FILE, load},
    case_store::{FIRST_FAILURE_PHASE_FILE, OUTCOME_FILE},
};
use super::tests::{Scratch, bits, case};
use super::*;
use crate::hnsw::tests::property::test_runner_support::{COVERAGE_MUTATION_CASES, forked_proptest};

const STALLED_VALUE_FILE: &str = "stalled-value";

/// Runs one test of this binary, recording cases into `scratch`.
fn run_test(name: &str, scratch: &Scratch, settings: &[(&str, &str)]) -> Output {
    let binary = std::env::current_exe().expect("test binary");
    Command::new(binary)
        .args(["--include-ignored", "--exact", name])
        .env(CASE_RECORD_DIR_ENV_KEY, scratch.0.as_str())
        .envs(settings.iter().copied())
        .output()
        .expect("run the test binary")
}

/// The weekly batches differ only by seed, so the seed must reach the inputs,
/// and the recorder must see the cases that the real property runs.
#[rstest]
#[case::forked("true", true)]
#[case::unforked("false", false)]
fn weekly_property_records_cases_from_its_batch_seed(#[case] fork: &str, #[case] differs: bool) {
    // Coverage builds ignore the requested count, so ask for the one they use.
    let cases = COVERAGE_MUTATION_CASES.to_string();
    let inputs: Vec<_> = ["11", "12"]
        .into_iter()
        .map(|seed| {
            let scratch = Scratch::new().expect("scratch");
            let output = run_test(
                "hnsw::tests::property::tests::hnsw_mutations_preserve_invariants_proptest",
                &scratch,
                &[
                    ("PROPTEST_RNG_SEED", seed),
                    ("PROPTEST_CASES", &cases),
                    ("CHUTORO_PBT_FORK", fork),
                ],
            );
            assert!(output.status.success(), "{output:?}");
            let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
            let passed = outcomes.matches("\"passed\"").count();
            assert_eq!(passed.to_string(), cases, "{outcomes}");
            // proptest runs all of them in one process, so none is in doubt.
            assert!(scratch.read(FIRST_FAILURE_FILE).is_err(), "{outcomes}");
            scratch.read(LAST_CASE_FILE).expect("last case")
        })
        .collect();
    let distinct = inputs.first() != inputs.last();
    assert_eq!(distinct, differs);
}

/// proptest kills the child of a case that exceeds its limit, then tries smaller
/// inputs in new children. The stalled input must survive them, even if the child
/// stalled after recording that the case passed.
#[rstest]
#[case::while_evaluating("first_case_stalls", "interrupted")]
#[case::after_its_outcome("first_case_stalls_after_its_outcome", "passed")]
fn timed_out_case_survives_shrinking(#[case] helper: &str, #[case] recorded: &str) {
    let scratch = Scratch::new().expect("scratch");
    let (_, module) = module_path!().split_once("::").expect("crate prefix");
    let output = run_test(&format!("{module}::{helper}"), &scratch, &[]);
    assert!(!output.status.success(), "{output:?}");

    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    let mut lines = outcomes.lines();
    let first = lines.next().expect("first outcome");
    assert!(first.contains(&format!("\"{recorded}\"")), "{outcomes}");
    assert!(first.contains("\"after_failure\":false"), "{outcomes}");
    // On a busy host a candidate can also run out of time, so accept any outcome.
    let candidate = lines.next().expect("proptest did not shrink");
    assert!(candidate.contains("\"after_failure\":true"), "{outcomes}");

    let stalled = scratch.read(STALLED_VALUE_FILE).expect("stalled value");
    let (replayed, _) = load(&scratch.open().expect("open")).expect("load");
    let expected: u32 = stalled.parse().expect("value");
    assert_eq!(bits(&replayed.vectors), [[expected]]);
    let read = |file| scratch.read(file).expect("record file");
    assert_ne!(read(FIRST_FAILURE_FILE), read(LAST_CASE_FILE));
    assert!(read(FIRST_FAILURE_PHASE_FILE).ends_with(" operation 3\n"));
}

forked_proptest! {
    #[ignore = "run in its own process by timed_out_case_survives_shrinking"]
    fn first_case_stalls(path) {
        run_with_a_stall(path, StallPoint::Evaluating)
    }
}

forked_proptest! {
    #[ignore = "run in its own process by timed_out_case_survives_shrinking"]
    fn first_case_stalls_after_its_outcome(path) {
        run_with_a_stall(path, StallPoint::Recorded)
    }
}

/// Where the first case stops until proptest kills its process.
#[derive(Clone, Copy, PartialEq, Eq)]
enum StallPoint {
    Evaluating,
    /// After writing its outcome, before proptest sees the result.
    Recorded,
}

fn run_with_a_stall(path: &'static str, point: StallPoint) -> TestCaseResult {
    let (base, plan) = case();
    let config = Config {
        cases: 1,
        fork: true,
        // Long enough for a busy host to start the child, whose start counts.
        timeout: 5_000,
        test_name: Some(path),
        failure_persistence: None,
        rng_seed: RngSeed::Fixed(1),
        ..Config::default()
    };
    let recorder = CaseRecorder::from_env(&DefaultEnv, &config);
    let mut runner = TestRunner::new(config);
    let run = runner.run(&(1_u32..1_000), |value| {
        let mut fixture = base.clone();
        fixture.vectors = vec![vec![f32::from_bits(value)]];
        let stalls =
            is_first_case(&recorder, value).map_err(|err| TestCaseError::fail(err.to_string()))?;
        let stall_at = |reached| {
            if stalls && point == reached {
                thread::sleep(Duration::from_secs(60));
            }
        };
        let result = recorder.evaluate(&fixture, &plan, || {
            recorder.enter(Phase::Operation(3))?;
            stall_at(StallPoint::Evaluating);
            Ok(())
        });
        stall_at(StallPoint::Recorded);
        result
    });
    run.map_err(|err| TestCaseError::fail(err.to_string()))
}

/// Reports whether no case has stalled yet, and notes `value` if so.
fn is_first_case(recorder: &CaseRecorder, value: u32) -> io::Result<bool> {
    let path = recorder.directory.clone().unwrap_or_default();
    let dir = cap_std::fs_utf8::Dir::open_ambient_dir(path, cap_std::ambient_authority())?;
    if dir.try_exists(STALLED_VALUE_FILE)? {
        return Ok(false);
    }
    dir.write(STALLED_VALUE_FILE, value.to_string())?;
    Ok(true)
}
