//! Tests for the per-case record, and the manual replay of a recorded case.
//!
//! Each test records into its own scratch directory and injects the setting, so
//! none of them changes the process environment.

use std::{
    io::Write as _,
    sync::atomic::{AtomicUsize, Ordering},
};

use cap_std::{ambient_authority, fs_utf8::Dir, fs_utf8::camino::Utf8Path};
use mockable::{DefaultEnv, MockEnv};
use rstest::rstest;

use super::super::case_input::{
    LAST_CASE_FILE, REPLAY_ATTEMPTS, REPLAY_LIMIT, ReplayReport, load, replay, replayed_file,
};
use super::super::case_store::{OUTCOME_FILE, PHASE_FILE};
use super::super::run_mutation_property;
use super::*;
use crate::hnsw::tests::property::types::{
    DistributionMetadata, HnswParamsSeed, MutationOperationSeed, VectorDistribution,
};

/// A directory removed on drop.
pub(in super::super) struct Scratch(pub(in super::super) Utf8PathBuf);

impl Scratch {
    pub(in super::super) fn new() -> io::Result<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let parent = Utf8PathBuf::try_from(std::env::temp_dir()).map_err(io::Error::other)?;
        let process = std::process::id();
        let names = std::iter::repeat_with(|| {
            let number = NEXT.fetch_add(1, Ordering::Relaxed);
            format!("chutoro-case-record-{process}-{number}")
        });
        Self::create(&parent, names)
    }

    /// Creates a directory under the first of `names` that is free. A killed test
    /// leaves its directory behind, and a later process can have the same number.
    fn create(parent: &Utf8Path, names: impl IntoIterator<Item = String>) -> io::Result<Self> {
        let dir = Dir::open_ambient_dir(parent, ambient_authority())?;
        for name in names {
            match dir.create_dir(&name) {
                Ok(()) => return Ok(Self(parent.join(name))),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Err(io::Error::other("no free scratch directory name"))
    }

    pub(in super::super) fn recorder(&self) -> CaseRecorder {
        CaseRecorder::new(Some(self.0.clone()), Probes::SYSTEM)
    }

    pub(in super::super) fn open(&self) -> io::Result<Dir> {
        Dir::open_ambient_dir(&self.0, ambient_authority())
    }

    pub(in super::super) fn read(&self, name: &str) -> io::Result<String> {
        self.open()?.read_to_string(name)
    }

    /// Phases logged for the last case, without their time and memory columns.
    fn phases(&self) -> Vec<String> {
        self.read(PHASE_FILE)
            .expect("phases")
            .lines()
            .skip(1)
            .map(|line| {
                let mut columns = line.splitn(3, ' ');
                let millis = columns.next().map(str::parse::<u128>);
                assert!(matches!(millis, Some(Ok(1..))), "{line}");
                let peak = columns.next().expect("peak column");
                assert!(peak == "unknown" || peak.parse::<u64>().is_ok(), "{line}");
                columns.next().expect("phase column").to_owned()
            })
            .collect()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // `Dir::remove_open_dir_all` would check every entry of the parent to find
        // this directory's name, which is slow in a crowded temporary directory.
        let (Some(parent), Some(name)) = (self.0.parent(), self.0.file_name()) else {
            return;
        };
        let removed = Dir::open_ambient_dir(parent, ambient_authority())
            .and_then(|dir| dir.remove_dir_all(name));
        if let Err(err) = removed {
            tracing::warn!(%err, path = %self.0, "scratch directory was not removed");
        }
    }
}

pub(in super::super) fn case() -> (HnswFixture, MutationPlan) {
    let params = HnswParamsSeed {
        max_connections: 4,
        ef_construction: 8,
        level_multiplier: 0.3,
        max_level: 3,
        rng_seed: u64::MAX,
    };
    let fixture = HnswFixture {
        distribution: VectorDistribution::Uniform,
        metadata: DistributionMetadata::Uniform { bound: 1.0 },
        vectors: vec![
            vec![-0.0, f32::from_bits(1)],
            vec![f32::MIN_POSITIVE, f32::from_bits(0x807f_ffff)],
            vec![0.1, f32::MAX],
        ],
        params: params.clone(),
    };
    let plan = MutationPlan {
        initial_population_hint: 1,
        operations: vec![
            MutationOperationSeed::Add { slot_hint: 7 },
            MutationOperationSeed::Delete { slot_hint: 9 },
            MutationOperationSeed::Reconfigure { params },
        ],
    };
    (fixture, plan)
}

pub(in super::super) fn bits(vectors: &[Vec<f32>]) -> Vec<Vec<u32>> {
    vectors
        .iter()
        .map(|row| row.iter().map(|value| value.to_bits()).collect())
        .collect()
}

#[test]
fn abandoned_scratch_directory_is_left_alone() {
    let outer = Scratch::new().expect("scratch");
    let dir = outer.open().expect("open");
    dir.create_dir("taken").expect("abandoned directory");
    dir.write("taken/cases.jsonl", "stale")
        .expect("stale record");
    let names = ["taken", "free"].map(str::to_owned);
    let inner = Scratch::create(&outer.0, names).expect("free name");
    assert!(inner.0.ends_with("free"), "{}", inner.0);
    assert!(inner.read(OUTCOME_FILE).is_err());
    let stale = dir.read_to_string("taken/cases.jsonl");
    assert_eq!(stale.expect("stale record"), "stale");
}

#[test]
fn recorded_input_reloads_bit_for_bit() {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    scratch.recorder().begin(&fixture, &plan).expect("record");
    let (loaded, loaded_plan) = load(&scratch.0).expect("reload");
    assert_eq!(bits(&loaded.vectors), bits(&fixture.vectors));
    assert_eq!(loaded.params, fixture.params);
    assert_eq!(format!("{loaded_plan:?}"), format!("{plan:?}"));
}

#[test]
fn case_after_a_failure_is_recorded_as_shrinking() {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    let recorder = scratch.recorder();
    let failed = recorder.evaluate(&fixture, &plan, || Err(TestCaseError::fail("broken")));
    assert!(failed.is_err());
    recorder
        .evaluate(&fixture, &plan, || Ok(()))
        .expect("later case passes");
    let flags: Vec<_> = scratch
        .read(OUTCOME_FILE)
        .expect("outcomes")
        .lines()
        .map(|line| {
            let case: serde_json::Value = serde_json::from_str(line).expect("one case");
            case.get("after_failure")
                .and_then(serde_json::Value::as_bool)
        })
        .collect();
    assert_eq!(flags, [Some(false), Some(true)]);
}

#[test]
fn interrupted_case_replays_and_marks_later_cases() {
    let scratch = Scratch::new().expect("scratch");
    let (mut fixture, plan) = case();
    fixture.vectors = vec![vec![0.0], vec![1.0], vec![2.0]];
    let recorder = scratch.recorder();
    recorder.begin(&fixture, &plan).expect("record");
    recorder.enter(Phase::Operation(2)).expect("phase");
    assert_eq!(scratch.phases(), ["saving input", "started", "operation 2"]);
    let evidence = scratch.read(LAST_CASE_FILE).expect("input");

    assert_eq!(
        replay(&scratch.0, REPLAY_LIMIT),
        Ok(ReplayReport {
            passed: REPLAY_ATTEMPTS,
            rejected: 0
        })
    );
    assert_eq!(scratch.read(LAST_CASE_FILE).expect("input"), evidence);
    assert!(
        scratch.read(OUTCOME_FILE).is_err(),
        "replay must not record"
    );

    assert!(recorder.begin(&fixture, &plan).expect("next case"));
}

/// The input cannot be replaced, which stops the recorder where a kill would.
#[test]
fn case_stopped_while_saving_its_input_does_not_keep_the_old_phase() {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    let recorder = scratch.recorder();
    recorder
        .evaluate(&fixture, &plan, || Ok(()))
        .expect("first case passes");
    assert_eq!(scratch.phases(), ["saving input", "started"]);
    let dir = scratch.open().expect("open");
    dir.remove_file(LAST_CASE_FILE).expect("remove");
    dir.create_dir(LAST_CASE_FILE).expect("block the input");

    recorder.begin(&fixture, &plan).expect_err("blocked");
    assert_eq!(scratch.phases(), ["saving input"]);

    dir.remove_dir(LAST_CASE_FILE).expect("unblock");
    assert!(
        recorder.begin(&fixture, &plan).expect("next case"),
        "the stopped case counts as interrupted"
    );
}

#[test]
fn evaluator_records_each_phase() {
    let scratch = Scratch::new().expect("scratch");
    let (mut fixture, plan) = case();
    fixture.vectors = vec![vec![0.0], vec![1.0], vec![2.0]];
    let recorder = scratch.recorder();
    recorder
        .evaluate(&fixture, &plan, || {
            run_mutation_property(&fixture, &plan, &recorder)
        })
        .expect("case passes");
    assert_eq!(
        scratch.phases(),
        [
            "saving input",
            "started",
            "build",
            "invariants bootstrap",
            "operation 0",
            "invariants 0",
            "operation 1",
            "invariants 1",
            "operation 2",
            "invariants 2",
        ]
    );
}

#[rstest]
#[case::passed(Ok(()), "passed")]
#[case::rejected(Err(TestCaseError::reject("unsuitable")), "rejected")]
#[case::failed(Err(TestCaseError::fail("broken")), "failed")]
fn outcome_is_recorded(#[case] result: TestCaseResult, #[case] label: &str) {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    let recorder = scratch.recorder();
    let returned = recorder.evaluate(&fixture, &plan, || result.clone());
    assert_eq!(format!("{returned:?}"), format!("{result:?}"));
    let line: serde_json::Value =
        serde_json::from_str(&scratch.read(OUTCOME_FILE).expect("outcomes")).expect("one line");
    assert_eq!(line.get("outcome"), Some(&label.into()));
    assert_eq!(line.get("after_failure"), Some(&false.into()));
    assert!(
        line.get("elapsed_us")
            .is_some_and(serde_json::Value::is_u64)
    );
    assert_eq!(
        recorder.begin(&fixture, &plan).expect("next case"),
        label == "failed"
    );
}

#[test]
fn panicking_case_is_recorded_as_failed() {
    let scratch = Scratch::new().expect("scratch");
    let (fixture, plan) = case();
    let recorder = scratch.recorder();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        recorder.evaluate(&fixture, &plan, || panic!("boom"))
    }));
    assert!(unwound.is_err());
    let outcomes = scratch.read(OUTCOME_FILE).expect("outcomes");
    assert!(outcomes.contains(r#""outcome":"failed""#), "{outcomes}");
}

#[rstest]
#[case::unset(None, None)]
#[case::empty(Some(""), None)]
#[case::set(Some("/records"), Some("/records"))]
fn directory_comes_from_the_environment(
    #[case] value: Option<&'static str>,
    #[case] expected: Option<&str>,
) {
    let mut env = MockEnv::new();
    env.expect_string()
        .withf(|key| key == CASE_RECORD_DIR_ENV_KEY)
        .return_once(move |_| value.map(str::to_owned));
    let recorder = CaseRecorder::from_env(&env);
    assert_eq!(
        recorder.directory.as_deref().map(Utf8Path::as_str),
        expected
    );
}

#[rstest]
#[case::directory_is_a_file("blocker", "")]
#[case::input_is_a_directory("", LAST_CASE_FILE)]
fn write_failure_fails_the_case(#[case] file: &str, #[case] subdirectory: &str) {
    let scratch = Scratch::new().expect("scratch");
    let dir = scratch.open().expect("open");
    let mut path = scratch.0.clone();
    if !file.is_empty() {
        dir.write(file, "").expect("blocking file");
        path.push(file);
    }
    if !subdirectory.is_empty() {
        dir.create_dir(subdirectory).expect("blocking directory");
    }
    let recorder = CaseRecorder::new(Some(path), Probes::SYSTEM);
    let (fixture, plan) = case();
    let result = recorder.evaluate(&fixture, &plan, || Ok(()));
    let message = format!("{result:?}");
    assert!(message.contains("case record: cannot"), "{message}");
}

#[rstest]
#[case::missing(None, "cannot read")]
#[case::malformed(Some("{\"vectors\": ["), "malformed")]
fn unreadable_record_fails_the_replay(#[case] content: Option<&str>, #[case] expected: &str) {
    let scratch = Scratch::new().expect("scratch");
    if let Some(text) = content {
        scratch
            .open()
            .and_then(|dir| dir.write(LAST_CASE_FILE, text))
            .expect("write");
    }
    let message = replay(&scratch.0, REPLAY_LIMIT).expect_err("replay must fail");
    assert!(message.contains(expected), "{message}");
}

#[test]
#[ignore = "manual replay of a recorded case; needs CHUTORO_HNSW_CASE_RECORD_DIR"]
fn replay_last_recorded_case() {
    let recorder = CaseRecorder::from_env(&DefaultEnv);
    let directory = recorder
        .directory
        .expect("set CHUTORO_HNSW_CASE_RECORD_DIR to the directory holding last-case.json");
    let file = replayed_file(&directory).expect("read the record directory");
    writeln!(
        io::stderr(),
        "replaying {directory}/{file} {REPLAY_ATTEMPTS} times. The graph may differ from the recorded \
         run (#570), so a pass does not clear the case."
    )
    .expect("stderr");
    let report = replay(&directory, REPLAY_LIMIT).expect("replayed case failed");
    writeln!(
        io::stderr(),
        "{} attempts passed, {} rejected",
        report.passed,
        report.rejected
    )
    .expect("stderr");
}
