//! Unit tests for the instruction-count policy.

use std::path::{Path, PathBuf};

use mockable::MockEnv;
use rstest::{fixture, rstest};
use tempfile::TempDir;

use super::{Tolerances, run_counts_with_env};
use crate::ci::benchmark_baseline::args::CountsArgs;
use crate::ci::benchmark_baseline::{BaselineError, BaselineVerdict, CaseClass, Outcome};

/// A Gungraun output directory and the paths a run of `counts` uses.
struct Sandbox {
    /// Root of the temporary tree.
    directory: TempDir,
}

impl Sandbox {
    /// The directory standing in for `GUNGRAUN_HOME`.
    fn home(&self) -> PathBuf {
        self.directory.path().join("gungraun")
    }

    /// The output directory of one benchmark.
    fn benchmark(&self, id: &str) -> PathBuf {
        self.home().join("crate/bench").join(id)
    }

    /// Write one summary as `gungraun-runner` 0.20 lays it out.
    fn summary(&self, id: &str, new: u64, old: Option<u64>) {
        self.summary_with_version(id, "7", (new, old));
    }

    /// Write one summary declaring `version`.
    fn summary_with_version(&self, id: &str, version: &str, counts: (u64, Option<u64>)) {
        let (new, old) = counts;
        let values = old.map_or_else(
            || serde_json::json!({ "new": new }),
            |reference| serde_json::json!({ "new": new, "old": reference }),
        );
        let summary = serde_json::json!({
            "version": version,
            "profiles": [{
                "tool": "Callgrind",
                "data": { "total": { "metrics": { "Ir": { "values": values } } } }
            }]
        });
        let directory = self.benchmark(id);
        std::fs::create_dir_all(&directory).expect("benchmark directory");
        std::fs::write(directory.join("summary.json"), summary.to_string()).expect("summary");
    }

    /// Leave only a reference baseline, as a removed benchmark does.
    fn reference_only(&self, id: &str) {
        let directory = self.benchmark(id);
        std::fs::create_dir_all(&directory).expect("benchmark directory");
        std::fs::write(directory.join("callgrind.x.out.base@ci_reference"), "").expect("baseline");
    }

    /// Run `counts` with a tolerance for each of `ids`.
    fn run(&self, ids: &[&str]) -> Result<BaselineVerdict, BaselineError> {
        let entries = ids
            .iter()
            .map(|id| format!("\"{id}\" = 0.01\n"))
            .collect::<Vec<_>>()
            .concat();
        let tolerances = self.directory.path().join("tolerances.toml");
        std::fs::write(
            &tolerances,
            format!("default = 0.01\n[benchmarks]\n{entries}"),
        )
        .expect("tolerances");
        let mut env = MockEnv::new();
        env.expect_string().returning(|_| None);
        run_counts_with_env(
            &CountsArgs {
                gungraun_home: self.home(),
                tolerances,
                verdict: self.directory.path().join("verdict.json"),
                reference_revision: Some("reference".to_owned()),
                current_revision: Some("current".to_owned()),
            },
            &env,
        )
    }
}

/// An empty sandbox.
#[fixture]
fn sandbox() -> Sandbox {
    Sandbox {
        directory: TempDir::new().expect("temporary directory"),
    }
}

#[rstest]
#[case::unchanged(1_000_000, Outcome::Pass, CaseClass::WithinNoise)]
#[case::at_the_tolerance(1_010_000, Outcome::Pass, CaseClass::WithinNoise)]
#[case::one_past_the_tolerance(1_010_001, Outcome::Regression, CaseClass::Regressed)]
#[case::faster(980_000, Outcome::Pass, CaseClass::Improved)]
fn a_change_is_judged_against_the_tolerance(
    sandbox: Sandbox,
    #[case] current: u64,
    #[case] outcome: Outcome,
    #[case] class: CaseClass,
) {
    sandbox.summary("group/kernel.a", current, Some(1_000_000));

    let verdict = sandbox.run(&["group/kernel.a"]).expect("counts");

    assert_eq!(verdict.outcome, outcome);
    assert_eq!(verdict.cases.first().map(|case| case.class), Some(class));
    assert_eq!(verdict.comparable_count, 1);
}

#[rstest]
fn new_and_removed_benchmarks_are_named_but_not_compared(sandbox: Sandbox) {
    sandbox.summary("group/kept.a", 10, Some(10));
    sandbox.summary("group/added.a", 10, None);
    sandbox.reference_only("group/kept.a");
    sandbox.reference_only("group/dropped.a");

    let verdict = sandbox
        .run(&["group/kept.a", "group/added.a"])
        .expect("counts");

    assert_eq!(verdict.outcome, Outcome::Pass);
    assert_eq!(
        verdict.unverified_ids(),
        vec!["group/added.a", "group/dropped.a"]
    );
}

#[rstest]
fn a_run_with_nothing_to_compare_is_not_a_pass(sandbox: Sandbox) {
    sandbox.summary("group/added.a", 10, None);

    let verdict = sandbox.run(&["group/added.a"]).expect("counts");

    assert_eq!(verdict.outcome, Outcome::Incomplete);
}

#[rstest]
#[case::unlisted(&[])]
#[case::stale(&["group/kernel.a", "group/gone.a"])]
fn tolerances_must_list_exactly_the_measured_benchmarks(sandbox: Sandbox, #[case] listed: &[&str]) {
    sandbox.summary("group/kernel.a", 10, Some(10));

    let error = sandbox.run(listed).expect_err("the lists differ");

    assert!(matches!(error, BaselineError::InstructionCounts { .. }));
}

#[rstest]
fn an_unknown_summary_version_is_incompatible(sandbox: Sandbox) {
    sandbox.summary_with_version("group/kernel.a", "8", (10, Some(10)));

    let error = sandbox.run(&["group/kernel.a"]).expect_err("schema 8");

    assert!(matches!(error, BaselineError::Schema { found: 8, .. }));
}

#[rstest]
fn an_empty_output_directory_is_an_error(sandbox: Sandbox) {
    std::fs::create_dir_all(sandbox.home()).expect("empty home");

    let error = sandbox.run(&[]).expect_err("no summaries");

    assert!(error.to_string().contains("summary.json"), "{error}");
}

#[rstest]
#[case::zero("default = 0.0\n[benchmarks]\n")]
#[case::unknown_key("default = 0.01\nspare = 1\n[benchmarks]\n")]
fn a_malformed_tolerance_file_is_rejected(sandbox: Sandbox, #[case] text: &str) {
    let path = sandbox.directory.path().join("bad.toml");
    std::fs::write(&path, text).expect("tolerances");

    assert!(Tolerances::read(&path).is_err());
}

#[test]
fn the_committed_tolerance_file_is_valid() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../chutoro-benches/instruction-tolerances.toml");

    let tolerances = Tolerances::read(&path).expect("the committed file must parse");

    assert!(tolerances.default_fraction() > 0.0);
}
