//! Publish a classification verdict to GitHub step outputs.
//!
//! The workflow reads `outcome`, `comparable`, `regressed`, `stage`, and a
//! non-passing `reason` from `GITHUB_OUTPUT`. Keeping the mapping here, behind
//! an injected environment, lets it be unit-tested without a workflow run; the
//! binary only parses arguments and maps the result to an exit code.

use std::io::Write;
use std::path::Path;

use mockable::{DefaultEnv, Env};

use super::super::verdict::BaselineVerdict;
use super::super::{BaselineError, Outcome};

/// Append the classification outcome and counts to `GITHUB_OUTPUT` when set.
///
/// # Errors
///
/// Returns an error when `GITHUB_OUTPUT` names a file that cannot be opened or
/// appended to.
///
/// # Examples
///
/// ```no_run
/// use chutoro_test_support::ci::benchmark_baseline::runner::emit_github_output;
/// use chutoro_test_support::ci::benchmark_baseline::BaselineVerdict;
///
/// let verdict = BaselineVerdict::started("hnsw", 0.05);
/// emit_github_output(&verdict).expect("the step output must be writable");
/// ```
pub fn emit_github_output(verdict: &BaselineVerdict) -> Result<(), BaselineError> {
    emit_github_output_with_env(verdict, &DefaultEnv)
}

/// Append the classification outcome and counts to an injected `GITHUB_OUTPUT`.
///
/// An absent `GITHUB_OUTPUT` is not an error: the helper also runs outside the
/// workflow, where the step-output sink does not exist.
///
/// # Errors
///
/// Returns an error when `GITHUB_OUTPUT` names a file that cannot be opened or
/// appended to.
pub fn emit_github_output_with_env(
    verdict: &BaselineVerdict,
    env: &dyn Env,
) -> Result<(), BaselineError> {
    // `path_buf` keeps a non-Unicode path; `string` would silently skip the
    // step outputs the workflow consumes.
    let Some(path) = env.path_buf("GITHUB_OUTPUT") else {
        return Ok(());
    };
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|source| write_error(&path, source))?;

    let mut output = format!(
        "outcome={}\ncomparable={}\nregressed={}\nstage={}\n",
        verdict.outcome.as_str(),
        verdict.comparable_count,
        verdict.regressed_ids().len(),
        verdict.stage,
    );
    if verdict.outcome != Outcome::Pass {
        let reason = verdict.reason.clone().unwrap_or_default();
        output.push_str("reason=");
        output.push_str(&sanitize_output(&reason));
        output.push('\n');
    }
    file.write_all(output.as_bytes())
        .map_err(|source| write_error(&path, source))
}

/// Build the error for a step-output write failure.
fn write_error(path: &Path, source: std::io::Error) -> BaselineError {
    BaselineError::Write {
        path: path.to_path_buf(),
        source,
        remedy: "ensure GITHUB_OUTPUT names a writable file",
    }
}

/// Flatten a reason so it stays a single `GITHUB_OUTPUT` line.
fn sanitize_output(value: &str) -> String {
    value.replace(['\n', '\r'], " ")
}

#[cfg(test)]
mod tests {
    //! Unit tests for step-output publication.

    use std::path::PathBuf;

    use mockable::MockEnv;

    use super::emit_github_output_with_env;
    use crate::ci::benchmark_baseline::Outcome;
    use crate::ci::benchmark_baseline::verdict::{BaselineVerdict, NoComparison};

    /// Return a mock environment whose step-output sink is `path`.
    fn output_env(path: PathBuf) -> MockEnv {
        let mut env = MockEnv::new();
        env.expect_path_buf()
            .returning(move |key| (key == "GITHUB_OUTPUT").then(|| path.clone()));
        env
    }

    #[test]
    fn a_non_passing_verdict_records_its_flattened_reason() {
        let directory = tempfile::TempDir::new().expect("temporary directory");
        let path = directory.path().join("github-output");
        let env = output_env(path.clone());
        let verdict = BaselineVerdict::without_comparison(&NoComparison {
            bench: "hnsw",
            outcome: Outcome::NoReference,
            stage: "classify",
            reason: "first line\nsecond line",
            threshold: 0.05,
        });

        emit_github_output_with_env(&verdict, &env).expect("the step output must be written");

        let output = std::fs::read_to_string(path).expect("the step output must be readable");
        assert!(output.contains("outcome=no_reference\n"), "{output}");
        assert!(output.contains("stage=classify\n"), "{output}");
        assert!(
            output.contains("reason=first line second line\n"),
            "{output}"
        );
        assert!(output.contains("regressed=0\n"), "{output}");
    }

    #[test]
    fn an_absent_step_output_sink_is_not_an_error() {
        let mut env = MockEnv::new();
        env.expect_path_buf().returning(|_| None);
        let verdict = BaselineVerdict::started("hnsw", 0.05);

        emit_github_output_with_env(&verdict, &env)
            .expect("an absent step-output sink is normal outside the workflow");
    }
}
