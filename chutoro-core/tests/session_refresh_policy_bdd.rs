//! Behavioural tests for count-triggered session refresh.
//!
//! These scenarios drive the public session API through `rstest-bdd` and
//! assert the published snapshot after appends and explicit refreshes.

use std::{
    num::{NonZeroUsize, TryFromIntError},
    sync::Arc,
};

use rstest::fixture;
use rstest_bdd::StepResult;
use rstest_bdd_macros::{given, scenario, then, when};

use chutoro_core::{
    ChutoroBuilder, ChutoroError, ClusteringSession, DataSource, DataSourceError, MetricDescriptor,
    SessionRefreshPolicy,
};

#[derive(Clone, Debug)]
struct RefreshSource(Vec<u16>);

impl DataSource for RefreshSource {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn name(&self) -> &'static str {
        "session-refresh-policy-bdd"
    }

    fn distance(&self, left: usize, right: usize) -> Result<f32, DataSourceError> {
        let a = self
            .0
            .get(left)
            .ok_or(DataSourceError::OutOfBounds { index: left })?;
        let b = self
            .0
            .get(right)
            .ok_or(DataSourceError::OutOfBounds { index: right })?;
        Ok(f32::from(a.abs_diff(*b)))
    }

    fn metric_descriptor(&self) -> MetricDescriptor {
        MetricDescriptor::new("session-refresh-policy-bdd:abs")
    }
}

/// Distinguish invalid scenario inputs from failed session operations.
#[derive(Debug, thiserror::Error)]
enum BddStepError {
    #[error("session operation failed: {0}")]
    Session(#[from] ChutoroError),
    #[error("scenario source length exceeds the fixture range: {0}")]
    SourceLength(#[from] TryFromIntError),
    #[error("refresh threshold must be non-zero")]
    ZeroThreshold,
}

struct RefreshWorld {
    session: ClusteringSession<RefreshSource>,
    last_error: Option<ChutoroError>,
}

fn build_world(len: usize, policy: SessionRefreshPolicy) -> StepResult<RefreshWorld, BddStepError> {
    let values = (0..u16::try_from(len)?).collect();
    let source = Arc::new(RefreshSource(values));
    let session = ChutoroBuilder::new()
        .with_min_cluster_size(1)
        .with_session_refresh_policy(policy)
        .build_session(source)?;
    Ok(RefreshWorld {
        session,
        last_error: None,
    })
}

#[fixture]
fn world() -> StepResult<RefreshWorld, BddStepError> {
    build_world(8, SessionRefreshPolicy::manual())
}

#[given("a session over {count:usize} points that refreshes every {threshold:usize} points")]
fn threshold_session(
    world: &mut RefreshWorld,
    count: usize,
    threshold: usize,
) -> StepResult<(), BddStepError> {
    let interval = NonZeroUsize::new(threshold).ok_or(BddStepError::ZeroThreshold)?;
    *world = build_world(
        count,
        SessionRefreshPolicy::manual().with_refresh_every_n(Some(interval)),
    )?;
    Ok(())
}

#[given("a session over {count:usize} points with the manual refresh policy")]
fn manual_session(world: &mut RefreshWorld, count: usize) -> StepResult<(), BddStepError> {
    *world = build_world(count, SessionRefreshPolicy::manual())?;
    Ok(())
}

#[when("the caller appends points {first:usize} to {last:usize}")]
fn append_range(
    world: &mut RefreshWorld,
    first: usize,
    last: usize,
) -> StepResult<(), BddStepError> {
    let indices = (first..=last).collect::<Vec<_>>();
    world.session.append(&indices)?;
    Ok(())
}

#[when("the caller appends points {a:usize}, {b:usize} and {c:usize}")]
fn append_with_gap(world: &mut RefreshWorld, a: usize, b: usize, c: usize) {
    world.last_error = world.session.append(&[a, b, c]).err();
}

#[when("the caller appends point {index:usize}")]
fn append_point(world: &mut RefreshWorld, index: usize) {
    world.last_error = world.session.append(&[index]).err();
}

#[when("the caller refreshes the session")]
fn refresh_session(world: &mut RefreshWorld) -> StepResult<(), BddStepError> {
    world.session.refresh()?;
    Ok(())
}

#[then("the snapshot version is {version:u64}")]
fn snapshot_version_is(world: &RefreshWorld, version: u64) {
    assert_eq!(world.session.snapshot_version(), version);
}

#[then("the labels cover {count:usize} points")]
fn labels_cover_points(world: &RefreshWorld, count: usize) {
    assert!(
        world.last_error.is_none(),
        "the last session operation must succeed"
    );
    assert_eq!(world.session.labels().len(), count);
}

#[then("the append fails with the invalid node id code")]
fn append_fails_with_invalid_node_id(world: &RefreshWorld) {
    assert!(matches!(
        world.last_error.as_ref(),
        Some(ChutoroError::CpuMstFailure { code, .. }) if code.as_ref() == "INVALID_NODE_ID"
    ));
}

#[then("the session holds {count:usize} points")]
fn session_holds_points(world: &RefreshWorld, count: usize) {
    assert_eq!(world.session.point_count(), count);
}

#[scenario(
    path = "tests/features/session_refresh_policy.feature",
    name = "Reaching the threshold publishes a snapshot"
)]
fn reaching_threshold_publishes(
    _world: StepResult<RefreshWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_refresh_policy.feature",
    name = "One large batch causes one refresh"
)]
fn large_batch_causes_one_refresh(
    _world: StepResult<RefreshWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_refresh_policy.feature",
    name = "The manual policy never refreshes from append"
)]
fn manual_policy_stays_manual(
    _world: StepResult<RefreshWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_refresh_policy.feature",
    name = "An explicit refresh restarts the count"
)]
fn explicit_refresh_restarts_count(
    _world: StepResult<RefreshWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}

#[scenario(
    path = "tests/features/session_refresh_policy.feature",
    name = "A failed automatic refresh keeps the points and is retried"
)]
fn failed_auto_refresh_is_retried(
    _world: StepResult<RefreshWorld, BddStepError>,
) -> StepResult<(), BddStepError> {
    Ok(())
}
