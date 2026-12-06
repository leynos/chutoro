//! Step definitions for the snapshot-reader behavioural scenarios.
//!
//! The steps are registered per test binary, so this module exists only
//! alongside the scenarios in `session_snapshot_bdd.rs`; the world, its
//! builders, and the assertion helpers stay in the parent module.

use rstest_bdd::StepResult;
use rstest_bdd_macros::{given, then, when};

use chutoro_core::ChutoroError;

use super::{
    BddStepError, SnapshotWorld, build_failable_session, build_world, expect_eq,
    expect_same_allocation,
};

#[given("a clustering session over {count:usize} points with min cluster size {min:usize}")]
fn sized_session(
    world: &mut SnapshotWorld,
    count: usize,
    min: usize,
) -> StepResult<(), BddStepError> {
    *world = build_world(count, min)?;
    Ok(())
}

#[given("a clustering session over a failable source")]
fn failable_session(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    *world = build_failable_session()?;
    Ok(())
}

#[given("a snapshot reader for the session")]
fn snapshot_reader_for_session(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    world.reader = Some(world.session_ref()?.snapshot_reader());
    Ok(())
}

#[when("I create a snapshot reader")]
fn create_snapshot_reader(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    world.reader = Some(world.session_ref()?.snapshot_reader());
    Ok(())
}

#[when("I append source indices {indices:string}")]
fn append_source_indices(world: &mut SnapshotWorld, indices: &str) -> StepResult<(), BddStepError> {
    let parsed = parse_indices(indices)?;
    world.last_error = world.session_mut()?.append(&parsed).err();
    Ok(())
}

/// Parses the comma-separated index list a scenario supplies.
fn parse_indices(indices: &str) -> StepResult<Vec<usize>, BddStepError> {
    if indices.trim().is_empty() {
        return Ok(Vec::new());
    }
    let parsed = indices
        .split(',')
        .map(str::trim)
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(parsed)
}

#[when("I refresh the session")]
fn refresh_session(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    world.session_mut()?.refresh()?;
    world.last_error = None;
    Ok(())
}

#[when("I attempt a refresh")]
fn attempt_refresh(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    world.last_error = world.session_mut()?.refresh().err();
    Ok(())
}

#[when("the source starts failing")]
fn source_starts_failing(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    let source = world
        .source
        .as_ref()
        .ok_or(BddStepError::Missing("a failable source"))?;
    source.fail();
    Ok(())
}

#[when("I clone the snapshot reader")]
fn clone_snapshot_reader(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    let clone = world.reader()?.clone();
    world.extra_readers.push(clone);
    Ok(())
}

#[when("I create a second snapshot reader")]
fn create_second_snapshot_reader(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    let reader = world.session_ref()?.snapshot_reader();
    world.extra_readers.push(reader);
    Ok(())
}

#[when("the reader holds its current snapshot")]
fn reader_holds_snapshot(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    world.held = Some(world.reader()?.snapshot());
    Ok(())
}

#[when("another thread reads the snapshot")]
fn another_thread_reads(world: &mut SnapshotWorld) -> StepResult<(), BddStepError> {
    let reader = world.reader()?.clone();
    let observation = std::thread::spawn(move || {
        let snapshot = reader.snapshot();
        (snapshot.version(), snapshot.label_slice().len())
    })
    .join()
    .map_err(|_| BddStepError::ReaderThread)?;
    world.thread_observation = Some(observation);
    Ok(())
}

#[when("I drop the session")]
fn drop_session(world: &mut SnapshotWorld) {
    world.session = None;
}

#[then("the reader sees version {version:u64} with {count:usize} labels")]
fn reader_sees(world: &SnapshotWorld, version: u64, count: usize) -> StepResult<(), BddStepError> {
    let snapshot = world.reader()?.snapshot();
    expect_eq("reader version", &snapshot.version(), &version)?;
    expect_eq("reader label count", &snapshot.label_slice().len(), &count)
}

#[then("the reader and the session return the same labels")]
fn reader_and_session_share_labels(world: &SnapshotWorld) -> StepResult<(), BddStepError> {
    let session_labels = world.session_ref()?.labels();
    let reader_labels = world.reader()?.snapshot().labels();
    expect_same_allocation(&session_labels, &reader_labels)
}

#[then("the session contains {count:usize} points")]
fn session_contains(world: &SnapshotWorld, count: usize) -> StepResult<(), BddStepError> {
    expect_eq(
        "session point count",
        &world.session_ref()?.point_count(),
        &count,
    )
}

#[then("the held snapshot has version {version:u64} with {count:usize} labels")]
fn held_snapshot_has(
    world: &SnapshotWorld,
    version: u64,
    count: usize,
) -> StepResult<(), BddStepError> {
    let held = world
        .held
        .as_ref()
        .ok_or(BddStepError::Missing("a held snapshot"))?;
    expect_eq("held snapshot version", &held.version(), &version)?;
    expect_eq(
        "held snapshot label count",
        &held.label_slice().len(),
        &count,
    )
}

#[then("all readers see version {version:u64} with {count:usize} labels")]
fn all_readers_see(
    world: &SnapshotWorld,
    version: u64,
    count: usize,
) -> StepResult<(), BddStepError> {
    world.expect_all_readers(version, count)
}

#[then("the thread saw version {version:u64} with {count:usize} labels")]
fn thread_saw(world: &SnapshotWorld, version: u64, count: usize) -> StepResult<(), BddStepError> {
    let observation = world
        .thread_observation
        .ok_or(BddStepError::Missing("a thread observation"))?;
    expect_eq("reader-thread observation", &observation, &(version, count))
}

#[then("the refresh is rejected")]
fn refresh_is_rejected(world: &SnapshotWorld) -> StepResult<(), BddStepError> {
    match world.last_error.as_ref() {
        Some(ChutoroError::DataSource { .. }) => Ok(()),
        Some(other) => Err(BddStepError::Mismatch {
            context: "the rejected refresh must be a data-source failure",
            observed: format!("{other:?}"),
            expected: "ChutoroError::DataSource".to_owned(),
        }),
        None => Err(BddStepError::Mismatch {
            context: "the refresh must be rejected",
            observed: "success".to_owned(),
            expected: "ChutoroError::DataSource".to_owned(),
        }),
    }
}
