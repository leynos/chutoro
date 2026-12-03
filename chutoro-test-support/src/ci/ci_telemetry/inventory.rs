//! The inventory of paid lanes and the telemetry evidence each promises.
//!
//! `tools/ci-telemetry/lanes.toml` is the single source of truth the lane
//! capture, the collector, and the static workflow contract all read. This
//! module parses and validates it; it does not read the filesystem, so the
//! binary owns that boundary and the validation stays testable.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::schema::{
    CacheKind, MAX_DISK_CHECKPOINTS, MAX_FIELD_CHARS, SCHEMA_VERSION, is_display_name,
    is_identifier, is_workflow_file,
};

/// A workflow and the paid lanes it declares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workflow {
    /// Workflow file name, such as `ci.yml`.
    pub file: String,
    /// GitHub display name, which is what `workflow_run` matches.
    pub name: String,
    /// Paid lanes in this workflow.
    pub lane: Vec<Lane>,
}

/// One paid lane and the evidence it promises.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lane {
    /// Job identifier as reported by GitHub.
    pub job: String,
    /// Matrix axis whose value identifies an instance, if the job is a matrix.
    #[serde(default)]
    pub matrix_axis: Option<String>,
    /// Cache evidence the lane records.
    #[serde(default)]
    pub cache: CacheKind,
    /// Disk checkpoint names the lane records.
    #[serde(default)]
    pub disk_checkpoints: Vec<String>,
}

impl Lane {
    /// Return the matrix axis, or `none` for a non-matrix lane.
    #[must_use]
    pub fn matrix_axis(&self) -> &str {
        self.matrix_axis.as_deref().unwrap_or("none")
    }
}

/// The parsed and validated lane inventory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inventory {
    /// Schema version of this file.
    pub schema_version: u32,
    /// Workflows carrying paid lanes.
    pub workflow: Vec<Workflow>,
}

/// A problem with the inventory document.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InventoryError {
    /// The document is not valid TOML for this schema.
    #[error("the lane inventory is not valid TOML: {0}")]
    Toml(String),
    /// The schema version is not the one this binary understands.
    #[error("the lane inventory schema version is {found}, expected {expected}")]
    SchemaVersion {
        /// Version read from the document.
        found: u32,
        /// Version this binary writes and reads.
        expected: u32,
    },
    /// The document declares no workflows or no lanes.
    #[error("the lane inventory must declare at least one workflow and one lane")]
    Empty,
    /// A workflow file name is not a bounded YAML file name.
    #[error("the lane inventory names an invalid workflow file {0:?}")]
    WorkflowFile(String),
    /// A workflow display name is not bounded.
    #[error("the lane inventory names an invalid workflow display name {0:?}")]
    WorkflowName(String),
    /// Two workflows share a file name.
    #[error("the lane inventory repeats workflow file {0:?}")]
    DuplicateWorkflowFile(String),
    /// Two workflows share a display name.
    #[error("the lane inventory repeats workflow name {0:?}")]
    DuplicateWorkflowName(String),
    /// A lane job identifier is not bounded.
    #[error("the lane inventory names an invalid job {0:?}")]
    Job(String),
    /// Two lanes share a workflow and job.
    #[error("the lane inventory repeats {workflow}:{job}")]
    DuplicateLane {
        /// Workflow file name.
        workflow: String,
        /// Job identifier.
        job: String,
    },
    /// A matrix axis is not bounded.
    #[error("the lane inventory names an invalid matrix axis {0:?}")]
    MatrixAxis(String),
    /// A disk checkpoint is not bounded or is repeated.
    #[error("the lane inventory names an invalid disk checkpoint {0:?}")]
    DiskCheckpoint(String),
    /// The document declares too many lanes.
    #[error("the lane inventory declares {0} lanes, which exceeds the bound")]
    TooManyLanes(usize),
}

impl Inventory {
    /// Parse and validate an inventory document.
    ///
    /// # Errors
    ///
    /// Returns [`InventoryError`] when the document is not TOML, declares a
    /// duplicate coordinate, or names a value outside its bound.
    ///
    /// # Examples
    ///
    /// ```
    /// use chutoro_test_support::ci::ci_telemetry::inventory::Inventory;
    ///
    /// let document = r#"
    /// schema_version = 1
    ///
    /// [[workflow]]
    /// file = "ci.yml"
    /// name = "CI"
    ///
    /// [[workflow.lane]]
    /// job = "build-test"
    /// "#;
    /// let inventory = Inventory::parse(document).expect("inventory must parse");
    /// assert_eq!(inventory.lanes().count(), 1);
    /// ```
    pub fn parse(document: &str) -> Result<Self, InventoryError> {
        let parsed: Self =
            toml::from_str(document).map_err(|error| InventoryError::Toml(error.to_string()))?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Validate the document's bounds and uniqueness.
    fn validate(&self) -> Result<(), InventoryError> {
        self.validate_header()?;
        self.validate_workflows()
    }

    /// Validate the schema version and the workflow count bounds.
    fn validate_header(&self) -> Result<(), InventoryError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(InventoryError::SchemaVersion {
                found: self.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        let lane_count: usize = self
            .workflow
            .iter()
            .map(|workflow| workflow.lane.len())
            .sum();
        if lane_count == 0 {
            return Err(InventoryError::Empty);
        }
        if lane_count > 64 {
            return Err(InventoryError::TooManyLanes(lane_count));
        }
        Ok(())
    }

    /// Validate each workflow and every lane it declares.
    fn validate_workflows(&self) -> Result<(), InventoryError> {
        let mut files = Vec::new();
        let mut names = Vec::new();
        let mut coordinates = Vec::new();
        for workflow in &self.workflow {
            register_workflow(workflow, &mut files, &mut names)?;
            for lane in &workflow.lane {
                validate_lane(workflow, lane, &mut coordinates)?;
            }
        }
        Ok(())
    }

    /// Iterate over every lane with its workflow file and display name.
    pub fn lanes(&self) -> impl Iterator<Item = (&Workflow, &Lane)> {
        self.workflow
            .iter()
            .flat_map(|workflow| workflow.lane.iter().map(move |lane| (workflow, lane)))
    }

    /// Return the workflow whose display name is `name`.
    #[must_use]
    pub fn workflow_by_name(&self, name: &str) -> Option<&Workflow> {
        self.workflow.iter().find(|workflow| workflow.name == name)
    }

    /// Return the lane for a workflow file and job identifier.
    #[must_use]
    pub fn lane(&self, workflow_file: &str, job: &str) -> Option<&Lane> {
        self.workflow
            .iter()
            .find(|workflow| workflow.file == workflow_file)
            .and_then(|workflow| workflow.lane.iter().find(|lane| lane.job == job))
    }
}

/// Validate one workflow's names and record them for duplicate detection.
fn register_workflow(
    workflow: &Workflow,
    files: &mut Vec<String>,
    names: &mut Vec<String>,
) -> Result<(), InventoryError> {
    if !is_workflow_file(&workflow.file) {
        return Err(InventoryError::WorkflowFile(workflow.file.clone()));
    }
    if !is_display_name(&workflow.name) {
        return Err(InventoryError::WorkflowName(workflow.name.clone()));
    }
    if files.contains(&workflow.file) {
        return Err(InventoryError::DuplicateWorkflowFile(workflow.file.clone()));
    }
    if names.contains(&workflow.name) {
        return Err(InventoryError::DuplicateWorkflowName(workflow.name.clone()));
    }
    files.push(workflow.file.clone());
    names.push(workflow.name.clone());
    Ok(())
}

/// Validate one lane and record its coordinate for duplicate detection.
fn validate_lane(
    workflow: &Workflow,
    lane: &Lane,
    coordinates: &mut Vec<(String, String)>,
) -> Result<(), InventoryError> {
    validate_job(lane)?;
    validate_matrix_axis(lane)?;
    validate_disk_checkpoints(lane)?;
    register_coordinate(workflow, lane, coordinates)
}

/// Validate the lane's job identifier.
fn validate_job(lane: &Lane) -> Result<(), InventoryError> {
    if is_identifier(&lane.job) {
        return Ok(());
    }
    Err(InventoryError::Job(lane.job.clone()))
}

/// Validate the optional matrix axis.
fn validate_matrix_axis(lane: &Lane) -> Result<(), InventoryError> {
    let Some(axis) = &lane.matrix_axis else {
        return Ok(());
    };
    if axis == "none" {
        return Err(InventoryError::MatrixAxis(axis.clone()));
    }
    if !is_identifier(axis) {
        return Err(InventoryError::MatrixAxis(axis.clone()));
    }
    Ok(())
}

/// Validate the disk checkpoints: bounded, unique, and not the sentinel.
fn validate_disk_checkpoints(lane: &Lane) -> Result<(), InventoryError> {
    if lane.disk_checkpoints.len() > MAX_DISK_CHECKPOINTS {
        return Err(InventoryError::DiskCheckpoint(format!(
            "{} checkpoints",
            lane.disk_checkpoints.len()
        )));
    }
    let mut seen = Vec::new();
    for checkpoint in &lane.disk_checkpoints {
        if !is_bounded_checkpoint(checkpoint) {
            return Err(InventoryError::DiskCheckpoint(checkpoint.clone()));
        }
        if checkpoint == "none" {
            return Err(InventoryError::DiskCheckpoint(checkpoint.clone()));
        }
        if seen.contains(checkpoint) {
            return Err(InventoryError::DiskCheckpoint(checkpoint.clone()));
        }
        seen.push(checkpoint.clone());
    }
    Ok(())
}

/// Report whether a checkpoint is an identifier within the field bound.
fn is_bounded_checkpoint(value: &str) -> bool {
    if !is_identifier(value) {
        return false;
    }
    value.chars().count() <= MAX_FIELD_CHARS
}

/// Record the lane coordinate, rejecting a duplicate.
fn register_coordinate(
    workflow: &Workflow,
    lane: &Lane,
    coordinates: &mut Vec<(String, String)>,
) -> Result<(), InventoryError> {
    let coordinate = (workflow.file.clone(), lane.job.clone());
    if coordinates.contains(&coordinate) {
        return Err(InventoryError::DuplicateLane {
            workflow: workflow.file.clone(),
            job: lane.job.clone(),
        });
    }
    coordinates.push(coordinate);
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Tests for the inventory parser.

    use super::*;

    const MINIMAL: &str = r#"
schema_version = 1

[[workflow]]
file = "ci.yml"
name = "CI"

[[workflow.lane]]
job = "build-test"
cache = "sccache"
disk_checkpoints = ["start", "end"]
"#;

    #[test]
    fn a_minimal_inventory_parses() {
        let inventory = Inventory::parse(MINIMAL).expect("inventory must parse");
        let lane = inventory
            .lane("ci.yml", "build-test")
            .expect("lane must exist");
        assert_eq!(lane.cache, CacheKind::Sccache);
        assert_eq!(lane.matrix_axis(), "none");
        assert_eq!(lane.disk_checkpoints, ["start", "end"]);
    }

    #[test]
    fn the_repository_inventory_parses() {
        let document = include_str!("../../../../tools/ci-telemetry/lanes.toml");
        let inventory = Inventory::parse(document).expect("repository inventory must parse");
        assert_eq!(inventory.lanes().count(), 7);
        assert_eq!(inventory.workflow.len(), 5);
    }

    #[rstest::rstest]
    #[case(
        "schema_version = 2\nworkflow = []\n",
        InventoryError::SchemaVersion {
            found: 2,
            expected: 1
        }
    )]
    #[case("schema_version = 1\nworkflow = []\n", InventoryError::Empty)]
    fn invalid_documents_are_rejected(#[case] document: &str, #[case] expected: InventoryError) {
        assert_eq!(
            Inventory::parse(document).expect_err("document must be rejected"),
            expected
        );
    }

    #[test]
    fn duplicate_coordinates_are_rejected() {
        let document = format!("{MINIMAL}\n[[workflow.lane]]\njob = \"build-test\"\n");
        assert!(matches!(
            Inventory::parse(&document),
            Err(InventoryError::DuplicateLane { .. })
        ));
    }

    #[test]
    fn duplicate_workflow_names_are_rejected() {
        let document = format!(
            "{MINIMAL}\n[[workflow]]\nfile = \"kani-pr.yml\"\nname = \"CI\"\n\n[[workflow.lane]]\njob = \"kani\"\n"
        );
        assert!(matches!(
            Inventory::parse(&document),
            Err(InventoryError::DuplicateWorkflowName(_))
        ));
    }

    #[test]
    fn an_invalid_disk_checkpoint_is_rejected() {
        let document = MINIMAL.replace("[\"start\", \"end\"]", "[\"start\", \"start\"]");
        assert!(matches!(
            Inventory::parse(&document),
            Err(InventoryError::DiskCheckpoint(_))
        ));
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let document = MINIMAL.replace("job = \"build-test\"", "job = \"build-test\"\nunknown = 1");
        assert!(matches!(
            Inventory::parse(&document),
            Err(InventoryError::Toml(_))
        ));
    }
}
