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
    let document = include_str!("../../../../../tools/ci-telemetry/lanes.toml");
    let inventory = Inventory::parse(document).expect("repository inventory must parse");
    assert_eq!(inventory.lanes().count(), 4);
    assert_eq!(inventory.workflow.len(), 3);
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
