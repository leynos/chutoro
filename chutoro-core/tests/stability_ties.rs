//! End-to-end coverage for excess-of-mass stability ties.
//!
//! Integer-valued metrics, such as the Levenshtein distance used by the text
//! provider, routinely give a parent cluster exactly the same stability as the
//! sum of its children. The design selects the parent only when its stability
//! strictly exceeds the children's, so a tie must keep the separate groups.
//!
//! The whole crate is CPU-only: `ChutoroBuilder` reports `BackendUnavailable`
//! when the `cpu` feature is absent, so every fixture here is meaningless in a
//! build without it.

#![cfg(feature = "cpu")]

use std::{num::NonZeroUsize, sync::Arc};

use chutoro_core::{
    CandidateEdge, ChutoroBuilder, DataSource, DataSourceError, EdgeHarvest, HierarchyConfig,
    extract_labels_from_mst, parallel_kruskal,
};
use rstest::rstest;

/// Levenshtein distances between `apple`, `apply`, `apples`, `appel`,
/// `banana`, `bananas`, `bandana`, and `banane`, in that order.
const LEVENSHTEIN: [[u8; 8]; 8] = [
    [0, 1, 1, 2, 5, 6, 6, 4],
    [1, 0, 2, 2, 5, 6, 6, 5],
    [1, 2, 0, 2, 6, 5, 6, 5],
    [2, 2, 2, 0, 5, 6, 6, 5],
    [5, 5, 6, 5, 0, 1, 1, 1],
    [6, 6, 5, 6, 1, 0, 2, 2],
    [6, 6, 6, 6, 1, 2, 0, 2],
    [4, 5, 5, 5, 1, 2, 2, 0],
];

/// A pre-computed integer distance matrix exposed as a data source.
struct WordDistances {
    include_zebra: bool,
}

impl DataSource for WordDistances {
    fn len(&self) -> usize {
        if self.include_zebra { 9 } else { 8 }
    }

    fn name(&self) -> &'static str {
        "word-families"
    }

    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        if self.include_zebra && [i, j].contains(&8) {
            let other = if i == 8 { j } else { i };
            return [5.0, 5.0, 6.0, 5.0, 5.0, 6.0, 6.0, 6.0, 0.0]
                .get(other)
                .copied()
                .ok_or(DataSourceError::OutOfBounds { index: other });
        }
        let row = LEVENSHTEIN
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let value = row
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok(f32::from(*value))
    }
}

#[test]
fn integer_distance_ties_keep_word_families_apart() {
    let chutoro = ChutoroBuilder::new()
        .with_min_cluster_size(2)
        .build()
        .expect("a minimum cluster size of two is valid");

    let result = chutoro
        .run(&WordDistances {
            include_zebra: false,
        })
        .expect("the word-family matrix should cluster");

    let labels: Vec<u64> = result.assignments().iter().map(|id| id.get()).collect();
    assert_eq!(result.cluster_count(), 2);
    assert_eq!(labels, vec![0, 0, 0, 0, 1, 1, 1, 1]);
}

/// The ninth word would tip the stability score towards the whole dataset.
///
/// By default the families stay apart and `zebra` is noise. On request, the
/// whole dataset is one cluster, which `zebra` leaves before the families
/// separate, so it is still noise.
#[rstest]
#[case::families_by_default(false, &[0, 0, 0, 0, 1, 1, 1, 1, 2])]
#[case::one_cluster_on_request(true, &[0, 0, 0, 0, 0, 0, 0, 0, 1])]
fn zebra_is_noise_with_or_without_a_single_cluster(
    #[case] allow_single_cluster: bool,
    #[case] expected: &[usize],
) {
    let source = Arc::new(WordDistances {
        include_zebra: true,
    });
    let builder = ChutoroBuilder::new()
        .with_min_cluster_size(2)
        .with_allow_single_cluster(allow_single_cluster);

    let batch = builder.clone().build().expect("valid minimum");
    assert_eq!(batch.allow_single_cluster(), allow_single_cluster);
    let result = batch.run(source.as_ref()).expect("nine words");
    let batch_labels: Vec<_> = result.assignments().iter().map(|id| id.get()).collect();
    let expected_ids: Vec<_> = expected.iter().map(|&label| label as u64).collect();
    assert_eq!(batch_labels, expected_ids);

    let mut session = builder
        .build_session(Arc::clone(&source))
        .expect("valid minimum");
    assert_eq!(
        session.config().allow_single_cluster(),
        allow_single_cluster
    );
    session
        .append(&[0, 1, 2, 3, 4, 5, 6, 7, 8])
        .expect("every word is in the source");
    session.refresh().expect("nine words");
    assert_eq!(session.labels().as_ref(), expected);

    // Independent mutual-reachability tree for the same matrix.
    let harvest = EdgeHarvest::from_unsorted(vec![
        CandidateEdge::new(0, 1, 2.0, 0),
        CandidateEdge::new(0, 2, 2.0, 1),
        CandidateEdge::new(0, 3, 2.0, 2),
        CandidateEdge::new(4, 5, 2.0, 3),
        CandidateEdge::new(4, 6, 2.0, 4),
        CandidateEdge::new(4, 7, 2.0, 5),
        CandidateEdge::new(0, 7, 4.0, 6),
        CandidateEdge::new(0, 8, 5.0, 7),
    ]);
    let forest = parallel_kruskal(9, &harvest).expect("valid tree");
    let config = HierarchyConfig::new(NonZeroUsize::new(2).expect("positive"))
        .with_allow_single_cluster(allow_single_cluster);
    let labels = extract_labels_from_mst(9, forest.edges(), config).expect("valid hierarchy");
    assert_eq!(labels, expected);
}
