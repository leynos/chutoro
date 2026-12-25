//! Extraction contract for edge harvest primitives.
//!
//! The inductive lemmas establish the ordered payload sequence and the shared
//! source and sequence. The edge count and the absence of self-edges then
//! follow from the expected payloads alone, without a second induction over
//! the extractor.

use vstd::prelude::*;

verus! {

use super::*;

proof fn lemma_payload_concat(a: Seq<CandidateEdgeSpec>, b: Seq<CandidateEdgeSpec>)
    ensures
        payloads(a + b) == payloads(a) + payloads(b),
{
    assert(payloads(a + b) =~= payloads(a) + payloads(b));
}

proof fn lemma_extract_from_layer(
    neighbours: Seq<NeighbourSpec>,
    source_node: NodeId,
    source_sequence: Sequence,
)
    ensures
        payloads(extract_from_layer(source_node, source_sequence, neighbours))
            == expected_layer(neighbours, source_node),
        edges_share_origin(
            extract_from_layer(source_node, source_sequence, neighbours),
            source_node,
            source_sequence,
        ),
    decreases neighbours.len(),
{
    let edges = extract_from_layer(source_node, source_sequence, neighbours);
    if neighbours.len() == 0 {
        assert(payloads(edges) =~= Seq::<(NodeId, Distance)>::empty());
    } else {
        let head = neighbours.first();
        let rest = neighbours.drop_first();
        lemma_extract_from_layer(rest, source_node, source_sequence);
        if head.id != source_node {
            let rest_edges = extract_from_layer(source_node, source_sequence, rest);
            let first_edge = CandidateEdgeSpec {
                source: source_node,
                target: head.id,
                distance: head.distance,
                sequence: source_sequence,
            };
            let prefix = Seq::<CandidateEdgeSpec>::empty().push(first_edge);
            assert(edges == prefix + rest_edges);
            lemma_payload_concat(prefix, rest_edges);
            assert(payloads(prefix) =~= seq![(head.id, head.distance)]);
        }
    }
}

proof fn lemma_extract_from_layers(
    layers: Seq<LayerPlanSpec>,
    source_node: NodeId,
    source_sequence: Sequence,
)
    ensures
        payloads(extract_from_layers(source_node, source_sequence, layers))
            == expected_plan(layers, source_node),
        edges_share_origin(
            extract_from_layers(source_node, source_sequence, layers),
            source_node,
            source_sequence,
        ),
    decreases layers.len(),
{
    let edges = extract_from_layers(source_node, source_sequence, layers);
    if layers.len() == 0 {
        assert(payloads(edges) =~= Seq::<(NodeId, Distance)>::empty());
    } else {
        let head = layers.first().neighbours;
        let rest = layers.drop_first();
        lemma_extract_from_layer(head, source_node, source_sequence);
        lemma_extract_from_layers(rest, source_node, source_sequence);
        lemma_payload_concat(
            extract_from_layer(source_node, source_sequence, head),
            extract_from_layers(source_node, source_sequence, rest),
        );
    }
}

/// Count and filter facts about the expected payloads of one layer.
proof fn lemma_expected_layer_shape(neighbours: Seq<NeighbourSpec>, source_node: NodeId)
    ensures
        expected_layer(neighbours, source_node).len() == count_non_self(neighbours, source_node),
        forall|i: int| 0 <= i < expected_layer(neighbours, source_node).len() ==>
            (#[trigger] expected_layer(neighbours, source_node)[i]).0 != source_node,
    decreases neighbours.len(),
{
    if neighbours.len() > 0 {
        lemma_expected_layer_shape(neighbours.drop_first(), source_node);
    }
}

/// Count and filter facts about the expected payloads of a plan.
proof fn lemma_expected_plan_shape(layers: Seq<LayerPlanSpec>, source_node: NodeId)
    ensures
        expected_plan(layers, source_node).len() == count_layers(layers, source_node),
        forall|i: int| 0 <= i < expected_plan(layers, source_node).len() ==>
            (#[trigger] expected_plan(layers, source_node)[i]).0 != source_node,
    decreases layers.len(),
{
    if layers.len() > 0 {
        lemma_expected_layer_shape(layers.first().neighbours, source_node);
        lemma_expected_plan_shape(layers.drop_first(), source_node);
    }
}

/// Proves the contract for extracting candidate edges from an insertion plan.
///
/// ## Example
/// ```text
/// If a plan has only self-neighbours, the extracted edges are empty.
/// ```
pub(super) proof fn lemma_extract_candidate_edges_invariants(
    plan: InsertionPlanSpec,
    source_node: NodeId,
    source_sequence: Sequence,
)
    ensures
        extract_plan_invariants(plan, source_node, source_sequence),
{
    let edges = extract_candidate_edges(source_node, source_sequence, plan);
    let expected = expected_plan(plan.layers, source_node);
    lemma_extract_from_layers(plan.layers, source_node, source_sequence);

    // Everything below follows from `payloads(edges) == expected`.
    lemma_expected_plan_shape(plan.layers, source_node);
    assert(edges.len() == payloads(edges).len());
    assert forall|i: int| 0 <= i < edges.len() implies
        (#[trigger] edges[i]).target != source_node by {
        assert(payloads(edges)[i] == expected[i]);
    }
}

} // verus!
