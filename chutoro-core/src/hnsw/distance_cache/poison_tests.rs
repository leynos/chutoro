//! Regression tests for poison recovery in the sharded distance cache.
//!
//! The cache recovers a poisoned LRU shard rather than propagating the poison,
//! because every mutation under that guard is atomic. These tests deliberately
//! poison the lock and prove both halves of that contract: the cached distance
//! survives, and the recovery emits one observable warning.

use std::{
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    time::{Duration, Instant},
};

use chutoro_test_support::tracing::{RecordingLayer, pin_callsite_interest};
use tracing::Level;
use tracing_subscriber::layer::SubscriberExt;

use super::*;
use crate::datasource::MetricDescriptor;

/// The resource field shared by every poison-recovery warning.
const RESOURCE: &str = "distance_cache.lru_shard";

/// The target every poison-recovery warning is emitted on.
const TARGET: &str = "chutoro::poison_recovery";

/// Poisons the single shard's usage lock by panicking while it is held.
fn poison_first_shard(cache: &DistanceCache) {
    let shard = cache
        .shards
        .first()
        .expect("a non-empty cache must own one LRU shard");
    let poisoned = catch_unwind(AssertUnwindSafe(|| {
        let _guard = shard
            .usage
            .lock()
            .expect("fresh shard lock must be available");
        panic!("poison the shard usage lock for this test");
    }));
    assert!(poisoned.is_err(), "the poisoning panic must unwind");
}

/// Looks up the cached pair, requiring a hit.
fn cached_distance(cache: &DistanceCache, metric: &MetricDescriptor) -> f32 {
    match cache.begin_lookup(metric, 0, 1) {
        LookupOutcome::Hit(value) => value,
        LookupOutcome::Miss(_) => panic!(
            "the cached distance must survive poison recovery; entries: {}",
            cache.entries.len()
        ),
    }
}

/// Caches one finite distance for the pair.
fn cache_pair(
    cache: &DistanceCache,
    metric: &MetricDescriptor,
    (left, right): (usize, usize),
    value: f32,
) {
    let miss = match cache.begin_lookup(metric, left, right) {
        LookupOutcome::Miss(miss) => miss,
        LookupOutcome::Hit(_) => panic!("a fresh pair must miss"),
    };
    cache
        .complete_miss(miss, value)
        .expect("the distance is finite");
}

/// Returns the canonical key for the pair.
fn key_for(metric: &MetricDescriptor, left: usize, right: usize) -> DistanceKey {
    DistanceKey::new(metric.clone(), left, right)
}

/// Counts the recovery warnings recorded by the capture layer.
fn recovery_warnings(layer: &RecordingLayer) -> usize {
    layer
        .events()
        .iter()
        .filter(|event| {
            event.level == Level::WARN
                && event.target == TARGET
                && event
                    .fields
                    .get("resource")
                    .is_some_and(|value| value == RESOURCE)
        })
        .count()
}

#[test]
fn distance_cache_poison_recovery_preserves_cached_entries() {
    let metric = MetricDescriptor::new("poison-test");
    let config = DistanceCacheConfig::new(NonZeroUsize::new(4).expect("capacity is non-zero"));
    let cache = DistanceCache::new(config);
    let miss = match cache.begin_lookup(&metric, 0, 1) {
        LookupOutcome::Miss(miss) => miss,
        LookupOutcome::Hit(_) => panic!("a fresh cache must miss"),
    };
    cache
        .complete_miss(miss, 1.5)
        .expect("the distance is finite");
    assert!(
        matches!(cache.begin_lookup(&metric, 0, 1), LookupOutcome::Hit(_)),
        "the fixture must cache the distance before poisoning the shard"
    );
    assert_eq!(cache.entries.len(), 1, "entry must exist before poisoning");

    poison_first_shard(&cache);
    assert_eq!(
        cache.entries.len(),
        1,
        "the entry must survive poisoning the shard"
    );
    assert!(
        cache
            .shards
            .first()
            .expect("the cache owns a shard")
            .usage
            .is_poisoned(),
        "the fixture must actually poison the shard"
    );

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let recovered =
        tracing::subscriber::with_default(subscriber, || cached_distance(&cache, &metric));

    assert_eq!(recovered, 1.5, "the cached distance must survive recovery");
    assert_eq!(
        recovery_warnings(&layer),
        1,
        "one poisoned cache must emit exactly one recovery warning; events: {:?}",
        layer.events()
    );

    // Every acquisition that recovers emits its own warning, so a second hit
    // on the still-poisoned shard adds a second record.
    let recovered_again = tracing::subscriber::with_default(
        tracing_subscriber::registry().with(layer.clone()),
        || cached_distance(&cache, &metric),
    );
    assert_eq!(recovered_again, 1.5);
    assert_eq!(
        recovery_warnings(&layer),
        2,
        "a second recovery must emit its own warning"
    );
}

#[test]
fn distance_cache_poison_recovery_removes_an_expired_entry() {
    let metric = MetricDescriptor::new("poison-expiry");
    let config = DistanceCacheConfig::new(NonZeroUsize::new(4).expect("capacity is non-zero"))
        .with_ttl(Some(Duration::from_secs(1)));
    let cache = DistanceCache::new(config);
    cache_pair(&cache, &metric, (0, 1), 1.5);

    let key = key_for(&metric, 0, 1);
    cache
        .entries
        .get_mut(&key)
        .expect("the fixture must cache the entry")
        .inserted = Instant::now()
        .checked_sub(Duration::from_secs(2))
        .expect("the clock must support a two-second step back");
    poison_first_shard(&cache);

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let outcome =
        tracing::subscriber::with_default(subscriber, || cache.begin_lookup(&metric, 0, 1));

    assert!(
        matches!(outcome, LookupOutcome::Miss(_)),
        "an expired entry must be removed after recovery"
    );
    assert_eq!(cache.entries.len(), 0, "the expired entry must be gone");
    assert_eq!(
        recovery_warnings(&layer),
        1,
        "expiry removal must emit one recovery warning"
    );
}

#[test]
fn distance_cache_poison_recovery_evicts_at_capacity() {
    let metric = MetricDescriptor::new("poison-eviction");
    let config = DistanceCacheConfig::new(NonZeroUsize::new(2).expect("capacity is non-zero"));
    let cache = DistanceCache::new(config);
    cache_pair(&cache, &metric, (0, 1), 1.0);
    cache_pair(&cache, &metric, (0, 2), 2.0);
    poison_first_shard(&cache);

    let _pin = pin_callsite_interest();
    let layer = RecordingLayer::default();
    let subscriber = tracing_subscriber::registry().with(layer.clone());
    let inserted = tracing::subscriber::with_default(subscriber, || {
        let miss = match cache.begin_lookup(&metric, 0, 3) {
            LookupOutcome::Miss(miss) => miss,
            LookupOutcome::Hit(_) => panic!("a new pair must miss"),
        };
        cache.complete_miss(miss, 3.0)
    });
    inserted.expect("the third distance is finite");

    assert!(
        matches!(cache.begin_lookup(&metric, 0, 1), LookupOutcome::Miss(_)),
        "the least-recently-used entry must be evicted after recovery"
    );
    assert!(
        matches!(cache.begin_lookup(&metric, 0, 3), LookupOutcome::Hit(_)),
        "the newest entry must survive the eviction"
    );
    assert_eq!(
        recovery_warnings(&layer),
        1,
        "the evicting insertion must emit one recovery warning"
    );
}
