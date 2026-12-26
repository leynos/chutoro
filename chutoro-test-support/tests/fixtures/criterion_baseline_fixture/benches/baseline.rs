//! Isolated Criterion fixture for the benchmark baseline end-to-end test.
//!
//! The fixture registers the identifier shapes the helper must handle: a
//! plain parameter, one containing a slash (which Criterion sanitizes to an
//! underscore in the directory name while keeping it in `full_id`), and one
//! containing `=`. The measured unit is a deterministic arithmetic loop scaled
//! by `CHUTORO_FIXTURE_SLOWDOWN`.
//!
//! Criterion here measures the work units the loop reports, not wall time. The
//! end-to-end tests assert verdicts, and timings taken on a loaded host can
//! move by more than any useful threshold between two runs. Counting units
//! keeps the whole Criterion path real (sampling, saved baselines and change
//! estimates) while the relative change depends only on the requested work.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use criterion::measurement::{Measurement, ValueFormatter};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

/// Work units completed by [`work`] since the process started.
static UNITS_DONE: AtomicU64 = AtomicU64::new(0);

/// Run a deterministic arithmetic loop with the requested number of units.
fn work(units: u64) -> u64 {
    let mut value = 1_u64;
    for index in 1..=units {
        value = value
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(index | 1);
    }
    UNITS_DONE.fetch_add(units, Ordering::Relaxed);
    value
}

/// Criterion measurement that counts completed work units.
struct WorkUnits;

impl Measurement for WorkUnits {
    type Intermediate = u64;
    type Value = u64;

    fn start(&self) -> u64 {
        UNITS_DONE.load(Ordering::Relaxed)
    }

    fn end(&self, start: u64) -> u64 {
        UNITS_DONE.load(Ordering::Relaxed) - start
    }

    fn add(&self, first: &u64, second: &u64) -> u64 {
        first + second
    }

    fn zero(&self) -> u64 {
        0
    }

    fn to_f64(&self, value: &u64) -> f64 {
        *value as f64
    }

    fn formatter(&self) -> &dyn ValueFormatter {
        &UnitFormatter
    }
}

/// Report values as unscaled work units.
struct UnitFormatter;

impl ValueFormatter for UnitFormatter {
    fn scale_values(&self, _typical: f64, _values: &mut [f64]) -> &'static str {
        "units"
    }

    fn scale_throughputs(
        &self,
        _typical: f64,
        _throughput: &Throughput,
        _values: &mut [f64],
    ) -> &'static str {
        "units"
    }

    fn scale_for_machines(&self, _values: &mut [f64]) -> &'static str {
        "units"
    }
}

/// Return the multiplier requested by the test environment.
fn slowdown() -> u64 {
    std::env::var("CHUTORO_FIXTURE_SLOWDOWN")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|value| *value > 0)
        .unwrap_or(1)
}

/// Return extra work units requested by the test environment.
fn extra_units() -> u64 {
    std::env::var("CHUTORO_FIXTURE_EXTRA_UNITS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

/// Register the fixture identifiers.
fn baseline(c: &mut Criterion<WorkUnits>) {
    let multiplier = slowdown();
    let extra = extra_units();
    let mut group = c.benchmark_group("fixture");
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(50));
    group.measurement_time(Duration::from_millis(250));

    for (name, parameter) in [
        ("alpha", "plain"),
        ("alpha", "with/slash"),
        ("beta", "n=1,eq=a"),
    ] {
        group.bench_with_input(
            BenchmarkId::new(name, parameter),
            &multiplier,
            |bencher, &scale| {
                bencher.iter(|| black_box(work(black_box(2_000 * scale + extra))));
            },
        );
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default().with_measurement(WorkUnits);
    targets = baseline
}
criterion_main!(benches);
