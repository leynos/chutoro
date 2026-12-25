//! Downstream consumer fixture for the `chutoro` facade's feature surface.

use chutoro::{ChutoroBuilder, ChutoroError, DataSource, DataSourceError};

#[cfg(feature = "import-dense")]
use chutoro::dense::DenseMatrixProvider;
#[cfg(feature = "import-text")]
use chutoro::text::TextProvider;
#[cfg(feature = "import-cpu")]
use chutoro::{ClusteringSession, CpuHnsw};

/// Readings along one axis, to exercise the core re-exports in every case.
struct Readings(Vec<f32>);

impl DataSource for Readings {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn name(&self) -> &str {
        "readings"
    }
    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let a = self
            .0
            .get(i)
            .ok_or(DataSourceError::OutOfBounds { index: i })?;
        let b = self
            .0
            .get(j)
            .ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok((a - b).abs())
    }
}

/// Accepts any data source, so a provider proves it implements the core trait
/// that the facade re-exports.
fn assert_data_source<T: DataSource>() {}

fn main() -> Result<(), ChutoroError> {
    assert_data_source::<Readings>();
    #[cfg(feature = "import-dense")]
    assert_data_source::<DenseMatrixProvider>();
    #[cfg(feature = "import-text")]
    assert_data_source::<TextProvider>();
    #[cfg(feature = "import-cpu")]
    let _cpu_types: Option<(CpuHnsw, ClusteringSession<Readings>)> = None;

    ChutoroBuilder::new().build()?.run(&Readings(Vec::new()))?;
    Ok(())
}
