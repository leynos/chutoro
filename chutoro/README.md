# chutoro

*High-performance FISHDBC clustering in Rust.*

Chutoro finds clusters of arbitrary shape without being told how many to look
for. This crate is the single dependency to add: it re-exports
[`chutoro-core`](https://crates.io/crates/chutoro-core) and offers the bundled
data sources behind features.

## Quick start

```toml
[dependencies]
chutoro = "0.1.0-alpha1"
```

Tell Chutoro how far apart the items are, then run it:

```rust
use chutoro::{ChutoroBuilder, ChutoroError, DataSource, DataSourceError};

/// Readings along one axis; distance is the gap between two readings.
struct Readings(Vec<f32>);

impl DataSource for Readings {
    fn len(&self) -> usize { self.0.len() }
    fn name(&self) -> &str { "readings" }
    fn distance(&self, i: usize, j: usize) -> Result<f32, DataSourceError> {
        let a = self.0.get(i).ok_or(DataSourceError::OutOfBounds { index: i })?;
        let b = self.0.get(j).ok_or(DataSourceError::OutOfBounds { index: j })?;
        Ok((a - b).abs())
    }
}

fn main() -> Result<(), ChutoroError> {
    let readings = Readings(vec![1.0, 1.1, 1.2, 1.3, 8.0, 8.1, 8.2, 8.3]);

    let chutoro = ChutoroBuilder::new().with_min_cluster_size(3).build()?;
    let result = chutoro.run(&readings)?;

    assert_eq!(result.cluster_count(), 2);
    Ok(())
}
```

## Bundled data sources

Enable a feature to use a ready-made data source:

```toml
[dependencies]
chutoro = { version = "0.1.0-alpha1", features = ["dense", "text"] }
```

- `dense` adds `chutoro::dense`, for `f32` vectors from Parquet or Arrow.
- `text` adds `chutoro::text`, for UTF-8 text compared by Levenshtein distance.

The `cpu` (default), `metrics`, and `gpu` features match those of
`chutoro-core`.

## Learn more

- [Users' guide](https://github.com/leynos/chutoro/blob/main/docs/users-guide.md)
- [Changelog](https://github.com/leynos/chutoro/blob/main/CHANGELOG.md)

## Licence

ISC.
