# Changelog

## [0.5.0] - 2026-12-08
### Added
- Credible multi-sample benchmarks (BENCHMARKS_CREDIBLE.md)
- CLI end-to-end integration test
- Performance profiling script
- Packaging smoke test in CI

### Changed
- Version bumped to 0.5.0

### Fixed
- 2 pre-existing test failures resolved

## [0.4.0] - 2026-12-08
### Added
- FNO reduced-config scalability tests (100×100, 50×50)
- Parallel `generate_dataset` with `n_workers` parameter
- Unified 2D/3D `select_surrogate` with `dimension` and `nlayer` params
- MkDocs documentation site (tutorials + API reference)
- GPU smoke-test CI job (self-hosted, manual trigger)
- Empirical `select_surrogate` validation test
- Mixed-precision training support
- Multi-period transient simulation
- Architecture registry (`@register_arch`)
- Deep ensemble
- Physics-informed loss (PINN)
- Jupyter utilities
- DDP training scaffolding

## [0.3.0] - 2026-11
### Added
- FNO, FNO3D, LSTM architectures
- `select_surrogate` intelligent selection
- Adaptive rebase
- Ensemble uncertainty
- CLI (train, run, info)

## [0.2.0] - 2026-10
### Added
- CNN, U-Net, ResidualMLP architectures
- Base surrogate ABC
- SurrogateDataset
- Training loop

## [0.1.1] - 2026-09
### Added
- Initial MLP surrogate
- FloPyGroundwaterEnv
- Basic training/inference API
