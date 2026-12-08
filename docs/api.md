# API Reference

Complete reference for all public modules in `flopy_surrogate`.

## Top-level exports

::: flopy_surrogate
    options:
      members:
        - SurrogateSimulator
        - AdaptiveRebaseSimulator
        - EnsembleSurrogate
        - select_surrogate
        - SurrogateDataset
        - TimeSeriesDataset
        - TimeSeriesSimulator
        - MLPHeadPredictor
        - ResidualMLP
        - CNNHeadPredictor
        - UNetHeadPredictor
        - FNOHeadPredictor
        - SpectralConv2d
        - FNO3DHeadPredictor
        - SpectralConv3d
        - LSTMSurrogate
        - BaseSurrogateModel

## Core

::: flopy_surrogate.core
    options:
      members:
        - SurrogateSimulator
        - AdaptiveRebaseSimulator
        - EnsembleSurrogate
        - select_surrogate
        - SurrogateDataset
        - TimeSeriesDataset
        - TimeSeriesSimulator

### SurrogateSimulator

::: flopy_surrogate.core.surrogate.SurrogateSimulator
    options:
      members:
        - train
        - predict
        - run
        - save
        - load

### AdaptiveRebaseSimulator

::: flopy_surrogate.core.adaptive_rebase.AdaptiveRebaseSimulator
    options:
      members:
        - run
        - total_rebases

### EnsembleSurrogate

::: flopy_surrogate.core.ensemble.EnsembleSurrogate

### select_surrogate

::: flopy_surrogate.core.select.select_surrogate

## Models

::: flopy_surrogate.models
    options:
      members:
        - BaseSurrogateModel
        - MLPHeadPredictor
        - ResidualMLP
        - CNNHeadPredictor
        - UNetHeadPredictor
        - FNOHeadPredictor
        - SpectralConv2d
        - FNO3DHeadPredictor
        - SpectralConv3d
        - LSTMSurrogate

### BaseSurrogateModel

::: flopy_surrogate.models.base.BaseSurrogateModel
    options:
      members:
        - forward
        - state_size
        - architecture_config

### MLPHeadPredictor

::: flopy_surrogate.models.mlp.MLPHeadPredictor

### ResidualMLP

::: flopy_surrogate.models.spatial.ResidualMLP

### CNNHeadPredictor

::: flopy_surrogate.models.spatial.CNNHeadPredictor

### UNetHeadPredictor

::: flopy_surrogate.models.spatial.UNetHeadPredictor

### FNOHeadPredictor

::: flopy_surrogate.models.fno.FNOHeadPredictor

### FNO3DHeadPredictor

::: flopy_surrogate.models.fno3d.FNO3DHeadPredictor

### LSTMSurrogate

::: flopy_surrogate.models.lstm.LSTMSurrogate

## Environment

::: flopy_surrogate.env
    options:
      members:
        - FloPyGroundwaterEnv
        - MF6FileEnv

### FloPyGroundwaterEnv

::: flopy_surrogate.env.flopy_env.FloPyGroundwaterEnv

### MF6FileEnv

::: flopy_surrogate.env.mf6_env.MF6FileEnv
