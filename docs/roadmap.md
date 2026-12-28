# Roadmap

> **Single source of truth:** all commitments, acceptance criteria and verification evidence are maintained in
> [`ROADMAP.md`](https://github.com/philipphoehn/FloPySurrogate/blob/main/ROADMAP.md).
> This page summarises the strategic ambition **Phase 8 – Towards a General-Purpose MODFLOW 6 Multi-Physics
> Surrogate Simulator** for readers of the published documentation.

All Phase 8 items are **strategic development directions**, not committed release items. They carry no delivery dates and no numerical performance targets.

## Conceptual input–output relationship

```
(model configuration, parameters, initial conditions, forcing conditions, time)
        →  complete physically meaningful simulation state
```

MODFLOW 6 remains the trusted physics-based reference; the surrogate approximates the physically meaningful state of supported MODFLOW 6 configurations rather than reproducing every internal solver operation.

## Strategic capabilities

| Item | Capability | Nature |
|---|---|---|
| R8.1 | Multi-variable, multi-physics state prediction | Scope definition of target state variables and derived fluxes |
| R8.2 | Generalisation across models and configurations | Transfer beyond a single simulation and its training configuration |
| R8.3 | Scenario-based transient simulation | Rapid scenario exploration with scientifically acceptable accuracy |
| R8.4 | Inverse modelling, optimisation and uncertainty quantification | Downstream applications enabled by the generalised architecture |
| R8.5 | Physical consistency and scientific validation | Cross-cutting requirement on R8.1–R8.4 |

Development follows the near-term → medium-term → long-term stages documented for each item in `ROADMAP.md`.

## Target state-variable coverage (R8.1)

Availability depends on the **active MODFLOW 6 models, packages and output configuration** of a simulation; not every
variable exists in every run.

| Domain | Targeted variables | Nature |
|---|---|---|
| Groundwater flow (GWF) | Hydraulic head, saturation and saturated thickness, storage, compaction/deformation, interbed drainage state, specific discharge | Head, storage and compaction are cell-centred states; specific discharge is derived and face-based |
| Groundwater–surface-water interaction | Lake stage and storage, stream stage and depth, multi-aquifer well heads | State internal to the active boundary packages |
| Unsaturated zone | Volumetric water content, degree of saturation, pressure head where represented, water storage | Column-wise vertical fields |
| Solute transport (GWT) | Dissolved, immobile and sorbed concentrations, total stored transport mass | Eulerian fields per chemical species; multiple species must be supported |
| Groundwater energy transport (GWE) | Fluid and solid-matrix temperature, thermal-energy storage | Additional transport state coupled to flow |
| Variable-density processes | Fluid density, fluid viscosity | Typically **derived**, not independent prognostic states |
| Particle tracking (PRT) | Particle positions, trajectories, travel-time information | **Lagrangian extension**, not a continuum field |

Derived fluxes, exchanges, budget quantities and conservation residuals are complementary **simulation outputs and
diagnostics**, not independent state variables.

## Scientific reliability

Computational acceleration must not come at the expense of scientific reliability:

- Variable-specific accuracy assessment, not a single aggregate error.
- Water, mass and energy conservation and physical-consistency checks.
- Uncertainty estimation and out-of-distribution detection.
- Validation against MODFLOW 6 reference simulations, including **unseen** model configurations and scenarios.

## Where the detail lives

Acceptance criteria, verification evidence, overlap with completed roadmap phases and the aspirational long-term
vision are documented only in
[`ROADMAP.md`](https://github.com/philipphoehn/FloPySurrogate/blob/main/ROADMAP.md).

Scientific reference: [MODFLOW 6 documentation](https://modflow6.readthedocs.io/) ·
[MODFLOW-ORG/modflow6](https://github.com/MODFLOW-ORG/modflow6) ·
[FloPy documentation](https://flopy.readthedocs.io/).
