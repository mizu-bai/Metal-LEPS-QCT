# Metal-LEPS-QCT

A minimal, physically grounded quasi-classical trajectory (QCT) teaching library for
Apple Silicon GPUs. It simulates three-atom `A + BC` collisions (the demo system is
`H + H2`) on a London–Eyring–Polanyi–Sato (LEPS) potential energy surface, with all
molecular dynamics running in Metal compute kernels and all quantization and analysis
running on the CPU in `Double` precision.

The package is deliberately small: no external dependencies, one reusable library
product (`LEPSQCTCore`), a seeded command-line driver, a plotting tool, and a test
suite that cross-validates every numerical layer against analytic oracles.

## Requirements

- macOS 13 or later on Apple Silicon (a Metal-capable GPU)
- A Swift 6.1+ toolchain (Xcode 16.3+ or a matching open-source toolchain)
- Xcode command line tools (`xcrun metal` / `xcrun metallib` compile the shaders)

## Quickstart

```sh
swift build
swift test

# 10,000 trajectories, disk-uniform impact parameters -> integral cross section
swift run Metal-LEPS-QCT

# fixed-b opacity function point: head-on collisions only
swift run Metal-LEPS-QCT --b 0.0

# rotating BC reactant (J = 5), reproducible seed
swift run Metal-LEPS-QCT --J 5 --seed 42

# validation figures (writes qct_validation.png, dvr_wkb_comparison.png,
# and bmax_convergence.png)
swift run PlotTool
```

Two runs with identical flags and `--seed` produce bit-for-bit identical output:
each trajectory derives its own `SplitMix64` stream from `(seed, trajectoryIndex)`,
so results never depend on thread scheduling.

## CLI Options

| Flag | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--trajectories` | `Int` | `10000` | Number of trajectories |
| `--seed` | `UInt64` | `42` | Sampling seed for reproducible runs |
| `--v` | `Int` | `0` | BC vibrational quantum number |
| `--J` | `Double` | `0.0` | BC rotational quantum number |
| `--energy` | `Double` | `60.0` | Collision energy (kJ/mol) |
| `--b` | `Double` | — | Fixed impact parameter (Å); excludes `--b-max` |
| `--b-max` | `Double` | `1.5`* | Disk-uniform sampling over `[0, b_max]` (Å) |
| `--separation` | `Double` | `10.0` | Initial A–BC separation (Å) |
| `--dt` | `Float` | `0.1` | Integration time step (fs) |
| `--steps` | `UInt32` | `10000` | Maximum integration steps |
| `-h`, `--help` | — | — | Print usage and exit |

\* Applied when neither `--b` nor `--b-max` is given. Unknown flags, missing values,
invalid numbers, and the mutually exclusive `--b` + `--b-max` pair print a message to
stderr and exit with status 1.

The driver prints a quantization summary (DVR vs. WKB energies and turning points,
plus the analytic bare-Morse oracle at `J = 0`), the run parameters, the five channel
counts, the reaction probability over resolved trajectories, the integral cross
section `sigma(E) +/- SE` when disk-uniform sampling is active, and batched
conservation diagnostics (`Max |dE|`, `RMS dE`, `Max |dP|`, `Max |dL|`).

## Package Architecture

| Target | Role |
| --- | --- |
| `LEPSQCTCore` | Reusable library product: LEPS potential, Velocity Verlet integrator, DVR/WKB solvers, initial-state sampler, trajectory analysis, typed errors |
| `MetalCompilePlugin` | SwiftPM build-tool plugin that compiles the `.metal` shaders |
| `Metal-LEPS-QCT` | Seeded command-line QCT driver (zero external dependencies) |
| `PlotTool` | Swift Charts figures: WKB levels on the Morse curve, sampled bond-length histograms vs. microcanonical theory, DVR/WKB comparison, GPU opacity `P(b)` and `b_max` cross-section convergence |
| `Metal-LEPS-QCTTests` | swift-testing suites: quantization oracles, GPU physics, API safety, QCT observables |

**Shader compilation.** Under plain `swift build`, SwiftPM only copies raw `.metal`
sources into the resource bundle. `MetalCompilePlugin` therefore compiles each
`.metal` file to `.air` with `xcrun metal` and archives them into a target-unique
`LEPSQCTCore.metallib` with `xcrun metallib`; the unique name avoids collisions with
another target's `default.metallib`. Xcode compiles shaders itself into
`default.metallib` and does not need the plugin output. `MetalLibraryLoader` tries the
plugin library in `Bundle.module` first, then the Xcode default library.

## Units

Two unit systems coexist, connected by the constants in `AtomicUnits.swift`:

| Quantity | Atomic units (CPU quantization) | Simulation units (GPU dynamics) |
| --- | --- | --- |
| Length | bohr (`a0`) | Å |
| Mass | electron mass `m_e` | amu |
| Time | a.u. (`hbar / E_h` ≈ 0.0242 fs) | fs |
| Energy | Hartree | kJ/mol |
| Momentum | a.u. | amu·Å/fs |

Conversions used: `1 Å = 1.88972612 bohr`, `1 amu = 1822.888485 m_e`,
`1 fs = 41.3413745758 a.u.`, `1 Hartree = 2625.50 kJ/mol`.

**Derivation of `kUnitFactor = 1e-4`.** The GPU kernels take forces in kJ/mol/Å and
masses in amu, but integrate positions in Å and time in fs. The natural energy unit
of that mechanical system is

```
1 amu·Å²/fs² = (1e-3 kg/mol) · (1e-10 m)² / (1e-15 s)²
             = 1e7 J/mol = 1e4 kJ/mol
```

where `1 amu × N_A = 1 g/mol` exactly. Hence `1 kJ/mol = 1e-4 amu·Å²/fs²`, and the
kernels convert acceleration with `a = F / m * kUnitFactor` and momentum kicks with
`dp = F * dt * kUnitFactor`. The same factor appears on the CPU as `* 1.0e4` when
kinetic energies in amu·Å²/fs² are reported in kJ/mol.

## Physics & Algorithms

### LEPS potential

Each pair `(i, j)` carries a Morse curve `E_M(r)` and an anti-Morse curve
`E_A(r) = ½ De (e^{-2αx} + 2 e^{-αx})`, `x = r - r_e`, combined with the Sato
parameter `S` through `δ = (1 - S)/(1 + S)`:

```
Q = ½ (E_M + δ E_A)      (Coulomb integral)
J = ½ (E_M - δ E_A)      (exchange integral)

V_LEPS = Q_AB + Q_BC + Q_AC
         - sqrt(½ [(J_AB - J_BC)² + (J_BC - J_AC)² + (J_AB - J_AC)²])
```

With the spectator atom at infinity its two pair integrals vanish, so
`V_LEPS → Q_BC - |J_BC|`. For `δ > 0` the exchange integral is negative in the well
(`J_BC < 0`), giving `Q_BC + J_BC = E_M`: the exact diatomic Morse limit, which the
GPU tests verify against the analytic curve. The demo uses one shared
`LEPSParameters` set for all three pairs (homonuclear `H + H2`, `S = 0.106`).

### Bound-state quantization

Two independent solvers quantize the BC diatom in atomic units:

- **Colbert–Miller sine DVR** (`dvrSolve`): uniform interior-point grid with
  Dirichlet boundaries one spacing outside the grid; the centrifugal term uses
  `J(J+1) / (2 μ r²)`; diagonalization via LAPACK `dsyev`.
- **Langer WKB** (`wkbSolve`): solves
  `∫ sqrt(2 μ (E - V_eff)) dr = π (v + ½)` on the Langer-corrected effective
  potential, which replaces `J(J+1)` with `(J + ½)²` to fix the turning-point
  behavior. Turning points are bracketed by Brent's method; a barrier-aware
  cosine-spaced energy scan (dense at the well bottom and near the ceiling)
  brackets the target level even when a centrifugal barrier makes `V_eff`
  non-unimodal. The quadrature uses Gauss–Chebyshev nodes that remove the
  square-root singularity at the turning points analytically.

**The `1 / (8 μ r²)` embedding offset.** Since `(J + ½)² - J(J+1) = ¼`, the Langer
centrifugal term exceeds the physical one by exactly `1 / (8 μ r²)` (Hartree, atomic
units). The 3D Cartesian embedding assigns the rigid-rotor angular momentum
`L = sqrt(J(J+1))` and the GPU dynamics use the bare LEPS surface with no centrifugal
term at all, so embedded diatomic internal energies sit below the WKB shell by that
offset. The sampling tests verify this identity point by point.

### Initial-state sampling

`InitialStateSampler.prepare` builds a microcanonical ensemble on the Langer WKB
energy shell:

- **Angle-variable CDF**: with `r(θ) = r_mid + r_diff cos θ`, `θ ∈ [0, π]`, the
  classical radial density `P(r) ~ 1/|v(r)|` becomes
  `P(θ) ~ sin θ / sqrt(E - V_eff(r(θ)))`, which is finite at the turning points.
  A normalized trapezoidal CDF is inverted by binary search; the radial momentum
  sign is drawn with equal probability.
- **Isotropic orientation**: the bond axis is uniform on the sphere
  (`cos θ` uniform, `φ` uniform). For `J > 0` the rotation-plane normal is sampled
  isotropically via a deterministic orthonormal basis perpendicular to the bond
  axis plus a uniform plane angle — never degenerate, never cube-rejection biased.
- **Collision geometry**: atom A starts at `initialSeparation` along `z` with a
  random azimuth for the impact parameter; the whole system is boosted to the
  center-of-mass frame.
- **Impact parameters**: `.fixed(b)` for opacity-function points, or
  `.diskUniform(bMax)` drawing `b = b_max sqrt(u)` so trajectories cover the
  collision disk uniformly (`P(b) = 2b / b_max²`). The integral cross section is
  then `sigma(E) = π b_max² P_r` with binomial standard error
  `π b_max² sqrt(P_r (1 - P_r) / N)`.

### GPU dynamics and analysis

- **Velocity Verlet** with Kahan-compensated position summation, one dispatch per
  batch so the compensation spans the whole trajectory; forces are analytic LEPS
  derivatives with a net-force correction enforcing Newton's third law.
- **Fragment-aware early sealing**: a trajectory stops integrating once its outcome
  can no longer change — either all pairs are beyond `kSealedDistance = 10 Å` and
  receding (three-body breakup), or a spectator is beyond 10 Å from, and receding
  from, a pair whose Morse internal energy (relative kinetic + Morse) is negative
  (bound atom + diatom channel). A close but unbound pair never seals prematurely.
- **Asymptotic classification** (`classifyTrajectory`, CPU, `Double`): five channels
  `A + BC`, `AB + C`, `AC + B`, `A + B + C`, and unresolved/complex, using a 5 Å
  separation cutoff, recession tests, and negative pair internal energy. At most one
  atom + diatom partition can match, so check order introduces no bias.
- **Conservation diagnostics** (`evaluateConservationStats`): two batched GPU energy
  dispatches (initial and final) plus `Double` kinetic energies and momentum sums
  yield `Max |dE|`, `RMS dE`, `Max |dP|`, and `Max |dL|` over the ensemble.

### Precision & scope

GPU integration runs in `float32` (energy noise ~1e-4 kJ/mol at these magnitudes);
quantization, sampling tables, classification, and conservation analysis run in
`Double`. This is a classical teaching code: trajectories carry no tunneling, no
zero-point-energy leakage control, and no quantum interference. The shared
homonuclear parameter set keeps the surface symmetric (`AB + C` and `AC + B` are
equivalent channels); heteronuclear extensions would need per-pair parameters.

## License

See [LICENSE](LICENSE).