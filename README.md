# constraint-hamiltonian

[![crates.io](https://img.shields.io/crates/v/constraint-hamiltonian.svg)](https://crates.io/crates/constraint-hamiltonian)
[![docs.rs](https://docs.rs/constraint-hamiltonian/badge.svg)](https://docs.rs/constraint-hamiltonian)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## The Problem

Hamiltonian mechanics gives you a beautiful framework: the state of a system lives on a symplectic manifold, and time evolution preserves the symplectic form. Energy is automatically conserved — not because you're careful, but because the geometry demands it.

But real systems have constraints. A pendulum's bob is constrained to a circle. A multi-agent system must conserve total fleet energy. A musical system must stay within a key. These constraints are holonomic — they're functions of the coordinates, not the velocities.

Standard integrators (Runge-Kutta, Euler) don't preserve the symplectic structure. After millions of timesteps, the energy drifts and the constraint is violated. The simulation slowly becomes unphysical.

## The Solution

**Symplectic integrators** (Verlet, Störmer-Verlet) preserve the symplectic form by construction. They never exactly conserve energy, but for small enough steps the energy error stays bounded over very long runs.

`constraint-hamiltonian` implements symplectic integrators **with holonomic constraints** (RATTLE). Constraints hold to the tolerance you give them.

## How It Works

```rust
use constraint_hamiltonian::{
    drift_report, Constraint, HamiltonianSystem, IntegrationMethod, SymplecticIntegrator,
};

fn main() -> Result<(), constraint_hamiltonian::HamiltonianError> {
    // Constrain to a sphere: |q|^2 = 1
    let sphere = Constraint::new(
        "sphere",
        Box::new(|q| q.iter().map(|x| x * x).sum::<f64>() - 1.0),
        Box::new(|q| q.iter().map(|x| 2.0 * x).collect()),
        1e-10,
    );

    let mut system = HamiltonianSystem::new(
        vec![1.0, 0.0, 0.0],            // position, on the sphere
        vec![0.0, 1.0, 0.0],            // momentum
        vec![1.0, 1.0, 1.0],            // masses
        Box::new(|q| 0.1 * q[2]),       // potential; forces are numerical
        vec![sphere],
        0.001,
    )?;

    let mut integrator = SymplecticIntegrator::new(IntegrationMethod::StormerVerlet, 10_000);
    let portrait = integrator.integrate(&mut system)?;

    let report = drift_report(&portrait).expect("the portrait has points");
    println!("largest energy drift: {:.2e}", report.max_abs_drift);
    Ok(())
}
```

## The Math

Without constraints both Verlet methods are velocity Verlet. With constraints they are RATTLE: the position step is corrected along the old constraint gradients, weighted by inverse mass, until `g(q) = 0`; then momenta are projected so that `J M^-1 p = 0`. If the correction does not converge, `integrate` returns an error.

This is second order. Energy oscillates around its true value instead of drifting, when the step is small enough.

## Integrators

| Method | Order | Symplectic | Notes |
|---|---|---|---|
| Euler (forward) | 1 | No | A baseline to compare with |
| Verlet | 2 | Yes | Workhorse, time-reversible |
| StormerVerlet | 2 | Yes | The same step, written differently |

## Module Map

| Module | What it does |
|---|---|
| `hamiltonian` | `HamiltonianSystem`: coordinates, momenta, potential, constraints |
| `integrator` | `SymplecticIntegrator` |
| `constraint` | `Constraint` and projection (you give the gradient) |
| `conservation` | Energy drift reports and method comparison |
| `phase` | Trajectories, CSV and JSON export |
| `midi` | A trajectory as a MIDI file |
| `error` | `HamiltonianError` |

## Design Decisions

- **Why not just use RK4?** RK4 is 4th order and very accurate per step, but it's not symplectic. Over long integrations, energy drifts linearly. For physics simulations that run for billions of timesteps, symplectic is the only game in town.
- **Why SHAKE?** It is iterative and works for any smooth constraint whose gradient you can give.
- **Why not symplectic RK?** Symplectic Runge-Kutta methods exist (Gauss-Legendre collocation) but they're implicit and expensive. Verlet is cheap and sufficient for most applications.

## Links

- [Documentation](https://docs.rs/constraint-hamiltonian)
- [Repository](https://github.com/SuperInstance/constraint-hamiltonian)
- [crates.io](https://crates.io/crates/constraint-hamiltonian)
- Hairer, Lubich, Wanner (2006) — *Geometric Numerical Integration*, the definitive reference

## License

MIT
