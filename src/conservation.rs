use crate::error::{HamiltonianError, Result};
use crate::hamiltonian::HamiltonianSystem;
use crate::integrator::SymplecticIntegrator;
use crate::phase::PhasePortrait;

/// Check if energy stayed within a tolerance of its start. False for fewer
/// than two points: nothing has been shown.
pub fn check_energy_conservation(portrait: &PhasePortrait, tolerance: f64) -> bool {
    if portrait.trajectory.len() < 2 {
        return false;
    }
    let initial_energy = portrait.trajectory[0].energy;
    portrait
        .trajectory
        .iter()
        .all(|p| (p.energy - initial_energy).abs() < tolerance)
}

/// Monitor energy drift statistics.
#[derive(Debug, Clone)]
pub struct DriftReport {
    pub initial_energy: f64,
    pub final_energy: f64,
    pub max_abs_drift: f64,
    pub mean_drift: f64,
    pub rms_drift: f64,
    pub drift_rate: f64, // drift per unit time
}

/// Compute a detailed drift report from a phase portrait; `None` if it is empty.
pub fn drift_report(portrait: &PhasePortrait) -> Option<DriftReport> {
    let last = portrait.trajectory.last()?;
    if portrait.trajectory.iter().any(|p| !p.energy.is_finite()) {
        return None;
    }

    let initial_energy = portrait.trajectory[0].energy;
    let final_energy = last.energy;
    let total_time = last.time;

    let drifts: Vec<f64> = portrait
        .trajectory
        .iter()
        .map(|p| p.energy - initial_energy)
        .collect();

    let max_abs_drift = drifts.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
    let mean_drift = drifts.iter().sum::<f64>() / drifts.len() as f64;
    let rms_drift = (drifts.iter().map(|d| d * d).sum::<f64>() / drifts.len() as f64).sqrt();
    let drift_rate = if total_time > 0.0 {
        max_abs_drift / total_time
    } else {
        0.0
    };

    Some(DriftReport {
        initial_energy,
        final_energy,
        max_abs_drift,
        mean_drift,
        rms_drift,
        drift_rate,
    })
}

/// Run Euler, Verlet and Störmer-Verlet from the system's present state, with
/// its own potential and constraints. The state is put back afterwards.
pub fn compare_methods(
    system: &mut HamiltonianSystem,
    steps: usize,
) -> Result<(DriftReport, DriftReport, DriftReport)> {
    use crate::integrator::IntegrationMethod::{Euler, StormerVerlet, Verlet};
    let start = (system.positions.clone(), system.momenta.clone());
    let mut run = |method| {
        let result = SymplecticIntegrator::new(method, steps).integrate(system);
        system.positions.clone_from(&start.0);
        system.momenta.clone_from(&start.1);
        let portrait = result?;
        drift_report(&portrait).ok_or_else(|| HamiltonianError::NotFinite("energy".into()))
    };
    Ok((run(Euler)?, run(Verlet)?, run(StormerVerlet)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrator::IntegrationMethod;

    fn harmonic_portrait() -> PhasePortrait {
        let mut sys = HamiltonianSystem::new(
            vec![1.0],
            vec![0.0],
            vec![1.0],
            Box::new(|q| 0.5 * q[0] * q[0]),
            vec![],
            0.01,
        )
        .unwrap();

        let mut integrator = SymplecticIntegrator::new(IntegrationMethod::Verlet, 100);
        integrator.integrate(&mut sys).unwrap()
    }

    #[test]
    fn test_check_conservation_passes() {
        let portrait = harmonic_portrait();
        assert!(check_energy_conservation(&portrait, 0.01));
    }

    #[test]
    fn test_check_conservation_fails() {
        let portrait = harmonic_portrait();
        assert!(!check_energy_conservation(&portrait, 1e-15));
    }

    #[test]
    fn test_drift_report() {
        let portrait = harmonic_portrait();
        let report = drift_report(&portrait).unwrap();
        assert!((report.initial_energy - 0.5).abs() < 1e-10);
        assert!(report.max_abs_drift >= 0.0);
        assert!(report.rms_drift >= 0.0);
        assert!(report.drift_rate >= 0.0);
    }

    #[test]
    fn test_empty_portrait_drift() {
        let portrait = PhasePortrait {
            trajectory: vec![],
            total_energy_drift: 0.0,
        };
        assert!(drift_report(&portrait).is_none());
    }
}
