use crate::error::{HamiltonianError, Result};

/// A scalar constraint g(q) = 0 on the configuration manifold.
#[allow(clippy::type_complexity)]
pub struct Constraint {
    pub name: String,
    pub evaluate: Box<dyn Fn(&[f64]) -> f64>,
    pub gradient: Box<dyn Fn(&[f64]) -> Vec<f64>>,
    pub tolerance: f64,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("name", &self.name)
            .field("tolerance", &self.tolerance)
            .finish()
    }
}

impl Constraint {
    /// Create a new constraint.
    #[allow(clippy::type_complexity)]
    pub fn new(
        name: impl Into<String>,
        evaluate: Box<dyn Fn(&[f64]) -> f64>,
        gradient: Box<dyn Fn(&[f64]) -> Vec<f64>>,
        tolerance: f64,
    ) -> Self {
        Self {
            name: name.into(),
            evaluate,
            gradient,
            tolerance,
        }
    }

    /// Evaluate the constraint: g(q) should be 0.
    pub fn evaluate(&self, positions: &[f64]) -> f64 {
        (self.evaluate)(positions)
    }

    /// Compute the gradient ∇g(q).
    pub fn gradient(&self, positions: &[f64]) -> Vec<f64> {
        (self.gradient)(positions)
    }

    /// Check if the constraint is satisfied within tolerance.
    pub fn is_satisfied(&self, positions: &[f64]) -> bool {
        self.evaluate(positions).abs() < self.tolerance
    }
}

/// Gradients of all constraints, checked for size and finiteness.
pub(crate) fn jacobian(positions: &[f64], constraints: &[Constraint]) -> Result<Vec<Vec<f64>>> {
    constraints
        .iter()
        .map(|c| {
            let row = c.gradient(positions);
            if row.len() != positions.len() {
                return Err(HamiltonianError::DimensionMismatch {
                    expected: positions.len(),
                    found: row.len(),
                    context: format!("gradient of {}", c.name),
                });
            }
            if row.iter().any(|x| !x.is_finite()) {
                return Err(HamiltonianError::NotFinite(format!(
                    "gradient of {}",
                    c.name
                )));
            }
            Ok(row)
        })
        .collect()
}

/// Solves `(A M^-1 B^T) x = b` for the constraint Jacobians `a` and `b`.
fn multipliers(a: &[Vec<f64>], b: &[Vec<f64>], masses: &[f64], rhs: &[f64]) -> Vec<f64> {
    let matrix: Vec<Vec<f64>> = a
        .iter()
        .map(|x| {
            b.iter()
                .map(|y| {
                    x.iter()
                        .zip(y)
                        .zip(masses)
                        .map(|((x, y), m)| x * y / m)
                        .sum()
                })
                .collect()
        })
        .collect();
    solve_linear_system(&matrix, rhs)
}

fn check_sizes(positions: &[f64], masses: &[f64]) -> Result<()> {
    if positions.len() != masses.len() || !masses.iter().all(|&m| m > 0.0 && m.is_finite()) {
        return Err(HamiltonianError::NotFinite(
            "one positive mass per coordinate".into(),
        ));
    }
    Ok(())
}

/// Project momenta onto the tangent space of all constraints.
///
/// p -= G^T (G M^-1 G^T)^{-1} G M^-1 p
pub fn project_momenta(
    positions: &[f64],
    momenta: &mut [f64],
    masses: &[f64],
    constraints: &[Constraint],
) -> Result<()> {
    check_sizes(positions, masses)?;
    if momenta.len() != positions.len() {
        return Err(HamiltonianError::NotFinite(
            "one momentum per coordinate".into(),
        ));
    }
    let g = jacobian(positions, constraints)?;
    let rate = |p: &[f64]| -> Vec<f64> {
        g.iter()
            .map(|row| {
                row.iter()
                    .zip(p)
                    .zip(masses)
                    .map(|((g, p), m)| g * p / m)
                    .sum()
            })
            .collect()
    };
    let before = rate(momenta);
    let lambda = multipliers(&g, &g, masses, &before);
    let mut next = momenta.to_vec();
    for (row, lam) in g.iter().zip(&lambda) {
        for (p, x) in next.iter_mut().zip(row) {
            *p -= x * lam;
        }
    }
    let size = before.iter().fold(1.0_f64, |m, x| m.max(x.abs()));
    if !rate(&next).iter().all(|x| x.abs() <= 1e-8 * size) {
        return Err(HamiltonianError::Projection("momenta".into()));
    }
    momenta.copy_from_slice(&next);
    Ok(())
}

/// Newton iteration for `g(q) = 0`, moving along `M^-1 G0^T`. `G0` is `fixed`
/// if given (SHAKE), else the current gradient. `q` is unchanged on error.
pub(crate) fn newton(
    positions: &mut [f64],
    masses: &[f64],
    constraints: &[Constraint],
    fixed: Option<&[Vec<f64>]>,
    max_iterations: usize,
) -> Result<()> {
    check_sizes(positions, masses)?;
    let mut q = positions.to_vec();
    for iteration in 0..=max_iterations {
        let values: Vec<f64> = constraints.iter().map(|c| c.evaluate(&q)).collect();
        let within = |factor: f64| {
            values
                .iter()
                .zip(constraints)
                .all(|(v, c)| v.abs() <= c.tolerance * factor)
        };
        if within(0.1) || (iteration == max_iterations && within(1.0)) {
            positions.copy_from_slice(&q);
            return Ok(());
        }
        if iteration == max_iterations || values.iter().any(|v| !v.is_finite()) {
            break;
        }
        let now = jacobian(&q, constraints)?;
        let along = fixed.unwrap_or(&now);
        let lambda = multipliers(&now, along, masses, &values);
        for (row, lam) in along.iter().zip(&lambda) {
            for ((x, g), m) in q.iter_mut().zip(row).zip(masses) {
                *x -= g * lam / m;
            }
        }
    }
    Err(HamiltonianError::Projection("positions".into()))
}

/// Project positions onto the constraint manifold, weighting by mass.
pub fn project_positions(
    positions: &mut [f64],
    masses: &[f64],
    constraints: &[Constraint],
    max_iterations: usize,
) -> Result<()> {
    newton(positions, masses, constraints, None, max_iterations)
}

/// Simple Gaussian elimination for a small linear system Ax = b.
fn solve_linear_system(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut aug = vec![vec![0.0f64; n + 1]; n];
    for (i, aug_row) in aug.iter_mut().enumerate() {
        aug_row[..n].copy_from_slice(&a[i]);
        aug_row[n] = b[i];
    }

    let tiny = 1e-12 * a.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));

    // Forward elimination with partial pivoting
    for col in 0..n {
        // Find pivot
        let max_row = (col..n)
            .max_by(|&r1, &r2| aug[r1][col].abs().total_cmp(&aug[r2][col].abs()))
            .unwrap_or(col);
        aug.swap(col, max_row);

        if aug[col][col].abs() <= tiny {
            continue;
        }

        let pivot = aug[col][col];
        for row in (col + 1)..n {
            let factor = aug[row][col] / pivot;
            let col_vals: Vec<f64> = aug[col][col..=n].to_vec();
            for (j, cv) in (col..=n).zip(col_vals.iter()) {
                aug[row][j] -= factor * cv;
            }
        }
    }

    // Back substitution
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        if aug[i][i].abs() <= tiny {
            continue;
        }
        x[i] = aug[i][n];
        for j in (i + 1)..n {
            x[i] -= aug[i][j] * x[j];
        }
        x[i] /= aug[i][i];
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constraint_creation_and_evaluation() {
        let c = Constraint::new(
            "x_squared",
            Box::new(|q| q[0] * q[0] + q[1] * q[1] - 1.0),
            Box::new(|q| vec![2.0 * q[0], 2.0 * q[1]]),
            1e-8,
        );
        let q = vec![0.6, 0.8];
        assert!((c.evaluate(&q)).abs() < 1e-10);
        let grad = c.gradient(&q);
        assert!((grad[0] - 1.2).abs() < 1e-10);
        assert!((grad[1] - 1.6).abs() < 1e-10);
        assert!(c.is_satisfied(&q));
    }

    #[test]
    fn test_constraint_not_satisfied() {
        let c = Constraint::new(
            "unit",
            Box::new(|q| q[0] - 1.0),
            Box::new(|_q| vec![1.0]),
            1e-8,
        );
        assert!(!c.is_satisfied(&[0.5]));
    }

    #[test]
    fn test_project_momenta_sphere_constraint() {
        let c = Constraint::new(
            "sphere",
            Box::new(|q| q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - 1.0),
            Box::new(|q| vec![2.0 * q[0], 2.0 * q[1], 2.0 * q[2]]),
            1e-10,
        );

        let positions = vec![1.0, 0.0, 0.0];
        let mut momenta = vec![1.0, 1.0, 0.0];
        project_momenta(&positions, &mut momenta, &[1.0; 3], &[c]).unwrap();

        assert!(
            momenta[0].abs() < 1e-10,
            "radial component should be zero: got {}",
            momenta[0]
        );
        assert!((momenta[1] - 1.0).abs() < 1e-10);
        assert!((momenta[2] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_project_momenta_no_constraints() {
        let mut momenta = vec![1.0, 2.0, 3.0];
        project_momenta(&[0.0; 3], &mut momenta, &[1.0; 3], &[]).unwrap();
        assert_eq!(momenta, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_project_positions_onto_sphere() {
        let c = Constraint::new(
            "sphere",
            Box::new(|q| q[0] * q[0] + q[1] * q[1] + q[2] * q[2] - 1.0),
            Box::new(|q| vec![2.0 * q[0], 2.0 * q[1], 2.0 * q[2]]),
            1e-10,
        );

        let mut positions = vec![1.1, 0.0, 0.0];
        project_positions(&mut positions, &[1.0; 3], &[c], 20).unwrap();

        let r2 =
            positions[0] * positions[0] + positions[1] * positions[1] + positions[2] * positions[2];
        assert!((r2 - 1.0).abs() < 1e-6, "should be on sphere: r^2 = {r2}");
    }

    #[test]
    fn test_solve_linear_system_identity() {
        let a = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        let b = vec![3.0, 4.0];
        let x = solve_linear_system(&a, &b);
        assert!((x[0] - 3.0).abs() < 1e-10);
        assert!((x[1] - 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_solve_linear_system_general() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
        let b = vec![5.0, 7.0];
        let x = solve_linear_system(&a, &b);
        assert!((x[0] - 1.6).abs() < 1e-10);
        assert!((x[1] - 1.8).abs() < 1e-10);
    }
}
