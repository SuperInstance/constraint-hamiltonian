use constraint_hamiltonian::*;

fn osc(m: f64) -> Result<HamiltonianSystem> {
    HamiltonianSystem::new(
        vec![1.0, 0.0],
        vec![0.0, 0.0],
        vec![m, 1.0],
        Box::new(|q| 0.5 * q[0] * q[0]),
        vec![],
        0.01,
    )
}

#[test]
fn nan_is_refused_and_comparison_uses_the_system() {
    assert!(osc(f64::NAN).is_err());
    let mut s = osc(1.0).unwrap();
    let (euler, verlet, _) = conservation::compare_methods(&mut s, 100).unwrap();
    assert!((euler.initial_energy - 0.5).abs() < 1e-12);
    assert!(euler.max_abs_drift > 100.0 * verlet.max_abs_drift);
    assert_eq!(s.positions, [1.0, 0.0]);
    let point = PhasePoint {
        time: 0.0,
        positions: vec![0.0],
        momenta: vec![0.0],
        energy: f64::NAN,
    };
    let p = PhasePortrait {
        trajectory: vec![point],
        total_energy_drift: 0.0,
    };
    assert!(p.sample(0).is_none() && p.to_json().is_err());
    assert!(drift_report(&p).is_none() && !check_energy_conservation(&p, 1.0));
}

#[test]
fn midi_has_a_delta_before_every_event() {
    let at = |t| PhasePoint {
        time: t,
        positions: vec![0.0, 1.0],
        momenta: vec![0.0, 0.0],
        energy: 0.0,
    };
    let d = export_midi(&PhasePortrait {
        trajectory: vec![at(0.0), at(1.0)],
        total_energy_drift: 0.0,
    })
    .unwrap();
    let t = &d[22 + 7..];
    let (mut i, mut notes) = (0, 0);
    loop {
        while t[i] & 0x80 != 0 {
            i += 1;
        }
        i += 1;
        if t[i] == 0xFF {
            break;
        }
        assert_eq!(t[i] & 0xE0, 0x80, "not a note message");
        i += 3;
        notes += 1;
    }
    assert_eq!(notes, 8);
}

#[test]
fn momentum_projection_uses_the_masses() {
    let c = Constraint::new(
        "stuck",
        Box::new(|q| q[0] - q[1]),
        Box::new(|_| vec![1.0, -1.0]),
        1e-9,
    );
    let mut s = HamiltonianSystem::new(
        vec![0.0, 0.0],
        vec![1.0, 0.0],
        vec![1.0, 3.0],
        Box::new(|_| 0.0),
        vec![c],
        0.01,
    )
    .unwrap();
    s.project_momenta().unwrap();
    assert!((s.momenta[0] - 0.25).abs() < 1e-12);
    assert!((s.momenta[1] - 0.75).abs() < 1e-12);
}

/// Pendulum of mass 2, length 1, started level; compared with RK4 on the angle.
#[test]
fn constrained_pendulum_matches_the_angle_equation() {
    let error = |dt: f64| {
        let rod = Constraint::new(
            "rod",
            Box::new(|q| q[0] * q[0] + q[1] * q[1] - 1.0),
            Box::new(|q| vec![2.0 * q[0], 2.0 * q[1]]),
            1e-12,
        );
        let mut s = HamiltonianSystem::new(
            vec![1.0, 0.0],
            vec![0.0, 0.0],
            vec![2.0, 2.0],
            Box::new(|q| 2.0 * 9.81 * q[1]),
            vec![rod],
            dt,
        )
        .unwrap();
        let steps = (1.0 / dt).round() as usize;
        SymplecticIntegrator::new(IntegrationMethod::Verlet, steps)
            .integrate(&mut s)
            .unwrap();
        // theta from straight down; theta'' = -g sin(theta)
        let f = |y: [f64; 2]| [y[1], -9.81 * y[0].sin()];
        let mut y = [std::f64::consts::FRAC_PI_2, 0.0];
        let h = 1e-4;
        for _ in 0..10_000 {
            let add = |k: [f64; 2], a: f64| [y[0] + a * k[0], y[1] + a * k[1]];
            let k1 = f(y);
            let k2 = f(add(k1, h / 2.0));
            let k3 = f(add(k2, h / 2.0));
            let k4 = f(add(k3, h));
            for i in 0..2 {
                y[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
        (s.positions[0] - y[0].sin()).hypot(s.positions[1] + y[0].cos())
    };
    let (coarse, fine) = (error(0.002), error(0.001));
    assert!(fine < 1e-4, "{fine}");
    // Second order: halving the step divides the error by about 4.
    assert!((3.0..5.0).contains(&(coarse / fine)), "{coarse} {fine}");
}
