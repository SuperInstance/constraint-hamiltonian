use crate::error::{HamiltonianError, Result};
use crate::phase::PhasePortrait;

/// Map position → MIDI pitch (0-127) and momentum → velocity (0-127).
/// Channels repeat after 16 coordinates (channel 10 is percussion in General MIDI).
pub fn phase_to_midi(portrait: &PhasePortrait) -> Result<Vec<MidiEvent>> {
    let mut events = Vec::new();
    for point in &portrait.trajectory {
        let ticks = (point.time * 480.0).round();
        if !(ticks >= 0.0 && ticks < f64::from(0x0FFF_0000u32))
            || point
                .positions
                .iter()
                .chain(&point.momenta)
                .any(|x| !x.is_finite())
            || point.momenta.len() != point.positions.len()
        {
            return Err(HamiltonianError::MidiExport(
                "a point is not finite, is malformed, or is too late for MIDI".into(),
            ));
        }
        if events.len() + point.positions.len() > 10_000_000 {
            return Err(HamiltonianError::TooLarge);
        }
        for (i, &q) in point.positions.iter().enumerate() {
            let pitch = position_to_pitch(q);
            let velocity = momentum_to_velocity(point.momenta[i]);
            events.push(MidiEvent {
                time_ticks: (point.time * 480.0).round() as u32, // 480 ticks per beat
                pitch,
                velocity,
                channel: (i % 16) as u8,
            });
        }
    }
    Ok(events)
}

/// Convert a position value to a MIDI pitch (0-127).
/// Uses a linear mapping with configurable range.
pub fn position_to_pitch(position: f64) -> u8 {
    // Map centered around middle C (60), range ±2 octaves
    let pitch = 60.0 + position * 12.0; // 1 unit = 1 octave
    pitch.clamp(0.0, 127.0).round() as u8
}

/// Convert a momentum value to a MIDI velocity (0-127).
pub fn momentum_to_velocity(momentum: f64) -> u8 {
    let vel = 64.0 + momentum * 32.0; // centered at 64
    vel.clamp(1.0, 127.0).round() as u8
}

/// A single MIDI note event.
#[derive(Debug, Clone, PartialEq)]
pub struct MidiEvent {
    pub time_ticks: u32,
    pub pitch: u8,
    pub velocity: u8,
    pub channel: u8,
}

/// Export MIDI events as a basic Standard MIDI File (Format 0).
pub fn export_midi(portrait: &PhasePortrait) -> Result<Vec<u8>> {
    let events = phase_to_midi(portrait)?;
    if events.is_empty() {
        return Err(HamiltonianError::MidiExport("no events to export".into()));
    }

    // Each note lasts 120 ticks, or until the next later note if sooner.
    let mut starts: Vec<u32> = events.iter().map(|e| e.time_ticks).collect();
    starts.sort_unstable();
    starts.dedup();
    let mut messages: Vec<(u32, bool, [u8; 3])> = Vec::with_capacity(2 * events.len());
    for e in &events {
        let next = starts.get(starts.partition_point(|&t| t <= e.time_ticks));
        let off = next.map_or(e.time_ticks + 120, |&t| t.min(e.time_ticks + 120));
        let channel = e.channel & 0x0F;
        messages.push((
            e.time_ticks,
            true,
            [0x90 | channel, e.pitch & 0x7F, e.velocity & 0x7F],
        ));
        messages.push((off, false, [0x80 | channel, e.pitch & 0x7F, 0]));
    }
    // Note offs come first within a tick.
    messages.sort_by_key(|m| (m.0, m.1));

    let mut data = Vec::new();
    // Tempo meta event: 120 BPM = 500000 microseconds per beat, after delta 0.
    let mut track_data = vec![0x00, 0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20];
    let mut last_time = 0u32;
    for (time, _, message) in messages {
        write_variable_length(&mut track_data, time - last_time);
        track_data.extend_from_slice(&message);
        last_time = time;
    }

    // End of track
    track_data.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

    // MIDI file header: MThd
    data.extend_from_slice(b"MThd");
    data.extend_from_slice(&[0x00, 0x00, 0x00, 0x06]); // header length
    data.extend_from_slice(&[0x00, 0x00]); // format 0
    data.extend_from_slice(&[0x00, 0x01]); // 1 track
    data.extend_from_slice(&[0x01, 0xE0]); // 480 ticks per beat

    // Track chunk: MTrk
    data.extend_from_slice(b"MTrk");
    let track_len = track_data.len() as u32;
    data.extend_from_slice(&track_len.to_be_bytes());
    data.extend_from_slice(&track_data);

    Ok(data)
}

/// Write a variable-length quantity (MIDI standard).
fn write_variable_length(data: &mut Vec<u8>, mut value: u32) {
    if value == 0 {
        data.push(0x00);
        return;
    }
    let mut bytes = Vec::new();
    while value > 0 {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if !bytes.is_empty() {
            byte |= 0x80;
        }
        bytes.push(byte);
    }
    bytes.reverse();
    data.extend_from_slice(&bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::HamiltonianSystem;
    use crate::integrator::{IntegrationMethod, SymplecticIntegrator};
    use crate::phase::PhasePoint;

    fn simple_portrait() -> PhasePortrait {
        PhasePortrait {
            trajectory: vec![
                PhasePoint {
                    time: 0.0,
                    positions: vec![0.0],
                    momenta: vec![1.0],
                    energy: 0.5,
                },
                PhasePoint {
                    time: 0.01,
                    positions: vec![1.0],
                    momenta: vec![0.0],
                    energy: 0.5,
                },
            ],
            total_energy_drift: 0.0,
        }
    }

    #[test]
    fn test_position_to_pitch() {
        assert_eq!(position_to_pitch(0.0), 60); // middle C
        assert_eq!(position_to_pitch(1.0), 72); // C5
        assert_eq!(position_to_pitch(-1.0), 48); // C3
    }

    #[test]
    fn test_momentum_to_velocity() {
        assert_eq!(momentum_to_velocity(0.0), 64);
        assert!(momentum_to_velocity(10.0) > 64);
        assert!(momentum_to_velocity(-10.0) < 64);
    }

    #[test]
    fn test_velocity_clamping() {
        let v = momentum_to_velocity(1000.0);
        assert_eq!(v, 127);
        let v2 = momentum_to_velocity(-1000.0);
        assert_eq!(v2, 1);
    }

    #[test]
    fn test_pitch_clamping() {
        assert_eq!(position_to_pitch(-100.0), 0);
        assert_eq!(position_to_pitch(100.0), 127);
    }

    #[test]
    fn test_phase_to_midi() {
        let portrait = simple_portrait();
        let events = phase_to_midi(&portrait).unwrap();
        assert_eq!(events.len(), 2); // 2 time points × 1 DOF
        assert_eq!(events[0].pitch, 60);
    }

    #[test]
    fn test_export_midi_valid_header() {
        let portrait = simple_portrait();
        let data = export_midi(&portrait).unwrap();
        // Check MIDI header
        assert_eq!(&data[0..4], b"MThd");
        assert_eq!(&data[8..10], &[0x00, 0x00]); // format 0
        assert_eq!(&data[10..12], &[0x00, 0x01]); // 1 track
                                                  // Check track header
        assert_eq!(&data[14..18], b"MTrk");
    }

    #[test]
    fn test_export_midi_empty_error() {
        let portrait = PhasePortrait {
            trajectory: vec![],
            total_energy_drift: 0.0,
        };
        assert!(export_midi(&portrait).is_err());
    }

    #[test]
    fn test_variable_length_encoding() {
        let mut data = Vec::new();
        write_variable_length(&mut data, 0);
        assert_eq!(data, vec![0x00]);

        data.clear();
        write_variable_length(&mut data, 127);
        assert_eq!(data, vec![0x7F]);

        data.clear();
        write_variable_length(&mut data, 128);
        assert_eq!(data, vec![0x81, 0x00]);
    }

    #[test]
    fn test_midi_from_integration() {
        let mut sys = HamiltonianSystem::new(
            vec![0.5],
            vec![1.0],
            vec![1.0],
            Box::new(|q| 0.5 * q[0] * q[0]),
            vec![],
            0.01,
        )
        .unwrap();

        let mut integrator = SymplecticIntegrator::new(IntegrationMethod::Verlet, 50);
        let portrait = integrator.integrate(&mut sys).unwrap();
        let data = export_midi(&portrait).unwrap();
        assert!(data.len() > 22); // At least header + some track data
    }
}
