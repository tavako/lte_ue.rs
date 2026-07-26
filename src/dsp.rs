use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f32::consts::PI;

pub fn earfcn_to_freq(earfcn: u32) -> Option<f64> {
    let freq_mhz = match earfcn {
        0..=599 => Some(2110.0 + 0.1 * (earfcn - 0) as f64),
        600..=1199 => Some(1930.0 + 0.1 * (earfcn - 600) as f64),
        1200..=1949 => Some(1805.0 + 0.1 * (earfcn - 1200) as f64),
        1950..=2399 => Some(2110.0 + 0.1 * (earfcn - 1950) as f64),
        2750..=3449 => Some(2620.0 + 0.1 * (earfcn - 2750) as f64),
        6150..=6449 => Some(791.0 + 0.1 * (earfcn - 6150) as f64),
        9210..=9659 => Some(758.0 + 0.1 * (earfcn - 9210) as f64),
        _ => None,
    };
    freq_mhz.map(|f| f * 1e6)
}

pub fn generate_time_domain_pss(u: usize, fft_size: usize) -> Vec<Complex32> {
    let mut freq_domain = vec![Complex32::new(0.0, 0.0); fft_size];
    for n in 0..=30 {
        let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
        freq_domain[fft_size - 31 + n] = Complex32::new(phase.cos(), phase.sin());
    }
    for n in 31..=61 {
        let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
        freq_domain[n - 30] = Complex32::new(phase.cos(), phase.sin());
    }
    let mut planner = FftPlanner::new();
    planner.plan_fft_inverse(fft_size).process(&mut freq_domain);
    freq_domain
        .iter_mut()
        .for_each(|c| *c = *c / (fft_size as f32).sqrt());
    freq_domain
}

// --- FIX 3: LO Offset Compensation ---
// Digitally rotates the samples to compensate for the hardware LO offset,
// shifting the signal of interest back to 0 Hz baseband.
pub fn compensate_lo_offset(rx_buffer: &mut [Complex32], offset_hz: f64, sample_rate: f64) {
    let phase_per_sample = 2.0 * std::f64::consts::PI * offset_hz / sample_rate;
    for (i, sample) in rx_buffer.iter_mut().enumerate() {
        let phase = (i as f64) * phase_per_sample;
        let rot = Complex32::new(phase.cos() as f32, phase.sin() as f32);
        *sample = *sample * rot;
    }
}

pub fn find_pss_peak(
    rx_samples: &[Complex32],
    ref_signal: &[Complex32],
    threshold: f32,
    window: usize,
) -> Option<(usize, f32)> {
    let mut correlations = Vec::with_capacity(rx_samples.len() - ref_signal.len());
    let mut max_corr = 0.0;
    let mut best_index = 0;

    for i in 0..(rx_samples.len() - ref_signal.len()) {
        let mut corr = Complex32::new(0.0, 0.0);
        for j in 0..ref_signal.len() {
            corr += rx_samples[i + j] * ref_signal[j].conj();
        }
        let magnitude = corr.norm();
        correlations.push(magnitude);
        if magnitude > max_corr {
            max_corr = magnitude;
            best_index = i;
        }
    }

    let start_idx = best_index.saturating_sub(window);
    let end_idx = std::cmp::min(correlations.len(), best_index + window + 1);
    let mut noise_sum = 0.0;
    let mut noise_count = 0;

    for i in start_idx..end_idx {
        if i < best_index.saturating_sub(3) || i > best_index + 3 {
            noise_sum += correlations[i];
            noise_count += 1;
        }
    }

    let local_average = noise_sum / (noise_count as f32).max(1.0);
    if max_corr > (local_average * threshold) {
        Some((best_index, max_corr))
    } else {
        None
    }
}

// Carrier Frequency Offset (CFO) Estimation & Correction (1.92 MHz default)
pub fn correct_cfo(rx_buffer: &mut [Complex32], pss_index: usize) -> f32 {
    correct_cfo_generic(rx_buffer, pss_index, 128, 10, 9)
}

// Generic Carrier Frequency Offset (CFO) Estimation & Correction for any sample rate
pub fn correct_cfo_generic(
    rx_buffer: &mut [Complex32],
    pss_index: usize,
    fft_size: usize,
    cp_0: usize,
    cp_n: usize,
) -> f32 {
    let mut phase_sum = Complex32::new(0.0, 0.0);

    let mut current_idx = pss_index + fft_size;
    let cp_corr_window = std::cmp::min(cp_n / 2, 8).max(4);

    for s in 7..=11 {
        let cp_len = if s == 7 { cp_0 } else { cp_n };
        let start_offset = cp_len.saturating_sub(cp_corr_window);
        for i in start_offset..cp_len {
            if current_idx + fft_size + i < rx_buffer.len() {
                let delayed = rx_buffer[current_idx + i];
                let advanced = rx_buffer[current_idx + fft_size + i];
                phase_sum += advanced * delayed.conj();
            }
        }
        current_idx += cp_len + fft_size;
    }

    let phase_drift_per_symbol = phase_sum.arg();
    let phase_drift_per_sample = phase_drift_per_symbol / (fft_size as f32);

    for (n, sample) in rx_buffer.iter_mut().enumerate() {
        let phase_correction = -phase_drift_per_sample * (n as f32 - pss_index as f32);
        let rot = Complex32::new(phase_correction.cos(), phase_correction.sin());
        *sample = *sample * rot;
    }

    phase_drift_per_sample
}
