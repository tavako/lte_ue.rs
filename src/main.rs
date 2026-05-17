use eframe::egui;
use egui_plot::{Legend, Plot, PlotPoints, Points};
use num_complex::Complex32;
use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
use std::thread;
use std::time::Duration;
use crossbeam_channel::{unbounded, Receiver, Sender};
use uhd::{StreamArgs, StreamCommand, StreamCommandType, StreamTime, TuneRequest, Usrp};
mod scrambling;
mod mib;
mod fec;
// ==============================================================================
// 1. CONFIGURATION & MESSAGING MODULE
// ==============================================================================
pub mod config {
    pub const PSS_ROOTS: [usize; 3] = [25, 29, 34];
    pub const FFT_SIZE: usize = 128;
    pub const SSS_GROUPS: usize = 168;
    pub const SAMPLE_RATE: f64 = 1.92e6;
}

#[derive(Clone)]
pub enum ScanMode {
    EarfcnList(Vec<u32>),
    Continuous { start_mhz: f64, end_mhz: f64, step_mhz: f64 },
    TargetCell(f64), 
}

#[derive(Clone)]
pub struct ScannerConfig {
    pub squelch: f32,
    pub time_cfar: usize,
    pub freq_cfar: f64,
}

pub enum AppMessage {
    Log(String),
    PlotPoint { freq_mhz: f64, magnitude: f32, is_cell: bool },
    MibDecoded { 
        freq_mhz: f64, pci: u16, bandwidth: String, sfn: u32, antennas: u8, phich: String 
    },
    /// 240 equalized QPSK (I, Q) pairs sent to UI for constellation display
    ConstellationUpdate(Vec<[f64; 2]>),
    SweepComplete,
}
pub mod pbch_decoder {
    use super::*;

    /// Takes the raw Soft Bits (LLRs) from the SDR, descrambles them, runs them 
    /// through the FEC, and parses the final MIB payload.
    pub fn decode(pbch_llrs: Vec<f32>, pci: u16, freq_mhz: f64, tx: &Sender<AppMessage>) -> Option<AppMessage> {
        
        let mut gold_seq = scrambling::GoldSequence::new(pci as u32);
        
        // Generate the full 1920-bit scrambling sequence for the 40ms PBCH cycle
        let mut full_scrambling = Vec::with_capacity(1920);
        for _ in 0..1920 {
            full_scrambling.push(gold_seq.next_bit());
        }

        let _ = tx.send(AppMessage::Log(format!("Attempting PBCH Decode for PCI: {}", pci)));

        // Blind decode the 4 possible 10ms phases within the 40ms cycle
        for phase in 0..4 {
            let mut trial_llrs = pbch_llrs.clone();

            // 0. Normalize LLRs to unit RMS so Viterbi branch metrics are
            //    consistent regardless of received signal amplitude.
            let rms = (trial_llrs.iter().map(|x| x * x).sum::<f32>() / trial_llrs.len() as f32).sqrt();
            if rms > 1e-6 {
                let scale = 1.0 / rms;
                trial_llrs.iter_mut().for_each(|x| *x *= scale);
            }
            
            // Diagnostic: on phase 0, log first 8 QPSK symbol coords (re,im pairs).
            // Good equalization → values near ±1. Random → channel estimate is wrong.
            if phase == 0 {
                let pts: Vec<String> = trial_llrs.chunks(2).take(8)
                    .map(|c| format!("({:.2},{:.2})", c[0], c[1])).collect();
                let _ = tx.send(AppMessage::Log(format!("  [QPSK] {}", pts.join(" "))));
            }

            // 1. Descramble using the specific phase offset

            let offset = phase * 480;
            for (i, llr) in trial_llrs.iter_mut().enumerate() {
                if full_scrambling[offset + i] == 1 {
                    *llr = -(*llr);
                }
            }

            // 2. Rate Dematching
            let dematched_llrs = fec::rate_dematch_pbch(&trial_llrs);

            // 3. Viterbi Decode
            let mib_bytes = match fec::viterbi_decode(&dematched_llrs) {
                Ok(bytes) => bytes,
                Err(e) => {
                    let _ = tx.send(AppMessage::Log(format!("  [Phase {}] Viterbi failed: {}", phase, e)));
                    continue;
                }
            };

            // 4. Check CRC and get Antenna Mask
            let (mib_payload, antennas) = match fec::check_pbch_crc(&mib_bytes) {
                Some(res) => res,
                None => {
                    let _ = tx.send(AppMessage::Log(format!("  [Phase {}] CRC Check Failed. Data corrupt.", phase)));
                    continue;
                }
            };

            // 5. Parse the ASN.1 Payload
            let mib_data = match mib::parse(&mib_payload) {
                Ok(data) => data,
                Err(e) => {
                    let _ = tx.send(AppMessage::Log(format!("  [Phase {}] ASN.1 Parse Failed: {}", phase, e)));
                    continue;
                }
            };

            let _ = tx.send(AppMessage::Log(format!("  [Phase {}] SUCCESS!", phase)));

            // We found the correct phase! SFN is the base SFN (from MIB) + the decoded phase
            let exact_sfn = mib_data.sfn + phase as u32;

            // Return the clean data to the UI Thread
            return Some(AppMessage::MibDecoded {
                freq_mhz,
                pci,
                bandwidth: format!("{:.1} MHz ({} PRB)", mib_data.bandwidth_mhz, mib_data.bandwidth_prb),
                sfn: exact_sfn,
                antennas,
                phich: format!("{}, Res: {}", mib_data.phich_duration, mib_data.phich_resource),
            });
        }

        let _ = tx.send(AppMessage::Log("All 4 PBCH phases failed to decode.".into()));
        None // All 4 phases failed
    }
}

// ==============================================================================
// 2. MATH & DSP MODULE
// ==============================================================================
pub mod dsp {
    use super::*;
    use std::f32::consts::PI;
    use rustfft::FftPlanner;

    pub fn earfcn_to_freq(earfcn: u32) -> Option<f64> {
        let freq_mhz = match earfcn {
            0..=599       => Some(2110.0 + 0.1 * (earfcn - 0) as f64),      
            600..=1199    => Some(1930.0 + 0.1 * (earfcn - 600) as f64),    
            1200..=1949   => Some(1805.0 + 0.1 * (earfcn - 1200) as f64),   
            1950..=2399   => Some(2110.0 + 0.1 * (earfcn - 1950) as f64),   
            2750..=3449   => Some(2620.0 + 0.1 * (earfcn - 2750) as f64),   
            6150..=6449   => Some(791.0  + 0.1 * (earfcn - 6150) as f64),   
            9210..=9659   => Some(758.0  + 0.1 * (earfcn - 9210) as f64),   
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
        freq_domain.iter_mut().for_each(|c| *c = *c / (fft_size as f32).sqrt());
        freq_domain
    }

    pub fn find_pss_peak(
        rx_samples: &[Complex32], ref_signal: &[Complex32], threshold: f32, window: usize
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
}

// ==============================================================================
// 3. LTE PHYSICAL LAYER MODULE
// ==============================================================================
pub mod lte {
    use super::*;
    use rustfft::FftPlanner;
    use std::f32::consts::PI;
    use config::*;

    pub fn precompute_sss() -> Vec<(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)> {
        let mut x = vec![0; 31]; x[4] = 1;
        for i in 0..26 { x[i + 5] = (x[i + 2] + x[i]) % 2; }

        let mut c = vec![0; 31]; c[4] = 1;
        for i in 0..26 { c[i + 5] = (c[i + 3] + c[i]) % 2; }

        let mut z = vec![0; 31]; z[4] = 1;
        for i in 0..26 { z[i + 5] = (z[i + 4] + z[i + 2] + z[i + 1] + z[i]) % 2; }

        let s_bpsk: Vec<f32> = x.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();
        let c_bpsk: Vec<f32> = c.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();
        let z_bpsk: Vec<f32> = z.iter().map(|&v| if v == 0 { 1.0 } else { -1.0 }).collect();

        let mut all_sss_refs = Vec::with_capacity(3);

        for n_id_2 in 0..3 {
            let mut sf0_seqs = Vec::with_capacity(SSS_GROUPS);
            let mut sf5_seqs = Vec::with_capacity(SSS_GROUPS);

            for n_id_1 in 0..SSS_GROUPS {
                let q_prime = n_id_1 / 30;
                let q = (n_id_1 + (q_prime * (q_prime + 1)) / 2) / 30;
                let m_prime = n_id_1 + (q * (q + 1)) / 2;
                let m0 = m_prime % 31;
                let m1 = (m0 + m_prime / 31 + 1) % 31;

                let mut d_sf0 = vec![Complex32::new(0.0, 0.0); 62];
                let mut d_sf5 = vec![Complex32::new(0.0, 0.0); 62];

                for n in 0..31 {
                    let s0 = s_bpsk[(n + m0) % 31];
                    let s1 = s_bpsk[(n + m1) % 31];
                    let c0 = c_bpsk[(n + n_id_2) % 31];
                    let c1 = c_bpsk[(n + n_id_2 + 3) % 31];
                    let z0 = z_bpsk[(n + (m0 % 8)) % 31];
                    let z1 = z_bpsk[(n + (m1 % 8)) % 31];

                    d_sf0[2 * n]     = Complex32::new(s0 * c0, 0.0);
                    d_sf0[2 * n + 1] = Complex32::new(s1 * c1 * z0, 0.0);

                    d_sf5[2 * n]     = Complex32::new(s1 * c0, 0.0);
                    d_sf5[2 * n + 1] = Complex32::new(s0 * c1 * z1, 0.0);
                }
                sf0_seqs.push(d_sf0);
                sf5_seqs.push(d_sf5);
            }
            all_sss_refs.push((sf0_seqs, sf5_seqs));
        }
        all_sss_refs
    }

    pub fn extract_sss(
        rx_buffer: &[Complex32], pss_peak_index: usize, n_id_2: usize, 
        sss_refs: &[(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)]
    ) -> (u16, f32, bool) { // returns (n_id_1, confidence, is_subframe_0)
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        let mut pss_buffer = vec![Complex32::new(0.0, 0.0); FFT_SIZE];
        if pss_peak_index + FFT_SIZE <= rx_buffer.len() {
            pss_buffer.copy_from_slice(&rx_buffer[pss_peak_index..pss_peak_index + FFT_SIZE]);
        }
        fft.process(&mut pss_buffer);

        let mut pss_rx = Vec::with_capacity(62);
        for i in (FFT_SIZE - 31)..FFT_SIZE { pss_rx.push(pss_buffer[i]); }
        for i in 1..=31 { pss_rx.push(pss_buffer[i]); }

        let mut pss_ideal = Vec::with_capacity(62);
        let u = match n_id_2 { 0 => 25, 1 => 29, 2 => 34, _ => 25 };
        for n in 0..=30 {
            let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
            pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
        }
        for n in 31..=61 {
            let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
            pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
        }

        let mut h_est = Vec::with_capacity(62);
        for n in 0..62 { h_est.push(pss_rx[n] * pss_ideal[n].conj()); }

        let cp_len = 9;
        let base_sss_start = pss_peak_index.saturating_sub(FFT_SIZE + cp_len);
        let mut best_n_id_1 = 0;
        let mut max_corr = 0.0;
        let mut best_is_sf0 = true;
        let (sf0_seqs, sf5_seqs) = &sss_refs[n_id_2];

        for offset in -2_isize..=2_isize {
            let sss_start_isize = base_sss_start as isize + offset;
            if sss_start_isize < 0 { continue; } 
            
            let sss_start = sss_start_isize as usize;
            if sss_start + FFT_SIZE > rx_buffer.len() { continue; }

            let mut sss_buffer = rx_buffer[sss_start..sss_start + FFT_SIZE].to_vec();
            fft.process(&mut sss_buffer);

            let mut sss_rx = Vec::with_capacity(62);
            for i in (FFT_SIZE - 31)..FFT_SIZE { sss_rx.push(sss_buffer[i]); }
            for i in 1..=31 { sss_rx.push(sss_buffer[i]); }

            let mut sss_eq = Vec::with_capacity(62);
            for n in 0..62 { sss_eq.push(sss_rx[n] * h_est[n].conj()); }

            for n_id_1 in 0..SSS_GROUPS {
                let mut corr_sf0 = Complex32::new(0.0, 0.0);
                for n in 0..62 { corr_sf0 += sss_eq[n] * sf0_seqs[n_id_1][n]; }
                if corr_sf0.re > max_corr { 
                    max_corr = corr_sf0.re;
                    best_n_id_1 = n_id_1;
                    best_is_sf0 = true;
                }

                let mut corr_sf5 = Complex32::new(0.0, 0.0);
                for n in 0..62 { corr_sf5 += sss_eq[n] * sf5_seqs[n_id_1][n]; }
                if corr_sf5.re > max_corr {
                    max_corr = corr_sf5.re;
                    best_n_id_1 = n_id_1;
                    best_is_sf0 = false;
                }
            }
        }

        (best_n_id_1 as u16, max_corr, best_is_sf0)
    }

    pub fn get_crs_center(n_s: u32, l: u32, pci: u16) -> Vec<Complex32> {
        // TS 36.211 §6.10.1.1: c_init = 2^10*(7*(n_s+1)+l+1)*(2*N_ID+1) + 2*N_ID
        let c_init = (1 << 10) * (7 * (n_s + 1) + l + 1) * (2 * pci as u32 + 1) + 2 * pci as u32;
        let mut seq = crate::scrambling::GoldSequence::new(c_init);
        // We need r(104) to r(115) for the center 6 PRBs
        for _ in 0..208 { seq.next_bit(); }
        
        let mut crs = Vec::with_capacity(12);
        for _ in 0..12 {
            let c_re = seq.next_bit();
            let c_im = seq.next_bit();
            let re = (1.0 - 2.0 * (c_re as f32)) / std::f32::consts::SQRT_2;
            let im = (1.0 - 2.0 * (c_im as f32)) / std::f32::consts::SQRT_2;
            crs.push(Complex32::new(re, im));
        }
        crs
    }

    fn interpolate_channel(pilots: &[(usize, Complex32)]) -> Vec<Complex32> {
        let mut h = vec![Complex32::new(0.0, 0.0); 72];
        for k in 0..72 {
            let mut left = pilots[0];
            let mut right = pilots[pilots.len() - 1];
            for p in pilots {
                if p.0 <= k && p.0 >= left.0 { left = *p; }
                if p.0 >= k && p.0 <= right.0 { right = *p; }
            }
            if left.0 == right.0 {
                h[k] = left.1;
            } else {
                let t = (k - left.0) as f32 / (right.0 - left.0) as f32;
                h[k] = left.1 * (1.0 - t) + right.1 * t;
            }
        }
        // Extrapolate for edges
        for k in 0..pilots[0].0 { h[k] = pilots[0].1; }
        for k in pilots[pilots.len()-1].0..72 { h[k] = pilots[pilots.len()-1].1; }
        h
    }

    /// Extracts PBCH subcarriers and returns exactly 480 QPSK soft bits (LLRs).
    ///
    /// `pbch_start` = first sample of PBCH symbol 0's CP (immediately after PSS body
    ///  when PSS is at subframe 0, or +9600 samples when PSS is at subframe 5).
    pub fn extract_pbch_llrs(
        rx_buffer: &[Complex32],
        pss_index: usize,
        pci: u16,
        pbch_start: usize,
    ) -> Option<Vec<f32>> {
        if pss_index + FFT_SIZE > rx_buffer.len() { return None; }

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);

        // ── Step 1: Channel estimation via PSS ───────────────────────────────
        // The PSS occupies the 62 center subcarriers (±1..±31). Because we know the
        // ideal sequence, we can divide received by ideal to get H(k) for those 62
        // subcarriers. This is bandwidth-agnostic — no CRS sequence needed here.
        let n_id_2 = (pci % 3) as usize;
        let u = match n_id_2 { 0 => 25, 1 => 29, _ => 34 };

        // Build ideal PSS in frequency order matching our 72-SC extraction:
        //   SC index 0..35 = FFT bins [FFT_SIZE-36..FFT_SIZE-1]  (neg freqs, low→high)
        //   SC index 36..71 = FFT bins [1..36]                   (pos freqs, low→high)
        // PSS occupies SC indices 5..35 (neg, 31 SCs) and 36..66 (pos, 31 SCs).
        let mut pss_ideal = vec![Complex32::new(0.0, 0.0); 62];
        for n in 0usize..=30 {
            let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
            pss_ideal[n] = Complex32::new(phase.cos(), phase.sin());
        }
        for n in 31usize..=61 {
            let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
            pss_ideal[n] = Complex32::new(phase.cos(), phase.sin());
        }

        // FFT the received PSS window
        let mut pss_buf = rx_buffer[pss_index..pss_index + FFT_SIZE].to_vec();
        fft.process(&mut pss_buf);

        // Extract 72 center SCs from PSS FFT
        let mut pss_rx_sc = vec![Complex32::new(0.0, 0.0); 72];
        for i in 0..36 { pss_rx_sc[i]      = pss_buf[FFT_SIZE - 36 + i]; }
        for i in 0..36 { pss_rx_sc[36 + i] = pss_buf[1 + i]; }

        // Build per-subcarrier channel estimate h[k] = Y_pss[k] / X_pss[k]
        // PSS covers SC indices 5..66 (the inner 62 of 72).
        const PSS_OFFSET: usize = 5;
        let mut h_est = vec![Complex32::new(1.0, 0.0); 72];
        for k in 0..62 {
            let y = pss_rx_sc[k + PSS_OFFSET];
            let x = pss_ideal[k];
            let x_pow = x.norm_sqr();
            if x_pow > 1e-10 {
                h_est[k + PSS_OFFSET] = y * x.conj() / x_pow;
            }
        }
        // Constant extrapolation to the 5 edge SCs not covered by PSS
        for k in 0..PSS_OFFSET            { h_est[k]  = h_est[PSS_OFFSET]; }
        for k in (PSS_OFFSET + 62)..72    { h_est[k]  = h_est[PSS_OFFSET + 61]; }

        // ── Step 2: PBCH symbol extraction with SISO equalization ────────────
        // PBCH is 4 OFDM symbols (sym 0-3 of slot 1).
        // CPs: sym0 = 10 samples (extended first-symbol CP), sym1-3 = 9 samples.
        //
        // CRS occupies every 6th SC in symbols 0 and 1 for BOTH port 0 and port 1:
        //   port 0: k % 6 == v_shift
        //   port 1: k % 6 == (v_shift + 3) % 6
        // This gives 24 CRS SCs per symbol → 72-24=48 data SCs in sym 0,1.
        // Symbols 2 and 3 have no CRS → 72 data SCs each.
        // Total data SCs: 48+48+72+72 = 240 QPSK symbols → 480 LLRs. ✓
        let v0 = (pci % 6) as usize;
        let v1 = (v0 + 3) % 6;
        let cps = [10usize, 9, 9, 9];

        let mut pbch_llrs = Vec::with_capacity(480);
        let mut ptr = pbch_start; // points to start of PBCH sym 0 CP

        for symbol in 0..4usize {
            ptr += cps[symbol]; // skip CP
            if ptr + FFT_SIZE > rx_buffer.len() { return None; }

            let mut sym_buf = rx_buffer[ptr..ptr + FFT_SIZE].to_vec();
            fft.process(&mut sym_buf);

            // Extract 72 center SCs
            let mut rx_sc = vec![Complex32::new(0.0, 0.0); 72];
            for i in 0..36 { rx_sc[i]      = sym_buf[FFT_SIZE - 36 + i]; }
            for i in 0..36 { rx_sc[36 + i] = sym_buf[1 + i]; }

            ptr += FFT_SIZE;

            for k in 0..72usize {
                // Skip CRS positions in symbols 0 and 1 (both port 0 and port 1)
                if symbol < 2 && (k % 6 == v0 || k % 6 == v1) {
                    continue;
                }
                // MRC equalization: d̂ = Y · H*
                // We do NOT divide by |H|² here. Dividing (ZF) amplifies noise
                // catastrophically when the PSS pilot estimate is noisy on weak
                // subcarriers. MRC naturally up-weights strong subcarriers and
                // is optimal for a single receive antenna.
                let eq = rx_sc[k] * h_est[k].conj();
                pbch_llrs.push(eq.re);
                pbch_llrs.push(eq.im);
            }
        }

        if pbch_llrs.len() != 480 {
            return None; // sanity check
        }
        Some(pbch_llrs)
    }
}

// ==============================================================================
// 4. HARDWARE / SDR THREAD MODULE
// ==============================================================================
fn run_sdr_thread(
    mode: ScanMode, 
    cfg: ScannerConfig, 
    tx: Sender<AppMessage>, 
    stop: Arc<AtomicBool>,
    cfo_min_hz: f32,
    cfo_max_hz: f32,
    cfo_step_hz: f32,
) {
    let _ = tx.send(AppMessage::Log("Initializing USRP...".to_string()));
    let mut usrp = match Usrp::open("type=b200") {
        Ok(u) => u, Err(_) => {
            let _ = tx.send(AppMessage::Log("USRP Error. Is it plugged in?".to_string())); 
            let _ = tx.send(AppMessage::SweepComplete);
            return;
        }
    };
    
    usrp.set_rx_sample_rate(config::SAMPLE_RATE, 0).unwrap();
    usrp.set_rx_gain(50.0, 0, "").unwrap();
    usrp.set_rx_antenna("RX2", 0).unwrap();

    let _ = tx.send(AppMessage::Log("Pre-computing Reference Waveforms...".to_string()));
    let pss_refs: Vec<_> = config::PSS_ROOTS.iter().map(|&u| dsp::generate_time_domain_pss(u, config::FFT_SIZE)).collect();
    let sss_refs = lte::precompute_sss();
    
    let num_samples = (config::SAMPLE_RATE * 0.020) as usize; // 20ms buffer
    let mut rx_buffer = vec![Complex32::new(0.0, 0.0); num_samples];

    let is_sweep = !matches!(mode, ScanMode::TargetCell(_));

    let freqs = match mode {
        ScanMode::EarfcnList(e) => e.into_iter().filter_map(|x| dsp::earfcn_to_freq(x).map(|f| (f, format!("EARFCN {}", x)))).collect(),
        ScanMode::Continuous { start_mhz, end_mhz, step_mhz } => {
            let mut f = Vec::new(); let mut c = start_mhz;
            while c <= end_mhz { f.push((c * 1e6, format!("{:.2} MHz", c))); c += step_mhz; }
            f
        },
        ScanMode::TargetCell(f) => vec![(f, format!("{:.2} MHz", f / 1e6))],
    };

    let _ = tx.send(AppMessage::Log(format!("Starting scan targeting {} frequencies...", freqs.len())));

    // State trackers for Frequency-Domain CFAR (Window of 3)
    let mut prev_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;
    let mut curr_sweep: Option<(f64, String, u16, u16, usize, f32, bool)> = None;

    for (freq, label) in freqs {
        if stop.load(Ordering::Relaxed) { break; }
        usrp.set_rx_frequency(&TuneRequest::with_frequency(freq), 0).unwrap();
        thread::sleep(Duration::from_millis(50)); 

        let mut rx_stream = usrp.get_rx_stream(&StreamArgs::new("fc32")).unwrap();
        rx_stream.send_command(&StreamCommand { command_type: StreamCommandType::CountAndDone(num_samples as u64), time: StreamTime::Now }).unwrap();
        
        let mut r = 0;
        while r < num_samples {
            let c = std::cmp::min(2000, num_samples - r);
            if rx_stream.receive_simple(&mut rx_buffer[r..r+c]).is_err() { break; }
            r += c;
        }

        let mut cell_found = false;
        let mut highest_magnitude = 0.0;
        let mut best_root_idx = 0;
        let mut pss_peak_index = 0;
        let mut final_n_id_1 = 0;
        let mut pci = 0;

        for (i, pss_ref) in pss_refs.iter().enumerate() {
            let mut raw_max = 0.0;
            for j in 0..(rx_buffer.len() - pss_ref.len()) {
                let mut corr = Complex32::new(0.0, 0.0);
                for k in 0..pss_ref.len() {
                    corr += rx_buffer[j + k] * pss_ref[k].conj(); 
                }
                if corr.norm() > raw_max { raw_max = corr.norm(); }
            }
            if raw_max > highest_magnitude { highest_magnitude = raw_max; }

            if let Some((peak_idx, magnitude)) = dsp::find_pss_peak(&rx_buffer, pss_ref, 6.0, cfg.time_cfar) {
                if magnitude >= highest_magnitude && magnitude > cfg.squelch {
                    best_root_idx = i;
                    pss_peak_index = peak_idx;
                    cell_found = true;
                }
            }
        }

        if cell_found {
            let (n_id_1, _, is_sf0) = lte::extract_sss(&rx_buffer, pss_peak_index, best_root_idx, &sss_refs);
            final_n_id_1 = n_id_1;
            pci = 3 * n_id_1 + (best_root_idx as u16);

            // If we are in Deep Analyzer Mode, decode PBCH immediately and break
            if !is_sweep {
                // In LTE FDD slot 1 the symbol order is:
                //   [PBCH0][PBCH1][PBCH2][PBCH3][sym4][sym5][PSS]
                // Offset from start of PBCH CP to start of PSS useful data:
                //   138 + 5×137 + 9 = 832 samples
                // PBCH is BEFORE the PSS → go back 832 samples from PSS data start.
                const PBCH_TO_PSS: usize = 832;
                let samples_5ms = (config::SAMPLE_RATE * 0.005) as usize;

                let sf0_pss_index = if is_sf0 {
                    pss_peak_index
                } else if pss_peak_index >= samples_5ms {
                    pss_peak_index - samples_5ms
                } else {
                    pss_peak_index + samples_5ms
                };

                if sf0_pss_index < PBCH_TO_PSS {
                    let _ = tx.send(AppMessage::Log(
                        "[ERR] PSS too close to buffer start.".into()));
                    break;
                }
                let pbch_start = sf0_pss_index - PBCH_TO_PSS;

                let sf_label = if is_sf0 { "SF0" } else { "SF5" };
                let _ = tx.send(AppMessage::Log(format!(
                    "[DBG] PCI={} SSS={} | sf0_pss={} pbch_start={}", pci, sf_label, sf0_pss_index, pbch_start
                )));


                let mut decoded = false;
                let mut cfo = cfo_min_hz;
                while cfo <= cfo_max_hz + 0.5 {
                    let mut cfo_rx = rx_buffer.clone();
                    let phase_inc = -2.0 * std::f32::consts::PI * cfo / config::SAMPLE_RATE as f32;
                    for (i, sample) in cfo_rx.iter_mut().enumerate() {
                        let phase = phase_inc * (i as f32);
                        *sample *= Complex32::new(phase.cos(), phase.sin());
                    }

                    // Use sf0_pss_index so h_avg is estimated from the PSS closest to PBCH
                    if let Some(llrs) = lte::extract_pbch_llrs(&cfo_rx, sf0_pss_index, pci, pbch_start) {
                        // Normalize LLRs to unit RMS before display so constellation fits ±2
                        let rms = (llrs.iter().map(|x| x * x).sum::<f32>() / llrs.len() as f32).sqrt();
                        let scale = if rms > 1e-6 { 1.0 / rms } else { 1.0 };
                        let const_pts: Vec<[f64; 2]> = llrs.chunks(2)
                            .map(|c| [(c[0] * scale) as f64, (c[1] * scale) as f64])
                            .collect();
                        let _ = tx.send(AppMessage::ConstellationUpdate(const_pts));

                        let _ = tx.send(AppMessage::Log(format!("  [CFO {:+.1}kHz] rms={:.3}",
                            cfo / 1000.0, rms)));
                        if let Some(msg) = pbch_decoder::decode(llrs, pci, freq / 1e6, &tx) {
                            let _ = tx.send(msg);
                            decoded = true;
                            break;
                        }
                    }
                    cfo += cfo_step_hz;
                }



                if !decoded {
                    let _ = tx.send(AppMessage::Log("Failed to decode PBCH across all CFOs and Phases.".into()));
                }
                break;
            }
        } else {
            if !is_sweep {
                let _ = tx.send(AppMessage::Log(format!("No PSS peak exceeded squelch. Max magnitude was {:.2}", highest_magnitude)));
            }
        }

        // --- SWEEP MODE LOGIC: 1-Step CFAR Delay Plotting ---
        if is_sweep {
            let next_sweep = (freq / 1e6, label.clone(), pci, final_n_id_1, best_root_idx, highest_magnitude, cell_found);

            if let Some(curr) = &curr_sweep {
                let mut is_local_max = true;
                
                if let Some(prev) = &prev_sweep {
                    if (curr.0 - prev.0).abs() <= cfg.freq_cfar && curr.5 < prev.5 {
                        is_local_max = false;
                    }
                }
                if (next_sweep.0 - curr.0).abs() <= cfg.freq_cfar && curr.5 <= next_sweep.5 {
                    is_local_max = false;
                }

                let is_valid_cell = curr.6 && is_local_max;

                let _ = tx.send(AppMessage::PlotPoint { freq_mhz: curr.0, magnitude: curr.5, is_cell: is_valid_cell });
                
                if is_valid_cell {
                    let _ = tx.send(AppMessage::Log(format!(
                        "[+] CELL FOUND | {} | PCI: {} (N_ID_1: {}, N_ID_2: {}) | Mag: {:.2}",
                        curr.1, curr.2, curr.3, curr.4, curr.5
                    )));
                }
            }

            prev_sweep = curr_sweep;
            curr_sweep = Some(next_sweep);
        }
    }

    // Flush the final sweep frequency
    if is_sweep {
        if let Some(curr) = curr_sweep {
            let mut is_local_max = true;
            if let Some(prev) = &prev_sweep {
                if (curr.0 - prev.0).abs() <= cfg.freq_cfar && curr.5 < prev.5 {
                    is_local_max = false;
                }
            }
            let is_valid_cell = curr.6 && is_local_max;
            
            let _ = tx.send(AppMessage::PlotPoint { freq_mhz: curr.0, magnitude: curr.5, is_cell: is_valid_cell });
            
            if is_valid_cell {
                let _ = tx.send(AppMessage::Log(format!(
                    "[+] CELL FOUND | {} | PCI: {} (N_ID_1: {}, N_ID_2: {}) | Mag: {:.2}",
                    curr.1, curr.2, curr.3, curr.4, curr.5
                )));
            }
        }
    }

    let _ = tx.send(AppMessage::Log("Task fully complete.".to_string()));
    let _ = tx.send(AppMessage::SweepComplete);
}

// ==============================================================================
// 5. GUI MODULE
// ==============================================================================
#[derive(PartialEq)]
enum UiTab { Scanner, CellAnalyzer }

#[derive(PartialEq)]
enum UiSweepMode { Earfcn, Continuous }

struct ScannerApp {
    active_tab: UiTab,
    sweep_mode: UiSweepMode,
    
    // Inputs
    earfcn_input: String,
    cont_start: String,
    cont_end: String,
    cont_step: String,
    squelch_input: String,
    time_cfar_input: String,
    freq_cfar_input: String,
    target_input: String,
    /// Single CFO to apply when capturing constellation / decoding (kHz)
    cfo_khz: String,

    mib_stats: Option<(f64, u16, String, u32, u8, String)>, 
    constellation_points: Vec<[f64; 2]>,
    
    is_scanning: bool,
    logs: Vec<String>,
    plot_noise: Vec<[f64; 2]>,
    plot_cells: Vec<[f64; 2]>,
    
    stop_signal: Arc<AtomicBool>,
    rx: Receiver<AppMessage>,
    tx: Sender<AppMessage>,
}

impl ScannerApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = unbounded();
        Self {
            active_tab: UiTab::Scanner,
            sweep_mode: UiSweepMode::Continuous,
            earfcn_input: "1329, 1500, 2850, 3102".to_string(),
            cont_start: "1800.0".to_string(),
            cont_end: "1880.0".to_string(),
            cont_step: "0.5".to_string(),
            squelch_input: "15000.0".to_string(),
            time_cfar_input: "100".to_string(),
            freq_cfar_input: "2.0".to_string(),
            target_input: "1815.0".to_string(),
            cfo_khz: "0".to_string(),
            mib_stats: None,
            constellation_points: Vec::new(),
            is_scanning: false, 
            logs: Vec::new(),
            plot_noise: Vec::new(),
            plot_cells: Vec::new(),
            stop_signal: Arc::new(AtomicBool::new(false)),
            rx, tx,
        }
    }
}

impl eframe::App for ScannerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AppMessage::Log(t) => self.logs.push(t),
                AppMessage::SweepComplete => self.is_scanning = false,
                AppMessage::ConstellationUpdate(pts) => self.constellation_points = pts,
                AppMessage::PlotPoint { freq_mhz, magnitude, is_cell } => {
                    let point = [freq_mhz, magnitude as f64];
                    if is_cell { self.plot_cells.push(point); } 
                    else { self.plot_noise.push(point); }
                },
                AppMessage::MibDecoded { freq_mhz, pci, bandwidth, sfn, antennas, phich } => {
                    self.mib_stats = Some((freq_mhz, pci, bandwidth, sfn, antennas, phich));
                    self.logs.push(format!("[+] Decoded MIB for PCI {}", pci));
                }
            }
        }

        if self.is_scanning { ctx.request_repaint(); }

        egui::TopBottomPanel::top("tabs").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.active_tab, UiTab::Scanner, "📡 Spectrum Scanner");
                ui.selectable_value(&mut self.active_tab, UiTab::CellAnalyzer, "🔍 Targeted Cell Analyzer");
            });
        });

        egui::SidePanel::left("controls").min_width(260.0).show(ctx, |ui| {
            ui.add_space(10.0);
            
            ui.add_enabled_ui(!self.is_scanning, |ui| {
                if self.active_tab == UiTab::Scanner {
                    ui.heading("Sweep Controls");
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut self.sweep_mode, UiSweepMode::Earfcn, "EARFCN List");
                        ui.selectable_value(&mut self.sweep_mode, UiSweepMode::Continuous, "Continuous");
                    });
                    ui.add_space(10.0);

                    if self.sweep_mode == UiSweepMode::Earfcn {
                        ui.label("EARFCNs (comma separated):");
                        ui.text_edit_multiline(&mut self.earfcn_input);
                    } else {
                        ui.horizontal(|ui| { ui.label("Start (MHz):"); ui.text_edit_singleline(&mut self.cont_start); });
                        ui.horizontal(|ui| { ui.label("End (MHz):  "); ui.text_edit_singleline(&mut self.cont_end); });
                        ui.horizontal(|ui| { ui.label("Step (MHz): "); ui.text_edit_singleline(&mut self.cont_step); });
                    }

                    ui.add_space(10.0);
                    ui.horizontal(|ui| { ui.label("Min Mag (Squelch):"); ui.text_edit_singleline(&mut self.squelch_input); });
                    ui.horizontal(|ui| { ui.label("Time CFAR (Samples):"); ui.text_edit_singleline(&mut self.time_cfar_input); });
                    ui.horizontal(|ui| { ui.label("Freq CFAR (MHz):"); ui.text_edit_singleline(&mut self.freq_cfar_input); });
                    
                } else {
                    ui.heading("Deep Cell Analyzer");
                    ui.label("Target Frequency (MHz) or EARFCN:");
                    ui.text_edit_singleline(&mut self.target_input);
                    ui.add_space(8.0);
                    ui.label("Carrier Frequency Offset (kHz):");
                    ui.horizontal(|ui| {
                        // Decrement button
                        if ui.small_button("−1").clicked() {
                            let v = self.cfo_khz.parse::<f32>().unwrap_or(0.0) - 1.0;
                            self.cfo_khz = format!("{:.1}", v);
                        }
                        if ui.small_button("−0.1").clicked() {
                            let v = self.cfo_khz.parse::<f32>().unwrap_or(0.0) - 0.1;
                            self.cfo_khz = format!("{:.1}", v);
                        }
                        ui.add(egui::TextEdit::singleline(&mut self.cfo_khz).desired_width(55.0));
                        if ui.small_button("+0.1").clicked() {
                            let v = self.cfo_khz.parse::<f32>().unwrap_or(0.0) + 0.1;
                            self.cfo_khz = format!("{:.1}", v);
                        }
                        if ui.small_button("+1").clicked() {
                            let v = self.cfo_khz.parse::<f32>().unwrap_or(0.0) + 1.0;
                            self.cfo_khz = format!("{:.1}", v);
                        }
                    });
                    ui.label(egui::RichText::new(
                        "ℹ️  Adjust CFO until constellation clusters\n   at ±0.71 on both I and Q axes."
                    ).small().weak());
                }
            });
            
            ui.add_space(15.0);
            if !self.is_scanning {
                let btn_text = if self.active_tab == UiTab::Scanner { "▶ Start Sweep" } else { "▶ Decode MIB" };
                
                if ui.button(btn_text).clicked() {
                    self.is_scanning = true;
                    self.stop_signal.store(false, Ordering::Relaxed);
                    self.logs.clear();
                    self.plot_cells.clear();
                    self.plot_noise.clear();
                    self.mib_stats = None;
                    self.constellation_points.clear();
                    
                    let cfg = ScannerConfig {
                        squelch: self.squelch_input.parse().unwrap_or(15000.0),
                        time_cfar: self.time_cfar_input.parse().unwrap_or(100),
                        freq_cfar: self.freq_cfar_input.parse().unwrap_or(2.0),
                    };

                    let mode = if self.active_tab == UiTab::Scanner {
                        if self.sweep_mode == UiSweepMode::Earfcn {
                            ScanMode::EarfcnList(self.earfcn_input.split(',').filter_map(|s| s.trim().parse().ok()).collect())
                        } else {
                            ScanMode::Continuous {
                                start_mhz: self.cont_start.parse().unwrap_or(1800.0),
                                end_mhz: self.cont_end.parse().unwrap_or(1880.0),
                                step_mhz: self.cont_step.parse().unwrap_or(1.0),
                            }
                        }
                    } else {
                        let input: f64 = self.target_input.parse().unwrap_or(1800.0);
                        let target_hz = if input < 10000.0 { dsp::earfcn_to_freq(input as u32).unwrap() } else { input * 1e6 };
                        ScanMode::TargetCell(target_hz)
                    };

                    let cfo_hz = self.cfo_khz.parse::<f32>().unwrap_or(0.0) * 1000.0;
                    let stop_clone = Arc::clone(&self.stop_signal);
                    let tx_clone = self.tx.clone();
                    thread::spawn(move || run_sdr_thread(mode, cfg, tx_clone, stop_clone, cfo_hz, cfo_hz, 1000.0));

                }
            } else {
                if ui.button("⏹ Stop").clicked() { 
                    self.stop_signal.store(true, Ordering::Relaxed); 
                    self.logs.push("Stopping task...".to_string());
                }
            }
            
            ui.separator();
            ui.heading("Log Output");
            egui::ScrollArea::vertical().stick_to_bottom(true).show(ui, |ui| {
                for log in &self.logs {
                    if log.contains("[+]") { ui.colored_label(egui::Color32::LIGHT_GREEN, log); } 
                    else { ui.label(log); }
                }
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if self.active_tab == UiTab::CellAnalyzer {
                // ── Two-column layout: MIB info left | QPSK constellation right ──
                ui.columns(2, |cols| {
                    // ── Left: MIB data ──
                    let ui = &mut cols[0];
                    ui.heading("Master Information Block (MIB)");
                    ui.separator();
                    if let Some((freq, pci, bw, sfn, ant, phich)) = &self.mib_stats {
                        ui.label(format!("Frequency : {:.4} MHz", freq));
                        ui.label(format!("Physical Cell ID : {}", pci));
                        ui.add_space(8.0);
                        egui::Grid::new("mib_grid").striped(true).spacing([30.0, 8.0]).show(ui, |ui| {
                            ui.label("Bandwidth:");  ui.strong(bw);              ui.end_row();
                            ui.label("SFN:");        ui.strong(sfn.to_string()); ui.end_row();
                            ui.label("Antennas:");   ui.strong(ant.to_string()); ui.end_row();
                            ui.label("PHICH:");      ui.strong(phich);           ui.end_row();
                        });
                    } else if self.is_scanning {
                        ui.label("⏳ Synchronizing and decoding PBCH…");
                    } else {
                        ui.label("Enter a frequency / EARFCN and click ▶ Decode MIB.");
                    }

                    // ── Right: QPSK constellation ──
                    let ui = &mut cols[1];
                    ui.heading("QPSK Constellation");
                    ui.separator();
                    let n_pts = self.constellation_points.len();
                    if n_pts == 0 {
                        ui.label("(constellation appears here after decoding)");
                    }
                    let const_pts = PlotPoints::new(self.constellation_points.clone());
                    // Ideal QPSK corners at ±1/√2
                    let r = std::f64::consts::FRAC_1_SQRT_2;
                    let ideal_pts = PlotPoints::new(vec![
                        [ r,  r], [-r,  r], [-r, -r], [ r, -r],
                    ]);
                    Plot::new("const_plot")
                        .data_aspect(1.0)
                        .x_axis_label("I (Re)")
                        .y_axis_label("Q (Im)")
                        .legend(Legend::default())
                        .show(ui, |plot_ui| {
                            plot_ui.hline(egui_plot::HLine::new("Q=0", 0.0)
                                .color(egui::Color32::DARK_GRAY).width(1.0));
                            plot_ui.vline(egui_plot::VLine::new("I=0", 0.0)
                                .color(egui::Color32::DARK_GRAY).width(1.0));
                            plot_ui.points(Points::new("Rx Symbols", const_pts)
                                .color(egui::Color32::from_rgb(30, 160, 255)).radius(2.5));
                            plot_ui.points(Points::new("Ideal QPSK", ideal_pts)
                                .color(egui::Color32::from_rgb(255, 70, 70)).radius(7.0)
                                .shape(egui_plot::MarkerShape::Cross));
                        });
                });
            } else {
                let noise_pts = PlotPoints::new(self.plot_noise.clone());
                let cell_pts = PlotPoints::new(self.plot_cells.clone());

                Plot::new("correlation_plot")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (MHz)")
                    .y_axis_label("Correlation Magnitude")
                    .show(ui, |plot_ui| {
                        plot_ui.points(Points::new("Noise / Background", noise_pts).color(egui::Color32::DARK_GRAY).radius(2.0));
                        plot_ui.points(Points::new("Valid LTE Cell (PCI)", cell_pts).color(egui::Color32::GREEN).radius(5.0));
                    });
            }
        });
    }
}

fn main() -> eframe::Result<()> {
    eframe::run_native("LTE Analyzer", eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1200.0, 700.0]),
        ..Default::default()
    }, Box::new(|cc| Ok(Box::new(ScannerApp::new(cc)))))
}