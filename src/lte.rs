use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f32::consts::PI;
use crate::config::{FFT_SIZE, SSS_GROUPS};

pub fn precompute_sss() -> Vec<(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)> {
    let mut x = vec![0; 31];
    x[4] = 1;
    for i in 0..26 {
        x[i + 5] = (x[i + 2] + x[i]) % 2;
    }

    let mut c = vec![0; 31];
    c[4] = 1;
    for i in 0..26 {
        c[i + 5] = (c[i + 3] + c[i]) % 2;
    }

    let mut z = vec![0; 31];
    z[4] = 1;
    for i in 0..26 {
        z[i + 5] = (z[i + 4] + z[i + 2] + z[i + 1] + z[i]) % 2;
    }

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

                d_sf0[2 * n] = Complex32::new(s0 * c0, 0.0);
                d_sf0[2 * n + 1] = Complex32::new(s1 * c1 * z0, 0.0);

                d_sf5[2 * n] = Complex32::new(s1 * c0, 0.0);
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
    rx_buffer: &[Complex32],
    pss_peak_index: usize,
    n_id_2: usize,
    sss_refs: &[(Vec<Vec<Complex32>>, Vec<Vec<Complex32>>)],
) -> (u16, f32, bool) {
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);

    let mut pss_buffer = vec![Complex32::new(0.0, 0.0); FFT_SIZE];
    if pss_peak_index + FFT_SIZE <= rx_buffer.len() {
        pss_buffer.copy_from_slice(&rx_buffer[pss_peak_index..pss_peak_index + FFT_SIZE]);
    }
    fft.process(&mut pss_buffer);

    let mut pss_rx = Vec::with_capacity(62);
    for i in (FFT_SIZE - 31)..FFT_SIZE {
        pss_rx.push(pss_buffer[i]);
    }
    for i in 1..=31 {
        pss_rx.push(pss_buffer[i]);
    }

    let mut pss_ideal = Vec::with_capacity(62);
    let u = match n_id_2 {
        0 => 25,
        1 => 29,
        2 => 34,
        _ => 25,
    };
    for n in 0..=30 {
        let phase = -PI * (u as f32) * (n as f32) * ((n + 1) as f32) / 63.0;
        pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
    }
    for n in 31..=61 {
        let phase = -PI * (u as f32) * ((n + 1) as f32) * ((n + 2) as f32) / 63.0;
        pss_ideal.push(Complex32::new(phase.cos(), phase.sin()));
    }

    let mut h_est = Vec::with_capacity(62);
    for n in 0..62 {
        h_est.push(pss_rx[n] * pss_ideal[n].conj());
    }

    let cp_len = 9;
    let base_sss_start = pss_peak_index.saturating_sub(FFT_SIZE + cp_len);
    let mut best_n_id_1 = 0;
    let mut max_corr = 0.0;
    let mut is_subframe_0 = true;
    let (sf0_seqs, sf5_seqs) = &sss_refs[n_id_2];

    for offset in -2_isize..=2_isize {
        let sss_start_isize = base_sss_start as isize + offset;
        if sss_start_isize < 0 {
            continue;
        }

        let sss_start = sss_start_isize as usize;
        if sss_start + FFT_SIZE > rx_buffer.len() {
            continue;
        }

        let mut sss_buffer = rx_buffer[sss_start..sss_start + FFT_SIZE].to_vec();
        fft.process(&mut sss_buffer);

        let mut sss_rx = Vec::with_capacity(62);
        for i in (FFT_SIZE - 31)..FFT_SIZE {
            sss_rx.push(sss_buffer[i]);
        }
        for i in 1..=31 {
            sss_rx.push(sss_buffer[i]);
        }

        let mut sss_eq = Vec::with_capacity(62);
        for n in 0..62 {
            sss_eq.push(sss_rx[n] * h_est[n].conj());
        }

        for n_id_1 in 0..SSS_GROUPS {
            let mut corr_sf0 = Complex32::new(0.0, 0.0);
            for n in 0..62 {
                corr_sf0 += sss_eq[n] * sf0_seqs[n_id_1][n];
            }
            if corr_sf0.re > max_corr {
                max_corr = corr_sf0.re;
                best_n_id_1 = n_id_1;
                is_subframe_0 = true;
            }

            let mut corr_sf5 = Complex32::new(0.0, 0.0);
            for n in 0..62 {
                corr_sf5 += sss_eq[n] * sf5_seqs[n_id_1][n];
            }
            if corr_sf5.re > max_corr {
                max_corr = corr_sf5.re;
                best_n_id_1 = n_id_1;
                is_subframe_0 = false;
            }
        }
    }

    (best_n_id_1 as u16, max_corr, is_subframe_0)
}

pub fn prbs_gen(c_init: u32, len: usize) -> Vec<u8> {
    let mut x1: u32 = 1;
    let mut x2: u32 = c_init;
    let mut seq = Vec::with_capacity(len);

    for _ in 0..1600 {
        let x1_next = ((x1 >> 3) ^ x1) & 1;
        x1 = (x1 >> 1) | (x1_next << 30);

        let x2_next = ((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & 1;
        x2 = (x2 >> 1) | (x2_next << 30);
    }

    for _ in 0..len {
        let x1_next = ((x1 >> 3) ^ x1) & 1;
        let out1 = x1 & 1;
        x1 = (x1 >> 1) | (x1_next << 30);

        let x2_next = ((x2 >> 3) ^ (x2 >> 2) ^ (x2 >> 1) ^ x2) & 1;
        let out2 = x2 & 1;
        x2 = (x2 >> 1) | (x2_next << 30);

        seq.push((out1 ^ out2) as u8);
    }
    seq
}

pub fn generate_crs(pci: u16, ns: usize, l: usize) -> Vec<Complex32> {
    let c_init = (1024 * (7 * (ns as u32 + 1) + l as u32 + 1) * (2 * pci as u32 + 1)
        + 2 * pci as u32
        + 1) as u32;
    let seq = prbs_gen(c_init, 440);
    let mut crs = Vec::with_capacity(12);
    for m_prime in 0..12 {
        let m = m_prime + 104; // N_max_RB_DL = 110, N_RB_DL = 6. m = m_prime + 110 - 6
        let re = (1.0 - 2.0 * seq[2 * m] as f32) * std::f32::consts::FRAC_1_SQRT_2;
        let im = (1.0 - 2.0 * seq[2 * m + 1] as f32) * std::f32::consts::FRAC_1_SQRT_2;
        crs.push(Complex32::new(re, im));
    }
    crs
}

fn interpolate_h(h_ls: &[(usize, Complex32)]) -> Vec<Complex32> {
    let mut h_full = vec![Complex32::new(0.0, 0.0); 72];
    for k in 0..72 {
        let mut left = h_ls[0];
        let mut right = h_ls[h_ls.len() - 1];
        for &(idx, val) in h_ls {
            if idx <= k {
                left = (idx, val);
            }
        }
        for &(idx, val) in h_ls.iter().rev() {
            if idx >= k {
                right = (idx, val);
            }
        }
        if left.0 == right.0 {
            h_full[k] = left.1;
        } else {
            let weight_r = (k - left.0) as f32 / (right.0 - left.0) as f32;
            let weight_l = 1.0 - weight_r;
            h_full[k] = left.1 * weight_l + right.1 * weight_r;
        }
    }
    h_full
}

fn estimate_h_sym(
    fft_sym: &[Complex32],
    pci: u16,
    ns: usize,
    l: usize,
    port: usize,
) -> Vec<Complex32> {
    let v_shift = (pci % 6) as usize;
    let v = match (port, l, ns % 2) {
        (0, 0, _) => 0,
        (0, 4, _) => 3,
        (1, 0, _) => 3,
        (1, 4, _) => 0,
        (2, 1, 0) => 0,
        (2, 1, 1) => 3,
        (3, 1, 0) => 3,
        (3, 1, 1) => 0,
        _ => panic!("Invalid CRS port/l/ns"),
    };
    let crs_seq = generate_crs(pci, ns, l);
    let mut h_ls = Vec::new();
    for m_prime in 0..12 {
        let k_rel = 6 * m_prime + (v + v_shift) % 6;
        let y = fft_sym[k_rel];
        let x = crs_seq[m_prime];
        let h = y * x.conj();
        h_ls.push((k_rel, h));
    }
    interpolate_h(&h_ls)
}

pub fn extract_pbch_constellation_4port(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
) -> Option<Vec<[f64; 2]>> {
    let fft_size = FFT_SIZE;
    let mut planner = FftPlanner::new();
    let fft = planner.plan_fft_forward(fft_size);

    let mut symbols_fft = Vec::new();
    let mut current_idx = pss_index + fft_size;
    let timing_advance = 0;

    for s in 7..=11 {
        let cp_len = if s == 7 { 10 } else { 9 };
        current_idx += cp_len;
        let window_start = current_idx.saturating_sub(timing_advance);
        if window_start + fft_size > rx_buffer.len() {
            return None;
        }
        let mut sym_buf = rx_buffer[window_start..window_start + fft_size].to_vec();
        fft.process(&mut sym_buf);

        let mut res = Vec::with_capacity(72);
        for i in (fft_size - 36)..fft_size {
            res.push(sym_buf[i]);
        }
        for i in 1..=36 {
            res.push(sym_buf[i]);
        }
        symbols_fft.push(res);
        current_idx += fft_size;
    }

    let h0_sym7 = estimate_h_sym(&symbols_fft[0], pci, 1, 0, 0);
    let h0_sym11 = estimate_h_sym(&symbols_fft[4], pci, 1, 4, 0);
    let h1_sym7 = estimate_h_sym(&symbols_fft[0], pci, 1, 0, 1);
    let h1_sym11 = estimate_h_sym(&symbols_fft[4], pci, 1, 4, 1);

    let h2_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 2);
    let h3_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 3);

    let mut h0 = vec![Vec::new(); 4];
    let mut h1 = vec![Vec::new(); 4];
    for k in 0..72 {
        h0[0].push(h0_sym7[k]);
        h0[1].push(h0_sym7[k] * 0.75 + h0_sym11[k] * 0.25);
        h0[2].push(h0_sym7[k] * 0.50 + h0_sym11[k] * 0.50);
        h0[3].push(h0_sym7[k] * 0.25 + h0_sym11[k] * 0.75);

        h1[0].push(h1_sym7[k]);
        h1[1].push(h1_sym7[k] * 0.75 + h1_sym11[k] * 0.25);
        h1[2].push(h1_sym7[k] * 0.50 + h1_sym11[k] * 0.50);
        h1[3].push(h1_sym7[k] * 0.25 + h1_sym11[k] * 0.75);
    }
    let h2 = vec![
        h2_sym8.clone(),
        h2_sym8.clone(),
        h2_sym8.clone(),
        h2_sym8.clone(),
    ];
    let h3 = vec![
        h3_sym8.clone(),
        h3_sym8.clone(),
        h3_sym8.clone(),
        h3_sym8.clone(),
    ];

    let mut constellation = Vec::new();
    let mut pair_idx = 0;
    let v_shift = (pci % 6) as usize;

    for s in 0..4 {
        let sym_idx = s + 7;
        let mut available = Vec::new();
        for k in 0..72 {
            let is_crs = if sym_idx == 7 || sym_idx == 8 {
                k % 3 == v_shift % 3
            } else {
                false
            };
            if !is_crs {
                available.push(k);
            }
        }

        for chunk in available.chunks_exact(2) {
            let k0 = chunk[0];
            let k1 = chunk[1];

            let y0 = symbols_fft[s][k0];
            let y1 = symbols_fft[s][k1];

            if pair_idx % 2 == 0 {
                let h00 = h0[s][k0];
                let h20 = h2[s][k0];

                let x0_est = h00.conj() * y0 + h20 * y1.conj();
                let x1_est = h00.conj() * y1 - h20 * y0.conj();
                let denom = h00.norm_sqr() + h20.norm_sqr() + 1e-9;
                constellation.push([
                    x0_est.re as f64 / denom as f64,
                    x0_est.im as f64 / denom as f64,
                ]);
                constellation.push([
                    x1_est.re as f64 / denom as f64,
                    x1_est.im as f64 / denom as f64,
                ]);
            } else {
                let h10 = h1[s][k0];
                let h30 = h3[s][k0];

                let x0_est = h10.conj() * y0 + h30 * y1.conj();
                let x1_est = h10.conj() * y1 - h30 * y0.conj();
                let denom = h10.norm_sqr() + h30.norm_sqr() + 1e-9;
                constellation.push([
                    x0_est.re as f64 / denom as f64,
                    x0_est.im as f64 / denom as f64,
                ]);
                constellation.push([
                    x1_est.re as f64 / denom as f64,
                    x1_est.im as f64 / denom as f64,
                ]);
            }
            pair_idx += 1;
        }
    }
    Some(constellation)
}
