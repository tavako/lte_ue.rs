use crate::config::{FFT_SIZE, SSS_GROUPS};
use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f32::consts::PI;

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
            let corr_sf0_mag = corr_sf0.norm();
            if corr_sf0_mag > max_corr {
                max_corr = corr_sf0_mag;
                best_n_id_1 = n_id_1;
                is_subframe_0 = true;
            }

            let mut corr_sf5 = Complex32::new(0.0, 0.0);
            for n in 0..62 {
                corr_sf5 += sss_eq[n] * sf5_seqs[n_id_1][n];
            }
            let corr_sf5_mag = corr_sf5.norm();
            if corr_sf5_mag > max_corr {
                max_corr = corr_sf5_mag;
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

pub fn extract_pbch_equalized_symbols(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
    nof_ports: usize,
) -> Option<Vec<Complex32>> {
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
    let mut h0 = vec![Vec::new(); 4];
    for k in 0..72 {
        h0[0].push(h0_sym7[k]);
        h0[1].push(h0_sym7[k] * 0.75 + h0_sym11[k] * 0.25);
        h0[2].push(h0_sym7[k] * 0.50 + h0_sym11[k] * 0.50);
        h0[3].push(h0_sym7[k] * 0.25 + h0_sym11[k] * 0.75);
    }

    let mut h1 = vec![Vec::new(); 4];
    if nof_ports >= 2 {
        let h1_sym7 = estimate_h_sym(&symbols_fft[0], pci, 1, 0, 1);
        let h1_sym11 = estimate_h_sym(&symbols_fft[4], pci, 1, 4, 1);
        for k in 0..72 {
            h1[0].push(h1_sym7[k]);
            h1[1].push(h1_sym7[k] * 0.75 + h1_sym11[k] * 0.25);
            h1[2].push(h1_sym7[k] * 0.50 + h1_sym11[k] * 0.50);
            h1[3].push(h1_sym7[k] * 0.25 + h1_sym11[k] * 0.75);
        }
    }

    let mut h2 = vec![Vec::new(); 4];
    let mut h3 = vec![Vec::new(); 4];
    if nof_ports == 4 {
        if pss_index < 685 {
            return None;
        }
        let start_of_sym1 = pss_index - 685;
        if start_of_sym1 + fft_size > rx_buffer.len() {
            return None;
        }
        let mut sym1_buf = rx_buffer[start_of_sym1..start_of_sym1 + fft_size].to_vec();
        fft.process(&mut sym1_buf);
        let mut res_sym1 = Vec::with_capacity(72);
        for i in (fft_size - 36)..fft_size {
            res_sym1.push(sym1_buf[i]);
        }
        for i in 1..=36 {
            res_sym1.push(sym1_buf[i]);
        }

        let h2_sym1 = estimate_h_sym(&res_sym1, pci, 0, 1, 2);
        let h3_sym1 = estimate_h_sym(&res_sym1, pci, 0, 1, 3);

        let h2_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 2);
        let h3_sym8 = estimate_h_sym(&symbols_fft[1], pci, 1, 1, 3);

        for k in 0..72 {
            // Linear interpolation/extrapolation between slot 0 symbol 1 (idx 1) and slot 1 symbol 1 (idx 8)
            // PBCH symbols are at idx 7, 8, 9, 10
            h2[0].push(h2_sym1[k] * (1.0 / 7.0) + h2_sym8[k] * (6.0 / 7.0));
            h2[1].push(h2_sym8[k]);
            h2[2].push(h2_sym1[k] * (-1.0 / 7.0) + h2_sym8[k] * (8.0 / 7.0));
            h2[3].push(h2_sym1[k] * (-2.0 / 7.0) + h2_sym8[k] * (9.0 / 7.0));

            h3[0].push(h3_sym1[k] * (1.0 / 7.0) + h3_sym8[k] * (6.0 / 7.0));
            h3[1].push(h3_sym8[k]);
            h3[2].push(h3_sym1[k] * (-1.0 / 7.0) + h3_sym8[k] * (8.0 / 7.0));
            h3[3].push(h3_sym1[k] * (-2.0 / 7.0) + h3_sym8[k] * (9.0 / 7.0));
        }
    }

    let mut equalized = Vec::new();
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

        if nof_ports == 1 {
            for &k in &available {
                let y = symbols_fft[s][k];
                let h00 = h0[s][k];
                let denom = h00.norm_sqr() + 1e-5;
                equalized.push(y * h00.conj() / denom);
            }
        } else if nof_ports == 2 {
            for chunk in available.chunks_exact(2) {
                let k0 = chunk[0];
                let k1 = chunk[1];

                let y0 = symbols_fft[s][k0];
                let y1 = symbols_fft[s][k1];

                let h00 = h0[s][k0];
                let h01 = h0[s][k1];
                let h10 = h1[s][k0];
                let h11 = h1[s][k1];

                let hh = h00.norm_sqr() + h11.norm_sqr() + 1e-9;
                let x0_est = h00.conj() * y0 + h11 * y1.conj();
                let x1_est = -h10 * y0.conj() + h01.conj() * y1;

                equalized.push(x0_est * std::f32::consts::SQRT_2 / hh);
                equalized.push(x1_est * std::f32::consts::SQRT_2 / hh);
            }
        } else {
            let mut pair_idx = 0;
            for chunk in available.chunks_exact(2) {
                let k0 = chunk[0];
                let k1 = chunk[1];

                let y0 = symbols_fft[s][k0];
                let y1 = symbols_fft[s][k1];

                if pair_idx % 2 == 0 {
                    let h00 = h0[s][k0];
                    let h20 = h2[s][k0];
                    let h01 = h0[s][k1];
                    let h21 = h2[s][k1];

                    let x0_est = h00.conj() * y0 + h21 * y1.conj();
                    let denom_x0 = h00.norm_sqr() + h21.norm_sqr() + 1e-9;

                    let x1_est = -h20 * y0.conj() + h01.conj() * y1;
                    let denom_x1 = h20.norm_sqr() + h01.norm_sqr() + 1e-9;

                    equalized.push(x0_est * std::f32::consts::SQRT_2 / denom_x0);
                    equalized.push(x1_est * std::f32::consts::SQRT_2 / denom_x1);
                } else {
                    let h10 = h1[s][k0];
                    let h30 = h3[s][k0];
                    let h11 = h1[s][k1];
                    let h31 = h3[s][k1];

                    let x0_est = h10.conj() * y0 + h31 * y1.conj();
                    let denom_x0 = h10.norm_sqr() + h31.norm_sqr() + 1e-9;

                    let x1_est = -h30 * y0.conj() + h11.conj() * y1;
                    let denom_x1 = h30.norm_sqr() + h11.norm_sqr() + 1e-9;

                    equalized.push(x0_est * std::f32::consts::SQRT_2 / denom_x0);
                    equalized.push(x1_est * std::f32::consts::SQRT_2 / denom_x1);
                }
                pair_idx += 1;
            }
        }
    }
    Some(equalized)
}

pub fn extract_pbch_constellation(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
    nof_ports: usize,
) -> Option<Vec<[f64; 2]>> {
    let equalized = extract_pbch_equalized_symbols(rx_buffer, pss_index, pci, nof_ports)?;
    let const_pts = equalized
        .iter()
        .map(|sym| {
            let s = sym / std::f32::consts::SQRT_2;
            [s.re as f64, s.im as f64]
        })
        .collect();
    Some(const_pts)
}

pub fn extract_pbch_constellation_4port(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
) -> Option<Vec<[f64; 2]>> {
    extract_pbch_constellation(rx_buffer, pss_index, pci, 4)
}

pub fn qpsk_soft_demodulate(equalized: &[Complex32], swap_iq: bool) -> Vec<f32> {
    let mut llr = vec![0.0f32; 2 * equalized.len()];
    for (i, sym) in equalized.iter().enumerate() {
        if swap_iq {
            llr[2 * i] = sym.im * std::f32::consts::SQRT_2;
            llr[2 * i + 1] = sym.re * std::f32::consts::SQRT_2;
        } else {
            llr[2 * i] = sym.re * std::f32::consts::SQRT_2;
            llr[2 * i + 1] = sym.im * std::f32::consts::SQRT_2;
        }
    }
    llr
}

pub fn descramble_llrs(llr: &mut [f32], pci: u16) {
    let scram_seq = prbs_gen(pci as u32, llr.len());
    for i in 0..llr.len() {
        let c_i = scram_seq[i];
        let coef = if c_i == 0 { 1.0 } else { -1.0 };
        llr[i] *= coef;
    }
}

pub fn rate_recover_convolutional(input_seq: &[f32], out_len: usize) -> Vec<f32> {
    let ncols = 32;
    let perm_cc = [
        1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31, 0, 16, 8, 24, 4, 20, 12, 28, 2,
        18, 10, 26, 6, 22, 14, 30,
    ];
    let perm_cc_inv = [
        16, 0, 24, 8, 20, 4, 28, 12, 18, 2, 26, 10, 22, 6, 30, 14, 17, 1, 25, 9, 21, 5, 29, 13, 19,
        3, 27, 11, 23, 7, 31, 15,
    ];

    let nrows = (out_len / 3 - 1) / ncols + 1;
    let k_p = nrows * ncols;
    let mut ndummy = k_p as isize - (out_len / 3) as isize;
    if ndummy < 0 {
        ndummy = 0;
    }
    let ndummy = ndummy as usize;

    let mut tmp = vec![None; 3 * k_p];

    let mut k = 0;
    let mut j = 0;
    while k < input_seq.len() {
        let d_i = (j % k_p) / nrows;
        let d_j = (j % k_p) % nrows;

        if d_j * ncols + perm_cc[d_i] as usize >= ndummy {
            let val = input_seq[k];
            if tmp[j].is_none() {
                tmp[j] = Some(val);
            } else {
                tmp[j] = Some(tmp[j].unwrap() + val);
            }
            k += 1;
        }
        j += 1;
        if j == 3 * k_p {
            j = 0;
        }
    }

    let mut output = vec![0.0f32; out_len];
    for i in 0..(out_len / 3) {
        let d_i = (i + ndummy) / ncols;
        let d_j = (i + ndummy) % ncols;
        for col in 0..3 {
            let tmp_idx = k_p * col + perm_cc_inv[d_j] as usize * nrows + d_i;
            if let Some(o) = tmp[tmp_idx] {
                output[i * 3 + col] = o;
            } else {
                output[i * 3 + col] = 0.0;
            }
        }
    }

    output
}

#[derive(Clone, Copy)]
struct TrellisTransition {
    next_state: usize,
    outputs: [u8; 3],
}

fn build_trellis() -> [[TrellisTransition; 2]; 64] {
    let mut trellis = [[TrellisTransition {
        next_state: 0,
        outputs: [0; 3],
    }; 2]; 64];
    for p in 0..64 {
        let m1 = (p >> 5) & 1;
        let m2 = (p >> 4) & 1;
        let m3 = (p >> 3) & 1;
        let m4 = (p >> 2) & 1;
        let m5 = (p >> 1) & 1;
        let m6 = p & 1;

        for x in 0..2 {
            let next_state = (x << 5) | (p >> 1);
            let v0 = x ^ m2 ^ m3 ^ m5 ^ m6;
            let v1 = x ^ m1 ^ m2 ^ m3 ^ m6;
            let v2 = x ^ m1 ^ m2 ^ m4 ^ m6;
            trellis[p][x] = TrellisTransition {
                next_state,
                outputs: [v0 as u8, v1 as u8, v2 as u8],
            };
        }
    }
    trellis
}

pub fn viterbi_decode_tail_biting(llr: &[f32]) -> Vec<u8> {
    let block_len = 40;
    assert_eq!(llr.len(), 3 * block_len);

    let trellis = build_trellis();
    let num_blocks = 3;
    let total_steps = num_blocks * block_len;

    let mut path_metrics = vec![0.0f32; 64];
    let mut decisions = vec![[0; 64]; total_steps + 1];

    for step in 1..=total_steps {
        let mut next_path_metrics = vec![f32::INFINITY; 64];
        let llr_idx = (step - 1) % block_len;
        let r0 = llr[llr_idx * 3];
        let r1 = llr[llr_idx * 3 + 1];
        let r2 = llr[llr_idx * 3 + 2];

        for p in 0..64 {
            let prev_metric = path_metrics[p];
            if prev_metric == f32::INFINITY {
                continue;
            }

            for x in 0..2 {
                let trans = &trellis[p][x];
                let next_s = trans.next_state;

                let mut bm = 0.0f32;
                let r = [r0, r1, r2];
                for k in 0..3 {
                    let v = trans.outputs[k];
                    let cost = if v == 0 {
                        if r[k] < 0.0 { -r[k] } else { 0.0 }
                    } else {
                        if r[k] > 0.0 { r[k] } else { 0.0 }
                    };
                    bm += cost;
                }

                let new_metric = prev_metric + bm;
                if new_metric < next_path_metrics[next_s] {
                    next_path_metrics[next_s] = new_metric;
                    decisions[step][next_s] = p;
                }
            }
        }
        path_metrics = next_path_metrics;
    }

    let mut best_state = 0;
    let mut min_metric = f32::INFINITY;
    for s in 0..64 {
        if path_metrics[s] < min_metric {
            min_metric = path_metrics[s];
            best_state = s;
        }
    }

    let mut curr_state = best_state;
    for step in (81..=120).rev() {
        curr_state = decisions[step][curr_state];
    }

    let mut decoded = vec![0u8; block_len];
    for step in (41..=80).rev() {
        let prev_state = decisions[step][curr_state];
        let bit = (curr_state >> 5) & 1;
        decoded[step - 41] = bit as u8;
        curr_state = prev_state;
    }

    decoded
}

pub fn check_crc(bits: &[u8]) -> Option<u8> {
    if bits.len() != 40 {
        return None;
    }
    let mib_payload = &bits[0..24];
    let rx_crc = &bits[24..40];

    let mut crc_reg = [0u8; 16];
    let mut padded_bits = vec![0u8; 40];
    padded_bits[0..24].copy_from_slice(mib_payload);

    for i in 0..24 {
        let feedback = padded_bits[i] ^ crc_reg[0];
        for j in 0..15 {
            crc_reg[j] = crc_reg[j + 1];
        }
        crc_reg[15] = 0;

        if feedback == 1 {
            crc_reg[4] ^= 1; // x^12
            crc_reg[11] ^= 1; // x^5
            crc_reg[15] ^= 1; // 1
        }
    }

    let masks = [
        (1, vec![0u8; 16]),
        (2, vec![1u8; 16]),
        (4, vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]),
    ];

    for &(ports, ref mask) in &masks {
        let mut masked_crc = [0u8; 16];
        for j in 0..16 {
            masked_crc[j] = crc_reg[j] ^ mask[j];
        }
        if masked_crc == rx_crc {
            return Some(ports);
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct MibResult {
    pub bandwidth: String,
    pub phich: String,
    pub sfn: u32,
    pub antennas: u8,
}

pub fn unpack_mib(bits: &[u8], _is_subframe_0: bool) -> MibResult {
    let bw_val = ((bits[0] as usize) << 2) | ((bits[1] as usize) << 1) | (bits[2] as usize);
    let bandwidth = match bw_val {
        0 => "1.4 MHz (6 PRB)".to_string(),
        1 => "3 MHz (15 PRB)".to_string(),
        2 => "5 MHz (25 PRB)".to_string(),
        3 => "10 MHz (50 PRB)".to_string(),
        4 => "15 MHz (75 PRB)".to_string(),
        5 => "20 MHz (100 PRB)".to_string(),
        _ => format!("Unknown ({})", bw_val),
    };

    let phich_dur_val = bits[3];
    let phich_dur = if phich_dur_val == 1 {
        "Extended"
    } else {
        "Normal"
    };

    let phich_res_val = ((bits[4] as usize) << 1) | (bits[5] as usize);
    let phich_res = match phich_res_val {
        0 => "1/6",
        1 => "1/2",
        2 => "1",
        3 => "2",
        _ => "Unknown",
    };
    let phich = format!("{}, Resource: {}", phich_dur, phich_res);

    let mut sfn_msb = 0u32;
    for i in 6..14 {
        sfn_msb = (sfn_msb << 1) | (bits[i] as u32);
    }
    let sfn = sfn_msb * 4;

    MibResult {
        bandwidth,
        phich,
        sfn,
        antennas: 0,
    }
}

pub fn check_crc_for_port(bits: &[u8], nof_ports: usize) -> Option<u8> {
    if bits.len() != 40 {
        return None;
    }
    let mib_payload = &bits[0..24];
    let rx_crc = &bits[24..40];

    let mut crc_reg = [0u8; 16];
    let mut padded_bits = vec![0u8; 40];
    padded_bits[0..24].copy_from_slice(mib_payload);

    for i in 0..24 {
        let feedback = padded_bits[i] ^ crc_reg[0];
        for j in 0..15 {
            crc_reg[j] = crc_reg[j + 1];
        }
        crc_reg[15] = 0;

        if feedback == 1 {
            crc_reg[3] ^= 1; // x^12
            crc_reg[10] ^= 1; // x^5
            crc_reg[15] ^= 1; // 1
        }
    }

    let mask = match nof_ports {
        1 => vec![0u8; 16],
        2 => vec![1u8; 16],
        4 => vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        _ => return None,
    };

    let mut masked_crc = [0u8; 16];
    for j in 0..16 {
        masked_crc[j] = crc_reg[j] ^ mask[j];
    }
    if masked_crc == rx_crc {
        return Some(nof_ports as u8);
    }
    None
}

pub fn decode_mib_with_constellation(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
    is_subframe_0: bool,
) -> Option<(MibResult, Vec<[f64; 2]>)> {
    let nof_ports = 4;
    let equalized = extract_pbch_equalized_symbols(rx_buffer, pss_index, pci, nof_ports)?;
    let scram_seq = prbs_gen(pci as u32, 1920);

    for &swap_val in &[false, true] {
        let llr = qpsk_soft_demodulate(&equalized, swap_val);

        for &sign_val in &[-1.0f32, 1.0f32] {
            for &frame_idx in &[0, 1, 2, 3] {
                let mut descrambled = llr.clone();
                if sign_val != 1.0 {
                    for x in &mut descrambled {
                        *x *= sign_val;
                    }
                }

                // Descramble using scram_seq starting at frame_idx * 480
                for i in 0..480 {
                    let c_i = scram_seq[frame_idx * 480 + i];
                    let coef = if c_i == 0 { 1.0 } else { -1.0 };
                    descrambled[i] *= coef;
                }

                let mut full_input = vec![0.0f32; 1920];
                full_input[frame_idx * 480..(frame_idx + 1) * 480]
                    .copy_from_slice(&descrambled[0..480]);

                let rm_output = rate_recover_convolutional(&full_input, 120);

                let decoded_bits = viterbi_decode_tail_biting(&rm_output);

                let crc_res = check_crc_for_port(&decoded_bits, nof_ports);
                if let Some(antennas) = crc_res {
                    println!("[RUST DECODE SUCCESS] swap_val: {}, sign_val: {}, frame_idx: {}, antennas: {}", swap_val, sign_val, frame_idx, antennas);
                    println!("[RUST DECODE SUCCESS] bits: {:?}", decoded_bits);
                    let mut mib = unpack_mib(&decoded_bits, is_subframe_0);
                    mib.antennas = antennas;
                    mib.sfn += frame_idx as u32;

                    let const_pts = equalized
                        .iter()
                        .map(|sym| {
                            let s = sym / std::f32::consts::SQRT_2;
                            [s.re as f64, s.im as f64]
                        })
                        .collect();

                    return Some((mib, const_pts));
                }
            }
        }
    }
    None
}

pub fn decode_mib(
    rx_buffer: &[Complex32],
    pss_index: usize,
    pci: u16,
    is_subframe_0: bool,
) -> Option<MibResult> {
    decode_mib_with_constellation(rx_buffer, pss_index, pci, is_subframe_0).map(|(mib, _)| mib)
}
