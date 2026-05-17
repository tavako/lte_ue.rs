pub fn rate_dematch_pbch(descrambled_llrs: &[f32]) -> Vec<f32> {
    // Step 1: Soft-combine all 16 repetitions (1920 → 120 LLRs).
    // The rate matcher cyclically repeats the 120-bit encoded payload 16 times.
    let mut circ = vec![0.0f32; 120];
    for (i, &llr) in descrambled_llrs.iter().enumerate() {
        circ[i % 120] += llr;
    }

    // Step 2: The 120 combined LLRs represent three separately-interleaved streams:
    //   circ[0..40]   = interleaved stream C0 (systematic bits)
    //   circ[40..80]  = interleaved stream C1 (parity 1)
    //   circ[80..120] = interleaved stream C2 (parity 2)
    //
    // Sub-block de-interleaver (TS 36.212 §5.1.4.1.1):
    // The forward interleaver writes K=40 bits into a 2×32 matrix (padded with 24
    // dummy bits at the front → positions 0..23 dummy, 24..63 real), permutes
    // columns by P, then reads out row-by-row skipping dummies.
    // The inverse maps each output index back to its source bit index.
    let p: [usize; 32] = [
        0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30,
        1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31,
    ];

    // Build de-interleave map: interleaved_output[i] → d_buffer[map[i]]
    //
    // The forward interleaver reads the permuted matrix ROW-BY-ROW:
    //   for row in 0..2, for col in 0..32:
    //     source = row*32 + P[col]
    //     if source >= 24: emit d[source-24]
    // The inverse must use the SAME scan order so map[out_idx] = source-24.
    let mut map = [0usize; 40];
    let mut out_idx = 0;
    for row in 0..2usize {
        for col in 0..32usize {
            let src = row * 32 + p[col];
            if src >= 24 {
                map[out_idx] = src - 24;
                out_idx += 1;
            }
        }
    }

    // Step 3: Apply inverse permutation to each stream independently.
    let mut d0 = vec![0.0f32; 40];
    let mut d1 = vec![0.0f32; 40];
    let mut d2 = vec![0.0f32; 40];
    for i in 0..40 {
        d0[map[i]] = circ[i];
        d1[map[i]] = circ[40 + i];
        d2[map[i]] = circ[80 + i];
    }

    // Step 4: Merge into (d0, d1, d2) triplets expected by the Viterbi decoder.
    let mut out = Vec::with_capacity(120);
    for i in 0..40 {
        out.push(d0[i]);
        out.push(d1[i]);
        out.push(d2[i]);
    }
    out
}

/// Viterbi Decoder for LTE 1/3 Rate Tail-Biting Convolutional Code (K=7)
/// Inputs 120 LLRs and outputs the 40 hard bits (5 bytes: 3 for MIB, 2 for CRC).
pub fn viterbi_decode(rate_dematched_llrs: &[f32]) -> Result<[u8; 5], &'static str> {
    if rate_dematched_llrs.len() != 120 {
        return Err("Dematched LLR buffer must be exactly 120 bits long");
    }

    // 64 states for constraint length K=7
    let mut metrics = [0.0f32; 64];
    let mut paths = [0u64; 64]; // u64 perfectly holds our 40-bit payload history

    // LTE Generator Polynomials (Octal: 133, 171, 165)
    // Reversed because the shift register shifts left (D^0 is at LSB)
    let poly0: usize = 0x6D; 
    let poly1: usize = 0x4F;
    let poly2: usize = 0x57;

    // Because LTE uses a Tail-Biting code (the shift register doesn't start at 0, 
    // it starts with the last 6 bits of the payload), we run the 40-bit Viterbi loop 
    // twice. The first run acts as a "warm-up" to converge on the correct starting state.
    for _run in 0..2 {
        for i in 0..40 {
            let l0 = rate_dematched_llrs[i * 3];
            let l1 = rate_dematched_llrs[i * 3 + 1];
            let l2 = rate_dematched_llrs[i * 3 + 2];

            let mut next_metrics = [-1_000_000.0f32; 64];
            let mut next_paths = [0u64; 64];

            for prev_state in 0..64 {
                for input_bit in 0..2 {
                    // Shift register state transition
                    let shift_reg = (prev_state << 1) | input_bit;
                    let next_state = shift_reg & 0x3F; // Keep only bottom 6 bits

                    // Calculate expected parity bits
                    let p0 = (shift_reg & poly0).count_ones() % 2;
                    let p1 = (shift_reg & poly1).count_ones() % 2;
                    let p2 = (shift_reg & poly2).count_ones() % 2;

                    // Correlate expected bits against received LLRs
                    let branch_metric = 
                        (if p0 == 0 { l0 } else { -l0 }) +
                        (if p1 == 0 { l1 } else { -l1 }) +
                        (if p2 == 0 { l2 } else { -l2 });

                    let total_metric = metrics[prev_state] + branch_metric;

                    // Add-Compare-Select (ACS)
                    if total_metric > next_metrics[next_state] {
                        next_metrics[next_state] = total_metric;
                        // Push the input bit into the history path
                        next_paths[next_state] = (paths[prev_state] << 1) | (input_bit as u64);
                    }
                }
            }
            metrics = next_metrics;
            paths = next_paths;
        }
    }

    // Find the state with the highest confidence
    let mut best_state = 0;
    let mut max_metric = metrics[0];
    for state in 1..64 {
        if metrics[state] > max_metric {
            max_metric = metrics[state];
            best_state = state;
        }
    }

    // Extract the winning 40-bit path
    let best_path = paths[best_state];
    let mut decoded = [0u8; 5];
    
    // Shift the lowest 40 bits into 5 bytes
    for i in 0..5 {
        decoded[i] = ((best_path >> (32 - (i * 8))) & 0xFF) as u8;
    }

    Ok(decoded)
}

/// Checks the 16-bit CRC of the 40-bit payload and extracts the Antenna Mask.
/// Returns a tuple containing the clean 24-bit (3 byte) MIB and the number of Antennas.
pub fn check_pbch_crc(decoded_bytes: &[u8; 5]) -> Option<([u8; 3], u8)> {
    // CCITT-16 CRC Polynomial: x^16 + x^12 + x^5 + 1 (0x1021)
    let mut crc: u16 = 0x0000;

    // Calculate CRC over the first 24 bits (MIB)
    for i in 0..24 {
        let byte = decoded_bytes[i / 8];
        let bit = (byte >> (7 - (i % 8))) & 1;
        
        let msb = (crc >> 15) & 1;
        crc <<= 1;
        if msb ^ (bit as u16) == 1 {
            crc ^= 0x1021;
        }
    }

    // Read the embedded 16-bit CRC from the payload
    let received_crc = ((decoded_bytes[3] as u16) << 8) | (decoded_bytes[4] as u16);
    
    // XORing the calculated CRC against the received CRC reveals the antenna mask
    let mask = crc ^ received_crc;

    let antennas = match mask {
        0x0000 => 1,
        0xFFFF => 2,
        0x5555 => 4,
        _ => return None, // CRC failed, data is corrupt
    };

    let mib_payload = [decoded_bytes[0], decoded_bytes[1], decoded_bytes[2]];
    Some((mib_payload, antennas))
}