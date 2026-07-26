%% decode_lte.m
% A complete step-by-step LTE Baseband Receiver for MIB extraction.
% Reads 'matlab_lte.bin' and performs:
% 1. PSS sync & timing acquisition
% 2. SSS decoding & Physical Cell ID (PCI) detection
% 3. CRS pilot extraction & 4-port Channel Estimation
% 4. PBCH resource element extraction & SFBC-FSTD Equalization
% 5. QPSK soft demodulation (LLR generation)
% 6. Gold sequence descrambling
% 7. Convolutional unrate matching
% 8. Tail-biting Viterbi decoding
% 9. CRC-16 check & Blind Port Detection
% 10. MIB payload unpacking
clc;

fprintf('=== LTE MIB Step-by-Step Receiver ===\n');

%% 2. Load Time-Domain Baseband Signal
filename = 'recent_samples.bin';
if ~exist(filename, 'file')
    error('Could not find input file "%s". Run generate_mock_lte.m first.', filename);
end

fid = fopen(filename, 'rb');
raw_data = fread(fid, 'float32');
fclose(fid);

% Deinterleave real and imaginary to form complex samples
rx_signal = raw_data(1:2:end) + 1i * raw_data(2:2:end);
num_samples = length(rx_signal);

%% 1. Dynamic Configuration based on sample count (supports 20ms, 40ms, 100ms, 200ms, 400ms capture durations)
standard_rates = [1.92e6, 3.84e6, 7.68e6, 15.36e6, 23.04e6, 30.72e6];
candidate_fft_sizes = [128, 256, 512, 1024, 1536, 2048];
candidate_ndlrbs = [6, 15, 25, 50, 75, 100];
candidate_cp0 = [10, 20, 40, 80, 120, 160];
candidate_cpn = [9, 18, 36, 72, 108, 144];

best_diff = Inf;
best_idx = 1;
best_duration = 0.020;

for dur_target = [0.400, 0.200, 0.100, 0.040, 0.020]
    for idx = 1:length(standard_rates)
        expected_samples = standard_rates(idx) * dur_target;
        diff_val = abs(num_samples - expected_samples);
        if diff_val < best_diff
            best_diff = diff_val;
            best_idx = idx;
            best_duration = dur_target;
        end
    end
end

Fs = standard_rates(best_idx);
FFT_SIZE = candidate_fft_sizes(best_idx);
NDLRB = candidate_ndlrbs(best_idx);
CP_LEN_0 = candidate_cp0(best_idx);
CP_LEN_N = candidate_cpn(best_idx);

SLOT_LEN_SAMPLES = (FFT_SIZE * 7) + CP_LEN_0 + (CP_LEN_N * 6);
SF_LEN_SAMPLES = SLOT_LEN_SAMPLES * 2;

fprintf('[+] Loaded %d complex samples from %s (Duration: %.2f ms, Fs: %.2f MHz, FFT: %d)\n', ...
    num_samples, filename, num_samples / (Fs * 1e-3), Fs / 1e6, FFT_SIZE);


%% 3. Step 1: PSS Synchronization
fprintf('\n--- Step 1: PSS Synchronization ---\n');
% Generate 3 local time-domain PSS references (Roots 25, 29, 34)
pss_roots = [25, 29, 34];
pss_refs = zeros(3, FFT_SIZE);
for i = 1:3
    u = pss_roots(i);
    d_u = zeros(1, FFT_SIZE);
    
    % Zadoff-Chu sequence definition
    for n = 0:30
        phase = -pi * u * n * (n + 1) / 63;
        d_u(FFT_SIZE - 31 + n + 1) = exp(1i * phase);
    end
    for n = 31:61
        phase = -pi * u * (n + 1) * (n + 2) / 63;
        d_u(n - 30 + 1) = exp(1i * phase);
    end
    
    % IDFT and scale (matching rustfft inverse scaling)
    pss_refs(i, :) = ifft(d_u) * sqrt(FFT_SIZE);
end

% Perform cross-correlation
max_corr = 0;
pss_peak_index = 1;
best_root_idx = 1;

% Search over the first 5 subframes (5 ms) to guarantee we cover at least one PSS symbol (PSS is every 5 ms)
search_len = min(length(rx_signal) - FFT_SIZE, 5 * SF_LEN_SAMPLES);

for r = 1:3
    ref = pss_refs(r, :);
    % Fast cross-correlation using 1D convolution
    h = conj(ref(end:-1:1)).';
    corr_vector = conv(rx_signal(1 : search_len + FFT_SIZE - 1), h, 'valid');
    
    [mag_val, idx_val] = max(abs(corr_vector));
    if mag_val > max_corr
        max_corr = mag_val;
        pss_peak_index = idx_val;
        best_root_idx = r;
    end
end

n_id_2 = best_root_idx - 1;
fprintf('[+] PSS Match Found: Peak Index = %d, Magnitude = %.2f, N_ID_2 = %d (Root %d)\n', ...
    pss_peak_index, max_corr, n_id_2, pss_roots(best_root_idx));

%% 4. Step 2: SSS Detection
fprintf('\n--- Step 2: SSS Detection ---\n');
% Extract SSS time-domain window
% SSS is located in the symbol immediately preceding PSS (Symbol 5 vs Symbol 6 in slot 0)
% SSS start is PSS start - (FFT_SIZE + CP_LEN_N)
cp_len_sss = CP_LEN_N;
sss_start = pss_peak_index - (FFT_SIZE + cp_len_sss);

if sss_start < 1
    error('SSS starts before first sample. Timing sync failed.');
end

% Extract and perform FFT
sss_time = rx_signal(sss_start : sss_start + FFT_SIZE - 1);
sss_freq = fft(sss_time) / sqrt(FFT_SIZE);

% Extract SSS subcarriers (middle 62 subcarriers, excluding DC)
sss_rx = [sss_freq(FFT_SIZE - 31 + 1 : end); sss_freq(2 : 32)];

% PSS extraction for channel estimation on SSS
pss_time = rx_signal(pss_peak_index : pss_peak_index + FFT_SIZE - 1);
pss_freq = fft(pss_time) / sqrt(FFT_SIZE);
pss_rx = [pss_freq(FFT_SIZE - 31 + 1 : end); pss_freq(2 : 32)];

% Generate ideal PSS to estimate channel
u = pss_roots(best_root_idx);
pss_ideal = zeros(62, 1);
for n = 0:30
    phase = -pi * u * n * (n + 1) / 63;
    pss_ideal(n + 1) = exp(1i * phase);
end
for n = 31:61
    phase = -pi * u * (n + 1) * (n + 2) / 63;
    pss_ideal(n + 1) = exp(1i * phase);
end

% PSS Channel Estimate
h_est_pss = pss_rx .* conj(pss_ideal);

% Equalize SSS using the channel estimate from PSS
sss_eq = sss_rx .* conj(h_est_pss);

% Generate SSS Reference Sequences (for both Subframe 0 and 5)
% Follows standard 36.211 Section 6.11.2
x = zeros(1, 31);
x(5) = 1;
for i = 1:26
    x(i + 5) = mod(x(i + 2) + x(i), 2);
end
s_bpsk = 1 - 2*x;

c = zeros(1, 31);
c(5) = 1;
for i = 1:26
    c(i + 5) = mod(c(i + 3) + c(i), 2);
end
c_bpsk = 1 - 2*c;

z = zeros(1, 31);
z(5) = 1;
for i = 1:26
    z(i + 5) = mod(z(i + 4) + z(i + 2) + z(i + 1) + z(i), 2);
end
z_bpsk = 1 - 2*z;

best_n_id_1 = 0;
max_sss_corr = 0;
is_subframe_0 = true;

for n_id_1 = 0:167
    q_prime = floor(n_id_1 / 30);
    q = floor((n_id_1 + (q_prime * (q_prime + 1)) / 2) / 30);
    m_prime = n_id_1 + (q * (q + 1)) / 2;
    m0 = mod(m_prime, 31);
    m1 = mod(m0 + floor(m_prime / 31) + 1, 31);
    
    d_sf0 = zeros(62, 1);
    d_sf5 = zeros(62, 1);
    
    for n = 0:30
        s0 = s_bpsk(mod(n + m0, 31) + 1);
        s1 = s_bpsk(mod(n + m1, 31) + 1);
        c0 = c_bpsk(mod(n + n_id_2, 31) + 1);
        c1 = c_bpsk(mod(n + n_id_2 + 3, 31) + 1);
        z0 = z_bpsk(mod(n + mod(m0, 8), 31) + 1);
        z1 = z_bpsk(mod(n + mod(m1, 8), 31) + 1);
        
        d_sf0(2*n + 1) = s0 * c0;
        d_sf0(2*n + 2) = s1 * c1 * z0;
        
        d_sf5(2*n + 1) = s1 * c0;
        d_sf5(2*n + 2) = s0 * c1 * z1;
    end
    
    % Correlate
    corr0 = sum(sss_eq .* d_sf0);
    if abs(corr0) > max_sss_corr
        max_sss_corr = abs(corr0);
        best_n_id_1 = n_id_1;
        is_subframe_0 = true;
    end
    
    corr5 = sum(sss_eq .* d_sf5);
    if abs(corr5) > max_sss_corr
        max_sss_corr = abs(corr5);
        best_n_id_1 = n_id_1;
        is_subframe_0 = false;
    end
end

pci = 3 * best_n_id_1 + n_id_2;
fprintf('[+] SSS Match Found: N_ID_1 = %d, PCI = %d\n', best_n_id_1, pci);
fprintf('[+] Frame boundary detected: Subframe is %s\n', char(ternary(is_subframe_0, "0", "5")));

% Align peak index to Subframe 0 start
pss_peak_index_sf0 = pss_peak_index;
if ~is_subframe_0
    % If SSS says this was subframe 5, subframe 0 is 5 subframes away
    shift_val = SF_LEN_SAMPLES * 5;
    if pss_peak_index >= shift_val
        pss_peak_index_sf0 = pss_peak_index - shift_val;
    else
        pss_peak_index_sf0 = pss_peak_index + shift_val;
    end
    fprintf('[+] Adjusted PSS peak index to Subframe 0 start: %d\n', pss_peak_index_sf0);
end

% Subframe 0 starts exactly at: PSS Peak Index - (Symbol 6 start)
% Symbol 6 starts after 6 OFDM symbols and CPs
% Slot 0 length before Symbol 6 (PSS) active part is: CP0 + 6*CPn + 6*FFT_SIZE
subframe_0_start = pss_peak_index_sf0 - (CP_LEN_0 + 6*CP_LEN_N + 6*FFT_SIZE);
fprintf('[+] Coarse Subframe 0 Start Sample Index = %d\n', subframe_0_start);

%% 4b. Step 2b: Fine Frequency & Frame Synchronization (CRS-based)
fprintf('\n--- Step 2b: Fine Frequency & Frame Synchronization ---\n');

% 1. Fine Timing Synchronization via CRS Pilot Correlation
best_offset = 0;
max_crs_corr = 0;
vsh = mod(pci, 6);

for dt_try = -32:32
    sf0_cand = subframe_0_start + dt_try;
    if sf0_cand < 1 || sf0_cand + SF_LEN_SAMPLES > length(rx_signal)
        continue;
    end
    % Extract Symbol 0 of Subframe 0
    sym0_t = rx_signal(sf0_cand + CP_LEN_0 : sf0_cand + CP_LEN_0 + FFT_SIZE - 1);
    sym0_f = fft(sym0_t) / sqrt(FFT_SIZE);
    
    % Extract middle 600 subcarriers (50 PRBs)
    subcarriers_sym0 = [sym0_f(FFT_SIZE - NDLRB*6 + 1 : end); sym0_f(2 : NDLRB*6 + 1)];
    
    % CRS pilots for Tx Port 0 on Symbol 0 (ns=0, l=0)
    crs_seq0 = get_crs(pci, 0, 0, NDLRB);
    
    corr_sum = 0;
    for m_prime = 0 : (2 * NDLRB - 1)
        k_rel = 6 * m_prime + mod(0 + vsh, 6) + 1;
        y_pilot = subcarriers_sym0(k_rel);
        x_pilot = crs_seq0(m_prime + 1);
        corr_sum = corr_sum + y_pilot * conj(x_pilot);
    end
    
    if abs(corr_sum) > max_crs_corr
        max_crs_corr = abs(corr_sum);
        best_offset = dt_try;
    end
end

subframe_0_start = subframe_0_start + best_offset;
fprintf('[+] CRS Fine Frame Timing Sync: Adjusted by %d samples (New Subframe 0 Start: %d)\n', best_offset, subframe_0_start);

% 2. Fine CFO Estimation via CRS Pilot Phase Drift between Symbol 0 and Symbol 4
try
    % Extract Symbol 0 and Symbol 4 of Subframe 0
    sym0_t = rx_signal(subframe_0_start + CP_LEN_0 : subframe_0_start + CP_LEN_0 + FFT_SIZE - 1);
    sym0_f = fft(sym0_t) / sqrt(FFT_SIZE);
    sc0 = [sym0_f(FFT_SIZE - NDLRB*6 + 1 : end); sym0_f(2 : NDLRB*6 + 1)];
    
    sym4_start = subframe_0_start + CP_LEN_0 + FFT_SIZE + 3*(CP_LEN_N + FFT_SIZE);
    sym4_t = rx_signal(sym4_start + CP_LEN_N : sym4_start + CP_LEN_N + FFT_SIZE - 1);
    sym4_f = fft(sym4_t) / sqrt(FFT_SIZE);
    sc4 = [sym4_f(FFT_SIZE - NDLRB*6 + 1 : end); sym4_f(2 : NDLRB*6 + 1)];
    
    crs_seq0 = get_crs(pci, 0, 0, NDLRB);
    crs_seq4 = get_crs(pci, 0, 4, NDLRB);
    
    phase_prod = 0;
    for m_prime = 0 : (2 * NDLRB - 1)
        k_rel0 = 6 * m_prime + mod(0 + vsh, 6) + 1;
        k_rel4 = 6 * m_prime + mod(3 + vsh, 6) + 1;
        
        h0 = sc0(k_rel0) * conj(crs_seq0(m_prime + 1));
        h4 = sc4(k_rel4) * conj(crs_seq4(m_prime + 1));
        phase_prod = phase_prod + h4 * conj(h0);
    end
    
    dt_sec = ((FFT_SIZE + CP_LEN_0) + 3*(FFT_SIZE + CP_LEN_N)) / Fs;
    cfo_fine_hz = angle(phase_prod) / (2 * pi * dt_sec);
    
    t_vec = (0 : length(rx_signal) - 1).' / Fs;
    rx_signal = rx_signal .* exp(-1i * 2 * pi * cfo_fine_hz * t_vec);
    fprintf('[+] CRS Fine CFO Estimated & Corrected: %.3f Hz\n', cfo_fine_hz);
catch ME_cfo
    fprintf('[!] CRS Fine CFO estimation error: %s\n', ME_cfo.message);
end

%% Export Cleaned Waveform to N5110A Format (recent_samples_n5110a.bin + .TXT Header)
fprintf('\n--- Exporting N5110A Waveform & Data Header File ---\n');
try
    % Normalize signal to full-scale int16 range [-32767, +32767]
    peak_mag = max(abs([real(rx_signal); imag(rx_signal)]));
    if peak_mag > 0
        scale_n5110 = 32767 / peak_mag;
    else
        scale_n5110 = 1;
    end
    
    i_16 = int16(round(real(rx_signal) * scale_n5110));
    q_16 = int16(round(imag(rx_signal) * scale_n5110));
    
    % Interleave I and Q into [I1, Q1, I2, Q2, ...]
    n5110_iq = zeros(2 * length(rx_signal), 1, 'int16');
    n5110_iq(1:2:end) = i_16;
    n5110_iq(2:2:end) = q_16;
    
    % 1. Write N5110A Waveform File (Little-Endian int16)
    n5110_bin = 'recent_samples_n5110a.bin';
    fid_le = fopen(n5110_bin, 'wb', 'ieee-le');
    fwrite(fid_le, n5110_iq, 'int16');
    fclose(fid_le);
    
    % 2. Write Keysight 89600 VSA Data Header File (.bin.TXT) for N5110A
    hdr_txt_n5110 = 'recent_samples_n5110a.bin.TXT';
    fid_hdr = fopen(hdr_txt_n5110, 'w');
    fprintf(fid_hdr, 'InputZoom\tTRUE\n');
    fprintf(fid_hdr, 'InputCenter\t0.0\n');
    fprintf(fid_hdr, 'XStart\t0.0\n');
    fprintf(fid_hdr, 'XDelta\t%.14E\n', 1.0 / Fs);
    fprintf(fid_hdr, 'XDomain\t2\n');
    fprintf(fid_hdr, 'XUnit\tSec\n');
    fprintf(fid_hdr, 'FreqValidMax\t%.1f\n', Fs / 2.0);
    fprintf(fid_hdr, 'FreqValidMin\t%.1f\n', -Fs / 2.0);
    fprintf(fid_hdr, 'YScale\t1.00000000000000E-03\n');
    fclose(fid_hdr);

    fprintf('[+] Successfully exported N5110A Waveform & Data Header Files:\n');
    fprintf('    - N5110A BIN  : %s (%d int16 samples)\n', n5110_bin, length(n5110_iq));
    fprintf('    - Data Header : %s (SampleRate = %.2f MHz, XDelta = %.3e s)\n', hdr_txt_n5110, Fs / 1e6, 1.0 / Fs);
catch ME_n5110
    fprintf('[!] Failed to export N5110A waveform: %s\n', ME_n5110.message);
end

%% 5. Step 3: CRS Extraction & 4-Port Channel Estimation
fprintf('\n--- Step 3: CRS-based Channel Estimation ---\n');

% Extract the 14 symbols of Subframe 0
symbols_fft = zeros(14, FFT_SIZE);
current_idx = subframe_0_start;
for s = 1:14
    cp_len = ternary(s == 1 || s == 8, CP_LEN_0, CP_LEN_N);
    current_idx = current_idx + cp_len;
    
    sym_time = rx_signal(current_idx : current_idx + FFT_SIZE - 1);
    sym_freq = fft(sym_time) / sqrt(FFT_SIZE);
    
    % Reorder subcarriers to standard 72 subcarriers (6 PRBs) around DC
    symbols_fft(s, :) = sym_freq;
    current_idx = current_idx + FFT_SIZE;
end

% Map the middle 72 subcarriers (excluding DC at index 1)
% indices: (FFT_SIZE - 36 + 1 : FFT_SIZE) and (2 : 37)
subframe_grid = [symbols_fft(:, FFT_SIZE - 36 + 1 : end), symbols_fft(:, 2 : 37)].'; % Size: [72, 14]

% CRS Channel Estimation
% CRS is on symbols 0, 4 (slot 0) and 0, 4 (slot 1), corresponding to 1-based indices 1, 5, 8, 12
% For 4 antenna ports:
% Port 0: Symbols 1, 8
% Port 1: Symbols 1, 8
% Port 2: Symbol 2
% Port 3: Symbol 2
% (In 1-based indexing: Sym 1 = Symbol 0, Sym 2 = Symbol 1, Sym 5 = Symbol 4, Sym 8 = Symbol 7)

h_est = zeros(72, 14, 4); % Channel estimate for 72 subcarriers, 14 symbols, 4 ports
v_shift = mod(pci, 6);

% Channel estimation at pilot positions & interpolation
for port = 0:3
    h_pilots = zeros(72, 14);
    pilot_mask = false(72, 14);
    
    % CRS positions in slot 0 (ns=0) and slot 1 (ns=1)
    for ns = 0:1
        for l = 0:6
            % Determine if this symbol contains CRS for this port
            has_crs = false;
            v = 0;
            if port == 0 && l == 0
                has_crs = true; v = 0;
            elseif port == 0 && l == 4
                has_crs = true; v = 3;
            elseif port == 1 && l == 0
                has_crs = true; v = 3;
            elseif port == 1 && l == 4
                has_crs = true; v = 0;
            elseif port == 2 && l == 1 && ns == 0
                has_crs = true; v = 0;
            elseif port == 2 && l == 1 && ns == 1
                has_crs = true; v = 3;
            elseif port == 3 && l == 1 && ns == 0
                has_crs = true; v = 3;
            elseif port == 3 && l == 1 && ns == 1
                has_crs = true; v = 0;
            end
            
            if has_crs
                crs_seq = get_crs(pci, ns, l);
                sym_idx = ns * 7 + l + 1;
                for m_prime = 0:11
                    k_rel = 6 * m_prime + mod(v + v_shift, 6) + 1;
                    y = subframe_grid(k_rel, sym_idx);
                    x_pilot = crs_seq(m_prime + 1);
                    h_pilots(k_rel, sym_idx) = y * conj(x_pilot);
                    pilot_mask(k_rel, sym_idx) = true;
                end
            end
        end
    end
    
    % Interpolate channel estimates across all 72 subcarriers and 14 symbols
    for s = 1:14
        active_k = find(pilot_mask(:, s));
        if ~isempty(active_k)
            % 1D interpolation across subcarriers for this symbol
            h_pilots(:, s) = interp1(active_k, h_pilots(active_k, s), 1:72, 'linear', 'extrap');
        end
    end
    
    % 2D Interpolation across symbols
    active_s = find(any(pilot_mask, 1));
    for k = 1:72
        h_est(k, :, port + 1) = interp1(active_s, h_pilots(k, active_s), 1:14, 'linear', 'extrap');
    end
end
fprintf('[+] CRS-based Channel Estimation complete for all 4 ports.\n');

%% 6. Step 4: PBCH Symbol Extraction & SFBC-FSTD Equalization
fprintf('\n--- Step 4: PBCH Equalization (SFBC-FSTD) ---\n');

% Get standard PBCH indices for a cell with 4 ports
enb_pbch = struct('NCellID', pci, 'NDLRB', 6, 'CellRefP', 4, 'CyclicPrefix', 'Normal', 'TxScheme', 'TxDiversity', 'NLayers', 4);
pbchIndices = ltePBCHIndices(enb_pbch);

% Map 3D grid indices to 2D subframe_grid indices
[r, c, ~] = ind2sub([72, 14, 4], pbchIndices(:, 1));
rx_indices_2d = sub2ind([72, 14], r, c);

% Extract received symbols and channel estimates
rx_syms = subframe_grid(rx_indices_2d); % Size [240, 1]
h_pbch = h_est(pbchIndices); % Size [240, 4]

equalized_symbols = zeros(1, 240);

for j = 0:59
    idx0 = 4 * j + 1;
    idx1 = 4 * j + 2;
    idx2 = 4 * j + 3;
    idx3 = 4 * j + 4;
    
    % Even pair (Port 0 and Port 2)
    y0 = rx_syms(idx0);
    y1 = rx_syms(idx1);
    h00 = h_pbch(idx0, 1);
    h20 = h_pbch(idx0, 3);
    h01 = h_pbch(idx1, 1);
    h21 = h_pbch(idx1, 3);
    
    denom_even_x0 = abs(h00)^2 + abs(h21)^2 + 1e-9;
    denom_even_x1 = abs(h20)^2 + abs(h01)^2 + 1e-9;
    
    equalized_symbols(idx0) = (conj(h00) * y0 + h21 * conj(y1)) / denom_even_x0;
    equalized_symbols(idx1) = (-h20 * conj(y0) + conj(h01) * y1) / denom_even_x1;
    
    % Odd pair (Port 1 and Port 3)
    y2 = rx_syms(idx2);
    y3 = rx_syms(idx3);
    h10 = h_pbch(idx2, 2);
    h30 = h_pbch(idx2, 4);
    h11 = h_pbch(idx3, 2);
    h31 = h_pbch(idx3, 4);
    
    denom_odd_x2 = abs(h10)^2 + abs(h31)^2 + 1e-9;
    denom_odd_x3 = abs(h30)^2 + abs(h11)^2 + 1e-9;
    
    equalized_symbols(idx2) = (conj(h10) * y2 + h31 * conj(y3)) / denom_odd_x2;
    equalized_symbols(idx3) = (-h30 * conj(y2) + conj(h11) * y3) / denom_odd_x3;
end

% Scale by sqrt(2) to match standard MATLAB LTE Toolbox power normalization
equalized_symbols = equalized_symbols * sqrt(2);

fprintf('[+] Extracted and Equalized %d QPSK symbols.\n', length(equalized_symbols));

% Constellation Plot for Sanity Check
figure('Name', 'PBCH Constellation Diagnostics');
subplot(1,2,1);
plot(rx_syms, 'r.');
title('Before Equalization');
xlabel('Real'); ylabel('Imag');
grid on;
axis([-2 2 -2 2]);
axis square;

subplot(1,2,2);
plot(equalized_symbols, 'b.');
title('After Equalization');
xlabel('Real'); ylabel('Imag');
grid on;
axis auto;
axis square;
hold on;
qpsk_pts = [1+1i, 1-1i, -1+1i, -1-1i];
plot(real(qpsk_pts), imag(qpsk_pts), 'k+', 'MarkerSize', 12, 'LineWidth', 2);
hold off;
title('After Equalization (+ = ideal QPSK)');
drawnow;

%% Step 4b: Extract Second PBCH from Next Radio Frame (if available)
% Our 20ms capture contains 2 radio frames.  The second frame's subframe 0
% is exactly 10ms (19200 samples) after the first.
second_pbch_available = false;
equalized_symbols_2  = [];
llr_frame2           = [];
subframe_0_start_2   = subframe_0_start + SF_LEN_SAMPLES * 10;
needed_last_sample   = subframe_0_start_2 + CP_LEN_0 + 13*CP_LEN_N + 14*FFT_SIZE - 1;

if subframe_0_start_2 >= 1 && needed_last_sample <= length(rx_signal)
    % --- Extract 14 OFDM symbols ---
    symbols_fft_sf2 = zeros(14, FFT_SIZE);
    cur_sf2 = subframe_0_start_2;
    for s = 1:14
        cp_s = ternary(s == 1 || s == 8, CP_LEN_0, CP_LEN_N);
        cur_sf2 = cur_sf2 + cp_s;
        sym_t = rx_signal(cur_sf2 : cur_sf2 + FFT_SIZE - 1);
        sym_f = fft(sym_t) / sqrt(FFT_SIZE);
        symbols_fft_sf2(s, :) = sym_f;
        cur_sf2 = cur_sf2 + FFT_SIZE;
    end
    subframe_grid_2 = [symbols_fft_sf2(:, FFT_SIZE-36+1:end), symbols_fft_sf2(:, 2:37)].';

    % --- PBCH symbol extraction (same REs as first frame) ---
    rx_syms_sf2 = subframe_grid_2(rx_indices_2d);
    % Reuse channel estimate: coherence time >> 10ms for slow/static UE
    h_pbch_sf2  = h_est(pbchIndices);

    % --- SFBC-FSTD equalization (identical formula to Step 4) ---
    eq_sf2 = zeros(1, 240);
    for j = 0:59
        ii0=4*j+1; ii1=4*j+2; ii2=4*j+3; ii3=4*j+4;
        yy0=rx_syms_sf2(ii0); yy1=rx_syms_sf2(ii1);
        hh00=h_pbch_sf2(ii0,1); hh20=h_pbch_sf2(ii0,3);
        hh01=h_pbch_sf2(ii1,1); hh21=h_pbch_sf2(ii1,3);
        den0=abs(hh00)^2+abs(hh21)^2+1e-9;
        den1=abs(hh20)^2+abs(hh01)^2+1e-9;
        eq_sf2(ii0)=(conj(hh00)*yy0+hh21*conj(yy1))/den0;
        eq_sf2(ii1)=(-hh20*conj(yy0)+conj(hh01)*yy1)/den1;
        yy2=rx_syms_sf2(ii2); yy3=rx_syms_sf2(ii3);
        hh10=h_pbch_sf2(ii2,2); hh30=h_pbch_sf2(ii2,4);
        hh11=h_pbch_sf2(ii3,2); hh31=h_pbch_sf2(ii3,4);
        den2=abs(hh10)^2+abs(hh31)^2+1e-9;
        den3=abs(hh30)^2+abs(hh11)^2+1e-9;
        eq_sf2(ii2)=(conj(hh10)*yy2+hh31*conj(yy3))/den2;
        eq_sf2(ii3)=(-hh30*conj(yy2)+conj(hh11)*yy3)/den3;
    end
    equalized_symbols_2 = eq_sf2 * sqrt(2);

    % --- QPSK soft demodulation for second frame ---
    llr_frame2 = zeros(1, 480);
    for i = 1:240
        llr_frame2(2*i-1) = real(equalized_symbols_2(i)) * sqrt(2);
        llr_frame2(2*i)   = imag(equalized_symbols_2(i)) * sqrt(2);
    end
    second_pbch_available = true;
    fprintf('[+] Second PBCH frame extracted from sample %d (frame_idx = 3 expected).\n', subframe_0_start_2);
else
    fprintf('[!] Second PBCH not fully in capture (need up to sample %d, have %d).\n', ...
        needed_last_sample, length(rx_signal));
end

%% 7. Step 5: QPSK Soft Demodulation (LLR Generation)
fprintf('\n--- Step 5: QPSK Soft Demodulation ---\n');
% Map equalized complex QPSK symbols to soft LLRs
% For QPSK mapping: b(2i) -> Re(x), b(2i+1) -> Im(x)
llr = zeros(1, 2 * length(equalized_symbols));
for i = 1:length(equalized_symbols)
    llr(2*i - 1) = real(equalized_symbols(i)) * sqrt(2);
    llr(2*i)     = imag(equalized_symbols(i)) * sqrt(2);
end
fprintf('[+] Generated %d LLR soft bits.\n', length(llr));

%% 8. Step 6: Gold Sequence Descrambling
fprintf('\n--- Step 6: Gold Sequence Descrambling ---\n');
% Scrambling sequence length is 1920 (for 40 ms duration)
% Initialized with PCI
scram_seq_ref = ltePBCHPRBS(struct('NCellID', pci), 1920).';
scram_seq_ours = lte_prbs_gen(pci, 1920);
fprintf('  Reference scrambling sequence (first 10 bits): %s\n', num2str(scram_seq_ref(1:10)));
fprintf('  Ours scrambling sequence (first 10 bits):      %s\n', num2str(scram_seq_ours(1:10)));
scram_seq = scram_seq_ref;

% Descramble the current 480 bits (first subframe)
% Standard BPSK/QPSK scrambling descrambles LLRs by: LLR = LLR * (1 - 2*c)
descrambled_llr = zeros(1, 480);
for i = 1:480
    c_i = scram_seq(i);
    descrambled_llr(i) = llr(i) * (1 - 2*c_i);
end
fprintf('[+] PBCH LLR bits descrambled successfully.\n');

%% 9. Step 7: Convolutional Unrate Matching
fprintf('\n--- Step 7: Convolutional Unrate Matching ---\n');
% Since we only have 1 subframe (480 bits) and need 1920-bit input for unrate matching,
% we pad the other 3 subframes with zeros (representing no LLR information)
full_input = zeros(1920, 1);
full_input(1:480) = descrambled_llr.';

% Perform rate recovery to obtain 120 convolutional coded bits
rm_output = lteRateRecoverConvolutional(full_input, 120).';
fprintf('[+] Circular buffer rate-dematching complete. Reconstructed 120 coded bits.\n');

%% 10. Step 8: Tail-Biting Viterbi Decoding
fprintf('\n--- Step 8: Tail-Biting Viterbi Decoding ---\n');

% Run reference decoder early for debugging inside the loop
h_pbch_3d = reshape(h_pbch, [240, 1, 4]);
enb_ref = struct('NCellID', pci, 'NDLRB', 6, 'CellRefP', 4, 'CyclicPrefix', 'Normal');
[ref_bits, ref_symbols, ref_nfmod4, ref_trblk, ref_cellrefp] = ltePBCHDecode(enb_ref, rx_syms, h_pbch_3d, 1e-9);
if ref_cellrefp > 0
    ref_recovered = lteRateRecoverConvolutional(ref_bits, 120).';
else
    ref_recovered = [];
end

% Use MATLAB Communications/LTE Toolbox convolutional decoder
% Standard LTE convolutional coding parameters: R=1/3, K=7
% Polynomials: [133, 171, 165] octal -> [91, 121, 117] decimal
% In LTE, tail-biting means initial state is equal to the final state.
% MATLAB's lteConvolutionalDecode handles this perfectly!
% However, lteConvolutionalDecode takes hard bits or soft bits. Let's pass soft bits!
% (It expects soft bits in standard LLR format, but positive = 0, negative = 1)
% Try all combinations of:
% - LLR swapping (false/true)
% - LLR sign (+1/-1)
decoded_payload_bits = [];
sign_convention = 1;
detected_ports = 0;
llr_swapped = false;
detected_frame_idx = 0;

% Standard CRC-16 mask definitions
port_masks = {
    [0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0], ... % 1 Port
    [1 1 1 1 1 1 1 1 1 1 1 1 1 1 1 1], ... % 2 Ports
    [0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1]      % 4 Ports
};
port_options = [1, 2, 4];

for swap_val = [false, true]
    % Generate LLRs based on current swap option
    llr_test = zeros(1, 2 * length(equalized_symbols));
    for i = 1:length(equalized_symbols)
        if swap_val
            llr_test(2*i - 1) = imag(equalized_symbols(i)) * sqrt(2);
            llr_test(2*i)     = real(equalized_symbols(i)) * sqrt(2);
        else
            llr_test(2*i - 1) = real(equalized_symbols(i)) * sqrt(2);
            llr_test(2*i)     = imag(equalized_symbols(i)) * sqrt(2);
        end
    end
    
    for frame_idx = 0:3
        % Descramble
        descrambled_llr_test = zeros(1, 480);
        for i = 1:480
            c_i = scram_seq(frame_idx * 480 + i);
            descrambled_llr_test(i) = llr_test(i) * (1 - 2*c_i);
        end
        
        % Rate Dematching — combine first frame (frame_idx) and second frame (frame_idx+1 mod 4)
        % Frame 2 starts at CB offset 0; Frame 3 starts at offset 96 => together all 192 CB
        % positions receive exactly 5 accumulated contributions, eliminating marginal bit errors.
        full_input = zeros(1920, 1);
        full_input(frame_idx * 480 + 1 : (frame_idx + 1) * 480) = descrambled_llr_test.';

        if second_pbch_available
            frame_idx_2 = mod(frame_idx + 1, 4);
            if swap_val
                llr_2_use = zeros(1, 480);
                for ii = 1:240
                    llr_2_use(2*ii-1) = imag(equalized_symbols_2(ii)) * sqrt(2);
                    llr_2_use(2*ii)   = real(equalized_symbols_2(ii)) * sqrt(2);
                end
            else
                llr_2_use = llr_frame2;
            end
            desc_llr_2 = zeros(1, 480);
            for ii = 1:480
                c2_i = scram_seq(frame_idx_2 * 480 + ii);
                desc_llr_2(ii) = llr_2_use(ii) * (1 - 2*c2_i);
            end
            full_input(frame_idx_2 * 480 + 1 : (frame_idx_2 + 1) * 480) = desc_llr_2.';
        end

        rm_output_test = lteRateRecoverConvolutional(full_input, 120).';
        
        % Try both signs
        for sign_val = [-1, 1]
            viterbi_input = sign_val * rm_output_test.' * 1e6;
            decoded_bits = lteConvolutionalDecode(viterbi_input);
            
            % Check CRC for this combination
            mib_payload_test = decoded_bits(1:24);
            rx_crc = decoded_bits(25:40);
            
            % Compute local CRC-16
            crc_reg = zeros(1, 16);
            padded_bits = [mib_payload_test; zeros(16, 1)];
            for i = 1:length(mib_payload_test)
                feedback = bitxor(padded_bits(i), crc_reg(1));
                crc_reg = [crc_reg(2:end), 0];
                if feedback
                    crc_reg(4)  = bitxor(crc_reg(4),  1); % x^12  (bit 12 of 16 → MATLAB idx 4)
                    crc_reg(11) = bitxor(crc_reg(11), 1); % x^5   (bit 5  of 16 → MATLAB idx 11)
                    crc_reg(16) = bitxor(crc_reg(16), 1); % x^0   (bit 0  of 16 → MATLAB idx 16)
                end
            end
            computed_crc = crc_reg.';
            
            if ~swap_val && frame_idx == 2 && sign_val == -1
                fprintf('  [DEBUG Loop] swap=false, frame=2, sign=-1:\n');
                fprintf('    mib_payload_test (first 10): %s\n', num2str(mib_payload_test(1:10).'));
                fprintf('    rx_crc:                      %s\n', num2str(rx_crc.'));
                fprintf('    computed_crc:                %s\n', num2str(computed_crc.'));
                for temp_p_idx = 1:3
                    temp_mask = port_masks{temp_p_idx}.';
                    temp_masked = mod(computed_crc + temp_mask, 2);
                    fprintf('    Mask %d masked_crc:          %s\n', temp_p_idx, num2str(temp_masked.'));
                end
                if exist('ref_recovered', 'var') && length(ref_recovered) >= 20
                    fprintf('    ref_recovered (first 20):    %s\n', num2str(ref_recovered(1:20)));
                    fprintf('    rm_output_test (first 20):   %s\n', num2str(rm_output_test(1:20)));
                    fprintf('    Mean abs diff:               %e\n', mean(abs(ref_recovered - rm_output_test)));
                else
                    fprintf('    ref_recovered is not available or too short.\n');
                end
            end

            % Check masks
            for p_idx = 1:3
                mask = port_masks{p_idx}.';
                masked_crc = mod(computed_crc + mask, 2);
                if all(masked_crc == rx_crc)
                    detected_ports = port_options(p_idx);
                    break;
                end
            end
            
            if detected_ports > 0
                decoded_payload_bits = decoded_bits;
                sign_convention = sign_val;
                llr_swapped = swap_val;
                llr = llr_test;
                descrambled_llr = descrambled_llr_test;
                rm_output = rm_output_test;
                detected_frame_idx = frame_idx;
                break;
            end
        end
        if detected_ports > 0
            break;
        end
    end
    if detected_ports > 0
        break;
    end
end

if isempty(decoded_payload_bits)
    % Fallback to original sign/swap if both failed
    decoded_payload_bits = lteConvolutionalDecode(-rm_output.');
    fprintf('[-] CRC check failed for all custom decoder parameter combinations.\n');
else
    fprintf('[+] CRC check passed! LLR Swap: %s, Sign: %d\n', string(llr_swapped), sign_convention);
    fprintf('[+] Blindly detected Antenna Ports: %d\n', detected_ports);
end

fprintf('  First 20 raw LLRs:           %s\n', num2str(llr(1:20)));
fprintf('  First 20 descrambled LLRs:   %s\n', num2str(descrambled_llr(1:20)));
fprintf('  First 20 rate-recovered LLRs:%s\n', num2str(rm_output(1:20)));
fprintf('  Decoded payload bits (40b):  %s\n', num2str(decoded_payload_bits.'));

% Extract payload parts for output
mib_payload = decoded_payload_bits(1:24);

% Diagnostic comparison using MATLAB's ltePBCHDecode
fprintf('\n--- Diagnostic comparison with ltePBCHDecode ---\n');
ref_cellrefp = 0;
ref_symbols = [];
ref_bits = [];
ref_trblk = [];

% Reshape h_pbch to 3D as required by ltePBCHDecode: [NRE, NRxAnts, CellRefP] = [240, 1, 4]
h_pbch_3d = reshape(h_pbch, [240, 1, 4]);

try
    enb_ref = struct('NCellID', pci, 'NDLRB', 6, 'CellRefP', 4, 'CyclicPrefix', 'Normal');
    [ref_bits, ref_symbols, ref_nfmod4, ref_trblk, ref_cellrefp] = ltePBCHDecode(enb_ref, rx_syms, h_pbch_3d, 1e-9);
    if ref_cellrefp > 0
        fprintf('[+] ltePBCHDecode succeeded!\n');
        fprintf('[+] ltePBCHDecode CRC: Passed!\n');
        fprintf('[+] ltePBCHDecode detected ports: %d\n', ref_cellrefp);
        fprintf('  Length of ref_bits:  %d\n', length(ref_bits));
        fprintf('  Length of ref_trblk: %d\n', length(ref_trblk));
        
        % Let's see if we can decode ref_bits using lteRateRecoverConvolutional and lteConvolutionalDecode
        try
            ref_recovered = lteRateRecoverConvolutional(ref_bits, 120).';
            ref_decoded_neg = lteConvolutionalDecode(-ref_recovered.');
            ref_decoded_pos = lteConvolutionalDecode(ref_recovered.');
            fprintf('  Decoded ref_bits with -sign (first 24): %s\n', num2str(ref_decoded_neg(1:24).'));
            fprintf('  Decoded ref_bits with +sign (first 24): %s\n', num2str(ref_decoded_pos(1:24).'));
            
            % Compute custom CRC on ref_decoded_pos
            mib_ref = double(ref_decoded_pos(1:24));
            crc_reg = zeros(1, 16);
            padded_bits = [mib_ref; zeros(16, 1)];
            for i = 1:length(mib_ref)
                feedback = bitxor(padded_bits(i), crc_reg(1));
                crc_reg = [crc_reg(2:end), 0];
                if feedback
                    crc_reg(5) = bitxor(crc_reg(5), 1); % x^12
                    crc_reg(12) = bitxor(crc_reg(12), 1); % x^5
                    crc_reg(16) = bitxor(crc_reg(16), 1); % 1
                end
            end
            computed_crc = crc_reg.';
            mask4 = [0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1].';
            masked_crc = mod(computed_crc + mask4, 2);
            
            fprintf('  Actual rx_crc:                          %s\n', num2str(double(ref_decoded_pos(25:40)).'));
            fprintf('  Our computed masked CRC (4 ports):      %s\n', num2str(masked_crc.'));
            
            unmasked_rx_crc = mod(double(ref_decoded_pos(25:40)) + mask4, 2);
            
            % CRC parameter search
            fprintf('\n  --- Searching for CRC parameters matching Actual rx_crc ---\n');
            for use_reverse_input = [false, true]
                if use_reverse_input
                    input_bits = flip(mib_ref);
                else
                    input_bits = mib_ref;
                end
                
                for use_reverse_output = [false, true]
                    for p_val = 0:65535
                        p_bits = zeros(1, 16);
                        for b = 1:16
                            p_bits(b) = bitand(bitshift(p_val, -(16-b)), 1);
                        end
                        
                        crc_reg = zeros(1, 16);
                        for i = 1:24
                            feedback = bitxor(input_bits(i), crc_reg(1));
                            crc_reg = [crc_reg(2:end), 0];
                            if feedback
                                for b = 1:16
                                    if p_bits(b)
                                        crc_reg(b) = bitxor(crc_reg(b), 1);
                                    end
                                end
                            end
                        end
                        
                        computed = crc_reg;
                        if use_reverse_output
                            computed = flip(computed);
                        end
                        if all(computed.' == unmasked_rx_crc)
                            %fprintf('  [+] Left-Shift CRC MATCH found! Hex: %s, RevInput: %d, RevOutput: %d\n', ...
                            %    dec2hex(p_val), use_reverse_input, use_reverse_output);
                        end
                    end
                end
            end
        catch err
            fprintf('  Failed to decode ref_bits: %s\n', err.message);
        end
        fprintf('  Actual Ref trblk:                       %s\n', num2str(ref_trblk.'));
        
        % Test custom LLR alignment against ref_bits
        fprintf('\n  --- Testing custom LLR alignment against ref_bits ---\n');
        fprintf('  ref_bits(1:10):       %s\n', num2str(ref_bits(1:10).'));
        for swap_val = [false, true]
            llr_test = zeros(1, 480);
            for i = 1:240
                if swap_val
                    llr_test(2*i - 1) = imag(equalized_symbols(i)) * sqrt(2);
                    llr_test(2*i)     = real(equalized_symbols(i)) * sqrt(2);
                else
                    llr_test(2*i - 1) = real(equalized_symbols(i)) * sqrt(2);
                    llr_test(2*i)     = imag(equalized_symbols(i)) * sqrt(2);
                end
            end
            fprintf('  swap_val=%s llr_test(1:10): %s\n', string(swap_val), num2str(llr_test(1:10)));
            
            for frame_idx = 0:3
                for descram_sign = [-1, 1]
                    descrambled_llr_test = zeros(1, 480);
                    for i = 1:480
                        c_i = scram_seq(frame_idx * 480 + i);
                        descrambled_llr_test(i) = descram_sign * llr_test(i) * (1 - 2*c_i);
                    end
                    
                    diff_llr = mean(sign(ref_bits) ~= sign(descrambled_llr_test.'));
                    if diff_llr < 0.05
                        fprintf('  [+] LLR Match Found! Swap: %s, FrameIdx: %d, Sign: %d, Sign Mismatch Rate: %.2f%%\n', ...
                            string(swap_val), frame_idx, descram_sign, diff_llr * 100);
                    end
                end
            end
        end
    else
        fprintf('[-] ltePBCHDecode CRC: Failed!\n');
    end
catch ME
    fprintf('[-] ltePBCHDecode failed with error: %s\n', ME.message);
end

    fprintf('\n=== DIAGNOSTIC SEARCH FOR SFBC EQUALIZER FORMULA ===\n');
    if ~isempty(ref_symbols) && length(ref_symbols) == length(equalized_symbols)
        % Prepare inputs for all 60 even resource elements (Even pairs: Port 0 and 2)
        y0_arr = rx_syms(1:4:end);
        y1_arr = rx_syms(2:4:end);
        h00_arr = h_pbch(1:4:end, 1);
        h20_arr = h_pbch(1:4:end, 3);
        h01_arr = h_pbch(2:4:end, 1);
        h21_arr = h_pbch(2:4:end, 3);
        
        ref_x0 = ref_symbols(1:4:end);
        ref_x1 = ref_symbols(2:4:end);
        
        ops = {@(x) x, @(x) conj(x), @(x) -x, @(x) -conj(x)};
        op_names = {'x', 'conj(x)', '-x', '-conj(x)'};
        
        fprintf('--- Testing Decoupled combining equations (MRC) ---\n');
        for i_h00 = 1:4
            for i_h21 = 1:4
                for i_y1 = 1:4
                    for i_y0 = 1:4
                        h00_op = ops{i_h00};
                        h21_op = ops{i_h21};
                        y0_op = ops{i_y0};
                        y1_op = ops{i_y1};
                        
                        x0_cand = (h00_op(h00_arr) .* y0_op(y0_arr) + h21_op(h21_arr) .* y1_op(y1_arr)) ./ ...
                                  (abs(h00_arr).^2 + abs(h21_arr).^2 + 1e-9);
                        x0_cand = x0_cand * sqrt(2);
                        
                        err0 = mean(abs(x0_cand - ref_x0));
                        if err0 < 1e-3
                            fprintf('[+] MRC x0 MATCH: x0 = (%s(h00)*%s(y0) + %s(h21)*%s(y1)) / denom, Err: %e\n', ...
                                op_names{i_h00}, op_names{i_y0}, op_names{i_h21}, op_names{i_y1}, err0);
                        end
                    end
                end
            end
        end
        
        for i_h20 = 1:4
            for i_h01 = 1:4
                for i_y1 = 1:4
                    for i_y0 = 1:4
                        h20_op = ops{i_h20};
                        h01_op = ops{i_h01};
                        y0_op = ops{i_y0};
                        y1_op = ops{i_y1};
                        
                        x1_cand = (h20_op(h20_arr) .* y0_op(y0_arr) + h01_op(h01_arr) .* y1_op(y1_arr)) ./ ...
                                  (abs(h20_arr).^2 + abs(h01_arr).^2 + 1e-9);
                        x1_cand = x1_cand * sqrt(2);
                        
                        err1 = mean(abs(x1_cand - ref_x1));
                        if err1 < 1e-3
                            fprintf('[+] MRC x1 MATCH: x1 = (%s(h20)*%s(y0) + %s(h01)*%s(y1)) / denom, Err: %e\n', ...
                                op_names{i_h20}, op_names{i_y0}, op_names{i_h01}, op_names{i_y1}, err1);
                        end
                    end
                end
            end
        end
        
        fprintf('--- Testing Joint Matrix inversion equations ---\n');
        h_choices = {h01_arr, h21_arr};
        h_choice_names = {'h01', 'h21'};
        
        for i_hc = 1:2
            for i_hd = 1:2
                if i_hc == i_hd; continue; end
                h_c_arr = h_choices{i_hc};
                h_d_arr = h_choices{i_hd};
                
                for i_op_a = 1:4
                    for i_op_b = 1:4
                        for i_op_c = 1:4
                            for i_op_d = 1:4
                                for i_op_y0 = 1:4
                                    for i_op_y1 = 1:4
                                        op_a = ops{i_op_a};
                                        op_b = ops{i_op_b};
                                        op_c = ops{i_op_c};
                                        op_d = ops{i_op_d};
                                        op_y0 = ops{i_op_y0};
                                        op_y1 = ops{i_op_y1};
                                        
                                        x0_cand = zeros(60, 1);
                                        x1_cand = zeros(60, 1);
                                        for k = 1:60
                                            H = [op_a(h00_arr(k)), op_b(h20_arr(k)); op_c(h_c_arr(k)), op_d(h_d_arr(k))];
                                            rhs = [op_y0(y0_arr(k)); op_y1(y1_arr(k))];
                                            x = H \ rhs;
                                            x0_cand(k) = x(1) * sqrt(2);
                                            x1_cand(k) = x(2) * sqrt(2);
                                        end
                                        
                                        err0 = mean(abs(x0_cand - ref_x0));
                                        err1 = mean(abs(x1_cand - ref_x1));
                                        
                                        if err0 < 1e-4 && err1 < 1e-4
                                            fprintf('[+] Joint H MATCH: H = [%s(h00), %s(h20); %s(%s), %s(%s)], rhs = [%s(y0); %s(y1)], Err0: %e, Err1: %e\n', ...
                                                op_names{i_op_a}, op_names{i_op_b}, op_names{i_op_c}, h_choice_names{i_hc}, ...
                                                op_names{i_op_d}, h_choice_names{i_hd}, op_names{i_op_y0}, op_names{i_op_y1}, err0, err1);
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    else
        fprintf('  Reference symbols not available for diagnostic search.\n');
    end
    fprintf('=== END OF DIAGNOSTIC SEARCH ===\n\n');

    if ~isempty(ref_symbols) && length(ref_symbols) == length(equalized_symbols)
        sym_diff = mean(abs(ref_symbols - equalized_symbols.'));
        fprintf('  Mean difference in equalized symbols: %e\n', sym_diff);
        fprintf('  Our equalized symbols (first 5):   %s\n', num2str(equalized_symbols(1:5)));
        fprintf('  Ref equalized symbols (first 5):   %s\n', num2str(ref_symbols(1:5).'));
    else
        fprintf('  Symbol length mismatch or no symbols: ref has %d, ours has %d\n', length(ref_symbols), length(equalized_symbols));
    end


if detected_ports > 0
    fprintf('[+] Custom CRC CHECK PASSED!\n');
else
    fprintf('[-] Custom CRC CHECK FAILED!\n');
    if ref_cellrefp > 0
        fprintf('[+] Custom decoder failed, falling back to ltePBCHDecode output.\n');
        mib_payload = ref_trblk;
        detected_ports = ref_cellrefp;
        detected_frame_idx = ref_nfmod4;
    else
        warning('CRC check failed under all antenna port masks! Signal SNR may be too low or coding mismatch.');
        detected_ports = 4; % Guess 4 ports based on simulation configuration
    end
end

%% 12. Step 10: MIB Payload Unpacking
fprintf('\n--- Step 10: MIB Payload Unpacking ---\n');
mib_payload = double(mib_payload);
% MIB 24 bits are mapped as:
% Bits 1-3: DL Bandwidth (0: 6 RBs, 1: 15 RBs, 2: 25 RBs, 3: 50 RBs, 4: 75 RBs, 5: 100 RBs)
% Bit 4: PHICH Duration (0: Normal, 1: Extended)
% Bits 5-6: PHICH Resource (0: 1/6, 1: 1/2, 2: 1, 3: 2)
% Bits 7-14: System Frame Number (SFN) most significant 8 bits (SFN >> 2)
% Bits 15-24: Reserved bits (should be 0 or 1)

bw_val = bi2de(mib_payload(1:3).', 'left-msb');
bw_rbs = 6;
switch bw_val
    case 0; bw_rbs = 6;
    case 1; bw_rbs = 15;
    case 2; bw_rbs = 25;
    case 3; bw_rbs = 50;
    case 4; bw_rbs = 75;
    case 5; bw_rbs = 100;
end

phich_dur = char(ternary(mib_payload(4) == 1, "Extended", "Normal"));
phich_res_val = bi2de(mib_payload(5:6).', 'left-msb');
phich_res = "1/6";
switch phich_res_val
    case 0; phich_res = "1/6";
    case 1; phich_res = "1/2";
    case 2; phich_res = "1";
    case 3; phich_res = "2";
end

sfn_msb = bi2de(mib_payload(7:14).', 'left-msb');
sfn = sfn_msb * 4; % Fully reconstructed SFN is (SFN_MSB << 2) + subframe_offset

fprintf('\n================ MIB DECODED VALUES ================\n');
fprintf('  Physical Cell ID (PCI)     : %d\n', pci);
fprintf('  Antenna Ports              : %d\n', detected_ports);
fprintf('  Downlink Bandwidth         : %d PRBs (BW Value index: %d)\n', bw_rbs, bw_val);
fprintf('  PHICH Duration             : %s\n', phich_dur);
fprintf('  PHICH Resource             : %s (PHICH Resource index: %d)\n', phich_res, phich_res_val);
fprintf('  System Frame Number (SFN)  : %d (SFN MSB: %d)\n', sfn_msb * 4 + detected_frame_idx, sfn_msb);
fprintf('====================================================\n');

%% 13. Decoding PCFICH, PDCCH, and SIB1 (PDSCH) on Subframe 5
fprintf('\n==================================================\n');
fprintf('=== PCFICH, PDCCH, and SIB1 Decoding (Subframe 5) ===\n');
fprintf('==================================================\n');

% Target an EVEN frame subframe 5, prioritizing frames with SFN mod 8 == 0 (RV = 0)
% for independent SIB1 decodability and fresh CFI/DCI recovery.
subframe_5_start = -1;
even_sfn_decoded = -1;

sfn_sf0 = sfn_msb * 4 + detected_frame_idx;

% Priority 1: Find nearest frame with SFN mod 8 == 0 (which corresponds to RV = 0)
for f_off = [0, 1, -1, 2, -2, 3, -3, 4, -4]
    cand_sfn = sfn_sf0 + f_off;
    if mod(cand_sfn, 8) == 0  % SIB1 RV sequence index 1 -> RV = 0
        sf_offset = (cand_sfn - sfn_sf0) * 10 + 5;
        candidate_start = subframe_0_start + sf_offset * SF_LEN_SAMPLES;
        if candidate_start >= 1 && candidate_start + SF_LEN_SAMPLES - 1 <= length(rx_signal)
            subframe_5_start = candidate_start;
            even_sfn_decoded = cand_sfn;
            break;
        end
    end
end

% Priority 2: Fallback to any even SFN (mod 2 == 0) if no RV=0 frame in range
if subframe_5_start < 0
    for f_off = [0, 1, -1, 2, -2, 3, -3, 4, -4]
        cand_sfn = sfn_sf0 + f_off;
        if mod(cand_sfn, 2) == 0
            sf_offset = (cand_sfn - sfn_sf0) * 10 + 5;
            candidate_start = subframe_0_start + sf_offset * SF_LEN_SAMPLES;
            if candidate_start >= 1 && candidate_start + SF_LEN_SAMPLES - 1 <= length(rx_signal)
                subframe_5_start = candidate_start;
                even_sfn_decoded = cand_sfn;
                break;
            end
        end
    end
end
if subframe_5_start >= 1
    % Fine CRS timing alignment directly on Subframe 5
    best_sf5_offset = 0;
    max_crs_corr_sf5 = 0;
    vsh_sf5 = mod(pci, 6);
    eff_rbs_sf5 = min(bw_rbs, NDLRB);
    crs_seq_sf5_0 = get_crs(pci, 10, 0, eff_rbs_sf5);
    
    for dt_try = -16:16
        sf5_cand = subframe_5_start + dt_try;
        if sf5_cand < 1 || sf5_cand + SF_LEN_SAMPLES > length(rx_signal)
            continue;
        end
        sym0_t = rx_signal(sf5_cand + CP_LEN_0 : sf5_cand + CP_LEN_0 + FFT_SIZE - 1);
        sym0_f = fft(sym0_t) / sqrt(FFT_SIZE);
        subcarriers_sym0 = [sym0_f(FFT_SIZE - eff_rbs_sf5*6 + 1 : end); sym0_f(2 : eff_rbs_sf5*6 + 1)];
        
        corr_sum = 0;
        for m_prime = 0 : (2 * eff_rbs_sf5 - 1)
            k_rel = 6 * m_prime + mod(0 + vsh_sf5, 6) + 1;
            y_pilot = subcarriers_sym0(k_rel);
            x_pilot = crs_seq_sf5_0(m_prime + 1);
            corr_sum = corr_sum + y_pilot * conj(x_pilot);
        end
        
        if abs(corr_sum) > max_crs_corr_sf5
            max_crs_corr_sf5 = abs(corr_sum);
            best_sf5_offset = dt_try;
        end
    end
    subframe_5_start = subframe_5_start + best_sf5_offset;
    fprintf('[+] CRS Fine Subframe 5 Timing Sync: Adjusted by %d samples (New Subframe 5 Start: %d)\n', best_sf5_offset, subframe_5_start);
    
    % Extract the 14 symbols of Subframe 5
    symbols_fft_sf5 = zeros(14, FFT_SIZE);
    current_idx = subframe_5_start;
    for s = 1:14
        cp_len = ternary(s == 1 || s == 8, CP_LEN_0, CP_LEN_N);
        current_idx = current_idx + cp_len;
        
        sym_time = rx_signal(current_idx : current_idx + FFT_SIZE - 1);
        sym_freq = fft(sym_time) / sqrt(FFT_SIZE);
        
        symbols_fft_sf5(s, :) = sym_freq;
        current_idx = current_idx + FFT_SIZE;
    end
    
    effective_rbs = min(bw_rbs, NDLRB);
    num_subcarriers = effective_rbs * 12;
    subframe_grid_5 = [symbols_fft_sf5(:, FFT_SIZE - effective_rbs*6 + 1 : end), symbols_fft_sf5(:, 2 : effective_rbs*6 + 1)].'; % Size: [num_subcarriers, 14]
    
    % Map PHICH resource size to Ng string
    switch phich_res_val
        case 0; ng_str = 'Sixth';
        case 1; ng_str = 'Half';
        case 2; ng_str = 'One';
        case 3; ng_str = 'Two';
        otherwise; ng_str = 'Sixth';
    end

    try
        ports_candidates = 4;
        sib1_rx_bits = [];
        sib1_crc = 1;
        sib1_decoded_successfully = false;
        
        for ports_val = ports_candidates
        fprintf('\n==================================================\n');
        fprintf('=== SIB1 Decoding Attempt (Ports = %d) ===\n', ports_val);
        fprintf('==================================================\n');
        
        enb_sf5 = struct('NCellID', pci, 'NDLRB', effective_rbs, 'CellRefP', ports_val, 'CyclicPrefix', 'Normal', 'NSubframe', 5, 'NFrame', even_sfn_decoded, 'Ng', ng_str, 'PHICHDuration', phich_dur, 'DuplexMode', 'FDD');
        
        % Channel Estimation for Subframe 5 using lteDLChannelEstimate (as per MathWorks SIB1 Recovery tutorial)
        cec_sf5 = struct('PilotAverage', 'UserDefined', 'FreqWindow', 13, 'TimeWindow', 9, ...
                         'InterpType', 'Cubic', 'InterpWindow', 'Centred', 'InterpWinSize', 1);
        try
            [h4d_sf5, nest] = lteDLChannelEstimate(enb_sf5, cec_sf5, reshape(subframe_grid_5, [num_subcarriers, 14, 1]));
            h_est_sf5 = reshape(h4d_sf5, [num_subcarriers, 14, ports_val]);
            nest = max(nest, 1e-6);
            % ------ DIAGNOSTIC: nest and per-band channel magnitude ------
            h_mag_prb05  = mean(abs(h4d_sf5(1:72,           :, :, :)), 'all');
            h_mag_center = mean(abs(h4d_sf5(265:min(336,num_subcarriers), :, :, :)), 'all');
            fprintf('[+] SF5 ChanEst (LTE Toolbox): nest=%.3e | mean|h| PRBs0-5=%.3f | center=%.3f\n', ...
                nest, h_mag_prb05, h_mag_center);
        catch ME_ce
            fprintf('[-] lteDLChannelEstimate FAILED (%s) -> falling back to custom CRS estimator.\n', ME_ce.message);
            % Custom 4-Port CRS Channel Estimation for Subframe 5 (fallback)
            h_est_sf5 = zeros(num_subcarriers, 14, ports_val);
            v_shift = mod(pci, 6);
            
            for port = 0:(ports_val - 1)
                h_pilots = zeros(num_subcarriers, 14);
                pilot_mask = false(num_subcarriers, 14);
                
                for ns_in_sf = 0:1
                    ns = 10 + ns_in_sf;
                    for l = 0:6
                        has_crs = false; v = 0;
                        if port == 0 && l == 0; has_crs = true; v = 0;
                        elseif port == 0 && l == 4; has_crs = true; v = 3;
                        elseif port == 1 && l == 0; has_crs = true; v = 3;
                        elseif port == 1 && l == 4; has_crs = true; v = 0;
                        elseif port == 2 && l == 1 && ns_in_sf == 0; has_crs = true; v = 0;
                        elseif port == 2 && l == 1 && ns_in_sf == 1; has_crs = true; v = 3;
                        elseif port == 3 && l == 1 && ns_in_sf == 0; has_crs = true; v = 3;
                        elseif port == 3 && l == 1 && ns_in_sf == 1; has_crs = true; v = 0;
                        end
                        
                        if has_crs
                            crs_seq = get_crs(pci, ns, l, effective_rbs);
                            sym_idx = ns_in_sf * 7 + l + 1;
                            for m_prime = 0 : (2 * effective_rbs - 1)
                                k_rel = 6 * m_prime + mod(v + v_shift, 6) + 1;
                                y = subframe_grid_5(k_rel, sym_idx);
                                x_pilot = crs_seq(m_prime + 1);
                                h_pilots(k_rel, sym_idx) = y * conj(x_pilot);
                                pilot_mask(k_rel, sym_idx) = true;
                            end
                        end
                    end
                end
                
                for s = 1:14
                    active_k = find(pilot_mask(:, s));
                    if ~isempty(active_k)
                        h_pilots(:, s) = interp1(active_k, h_pilots(active_k, s), 1:num_subcarriers, 'linear', 'extrap');
                    end
                end
                
                active_s = find(any(pilot_mask, 1));
                for k = 1:num_subcarriers
                    h_est_sf5(k, :, port + 1) = interp1(active_s, h_pilots(k, active_s), 1:14, 'linear', 'extrap');
                end
            end
            
            % Custom Noise Power Estimation from CRS pilots
            noise_samples = [];
            for port = 0:(ports_val - 1)
                for ns_in_sf = 0:1
                    ns = 10 + ns_in_sf;
                    for l = 0:6
                        has_crs = false; v = 0;
                        if port == 0 && l == 0; has_crs = true; v = 0;
                        elseif port == 0 && l == 4; has_crs = true; v = 3;
                        elseif port == 1 && l == 0; has_crs = true; v = 3;
                        elseif port == 1 && l == 4; has_crs = true; v = 0;
                        elseif port == 2 && l == 1 && ns_in_sf == 0; has_crs = true; v = 0;
                        elseif port == 2 && l == 1 && ns_in_sf == 1; has_crs = true; v = 3;
                        elseif port == 3 && l == 1 && ns_in_sf == 0; has_crs = true; v = 3;
                        elseif port == 3 && l == 1 && ns_in_sf == 1; has_crs = true; v = 0;
                        end
                        
                        if has_crs
                            crs_seq = get_crs(pci, ns, l, effective_rbs);
                            sym_idx = ns_in_sf * 7 + l + 1;
                            for m_prime = 0 : (2 * effective_rbs - 1)
                                k_rel = 6 * m_prime + mod(v + v_shift, 6) + 1;
                                y = subframe_grid_5(k_rel, sym_idx);
                                x_pilot = crs_seq(m_prime + 1);
                                h = h_est_sf5(k_rel, sym_idx, port + 1);
                                noise_samples = [noise_samples; abs(y - h * x_pilot)^2];
                            end
                        end
                    end
                end
            end
            nest = max(mean(noise_samples), 1e-6);
        end
        
        fprintf('[+] CRS-based Channel Estimation complete for Subframe 5 (%d ports).\n', ports_val);
        
        % A. PCFICH Decoding
        pcfichIndices = ltePCFICHIndices(enb_sf5, 'ports');
        [r_pcfich, c_pcfich, p_pcfich] = ind2sub([num_subcarriers, 14, ports_val], pcfichIndices(:, 1));
        rx_pcfich_indices_2d = sub2ind([num_subcarriers, 14], r_pcfich, c_pcfich);
        pcfich_rx_syms = subframe_grid_5(rx_pcfich_indices_2d);
        pcfich_h = h_est_sf5(pcfichIndices);
        
        try
            [cfi_bits, ~] = ltePCFICHDecode(enb_sf5, pcfich_rx_syms, reshape(pcfich_h, [], 1, ports_val), nest);
            decoded_cfi = lteCFIDecode(cfi_bits);
            
            % Confidence Metric: Compare cfi_bits hard decisions against expected 32-bit CFI codeword
            cw_expected = lteCFI(struct('CFI', decoded_cfi));
            cfi_llrs = cfi_bits(:);
            matches_neg = sum((cfi_llrs < 0) == cw_expected);
            matches_pos = sum((cfi_llrs > 0) == cw_expected);
            bit_matches = max(matches_neg, matches_pos);
            cfi_confidence_pct = (bit_matches / 32) * 100;
            
            fprintf('[+] PCFICH Decoded successfully: CFI = %d (Confidence: %.1f%%, %d/32 bits match)\n', ...
                decoded_cfi, cfi_confidence_pct, bit_matches);
        catch ME
            fprintf('[-] PCFICH Decode failed: %s\n', ME.message);
            decoded_cfi = 3; % fallback
        end
        
        % Assign the decoded CFI back to the enb structure so PDCCH/PDSCH functions can use it
        enb_sf5.CFI = decoded_cfi;
        
        % B. PDCCH Decoding
        try
            pdcchIndices = ltePDCCHIndices(enb_sf5, 'ports');
            [r_pdcch, c_pdcch, p_pdcch] = ind2sub([num_subcarriers, 14, ports_val], pdcchIndices(:, 1));
            rx_pdcch_indices_2d = sub2ind([num_subcarriers, 14], r_pdcch, c_pdcch);
            pdcch_rx_syms = subframe_grid_5(rx_pdcch_indices_2d);
            pdcch_h = h_est_sf5(pdcchIndices);
            
            [pdcch_bits, pdcch_symbols] = ltePDCCHDecode(enb_sf5, pdcch_rx_syms, reshape(pdcch_h, [], 1, ports_val), nest);
            
            % Search for DCI mapped to SI-RNTI
            searchConfig = struct('SearchSpace', 'Common', 'RNTI', 65535, 'DCIFormat', 'Format1A');
            [dci_decoded, dci_info] = ltePDCCHSearch(enb_sf5, searchConfig, pdcch_bits);
        catch ME
            fprintf('[-] PDCCH Decode / Search failed: %s\n', ME.message);
            dci_decoded = [];
        end
        
        if ~isempty(dci_decoded)
            fprintf('[+] PDCCH Search: Found %d SIB1 DCI Format 1A candidates!\n', length(dci_decoded));
            for d_idx = 1:length(dci_decoded)
                dci_item = dci_decoded{d_idx};
                alloc_prbs = lteDCIResourceAllocation(enb_sf5, dci_item);
                fprintf('  Candidate %d: PRB %d to %d, MCS: %d, RV: %d\n', ...
                    d_idx, alloc_prbs(1), alloc_prbs(end), dci_item.ModCoding, dci_item.RV);
            end
            sib1_prbs = lteDCIResourceAllocation(enb_sf5, dci_decoded{1});
            fprintf('  Using Candidate 1 details:\n');
            disp(dci_decoded{1});
            fprintf('  DCI Allocation Sub-structure:\n');
            disp(dci_decoded{1}.Allocation);
            fprintf('  PRB Allocation: PRB %d to %d\n', sib1_prbs(1), sib1_prbs(end));
            fprintf('  MCS (ModCoding): %d\n', dci_decoded{1}.ModCoding);
            fprintf('  RV:             %d\n', dci_decoded{1}.RV);
            
            sib1_mcs = dci_decoded{1}.ModCoding;
            sib1_rv = dci_decoded{1}.RV;
            
            % MCS-to-ITBS mapping for DL-SCH (TS 36.213 Table 7.1.7.1-1)
            mcs_to_itbs = [0:9, 9:15, 15:26];
            if sib1_mcs >= 0 && sib1_mcs <= 28
                itbs = mcs_to_itbs(sib1_mcs + 1);
                trblklen = lteTBS(length(sib1_prbs), itbs);
            else
                trblklen = 72; % fallback
            end
            fprintf('  Calculated TBS (Transport Block Size): %d bits\n', trblklen);
        else
            fprintf('[-] PDCCH Search: DCI for SI-RNTI not found on %d PRB grid.\n', effective_rbs);
            
            % Diagnostic: If recorded bandwidth is smaller than cell transmission bandwidth (e.g. 6 PRB vs 50 PRB),
            % attempt PDCCH search on zero-padded full bandwidth grid where CCE interleaving matches eNodeB cell structure.
            if bw_rbs > effective_rbs
                fprintf('  [DIAGNOSTIC] Running PDCCH Search on zero-padded %d PRB grid...\n', bw_rbs);
                try
                    grid_full = zeros(bw_rbs * 12, 14);
                    center_sc = (bw_rbs * 12 / 2) - (effective_rbs * 6) + 1;
                    grid_full(center_sc : center_sc + effective_rbs * 12 - 1, :) = subframe_grid_5;
                    
                    for cfi_diag = 1:3
                        enb_full = struct('NCellID', pci, 'NDLRB', bw_rbs, 'CellRefP', ports_val, 'CyclicPrefix', 'Normal', 'NSubframe', 5, 'NFrame', even_sfn_decoded, 'CFI', cfi_diag, 'Ng', ng_str, 'PHICHDuration', phich_dur, 'DuplexMode', 'FDD');
                        h_full = lteDLChannelEstimate(enb_full, cec, reshape(grid_full, [bw_rbs * 12, 14, 1]));
                        pdcch_idx = ltePDCCHIndices(enb_full, 'ports');
                        if ~isempty(pdcch_idx)
                            [rf, cf, ~] = ind2sub([bw_rbs * 12, 14, ports_val], pdcch_idx(:, 1));
                            rx2d_f = sub2ind([bw_rbs * 12, 14], rf, cf);
                            pdcch_syms_f = grid_full(rx2d_f);
                            pdcch_h_f = h_full(pdcch_idx);
                            [bits_f, ~] = ltePDCCHDecode(enb_full, pdcch_syms_f, reshape(pdcch_h_f, [], 1, ports_val), nest);
                            [dci_f, ~] = ltePDCCHSearch(enb_full, searchConfig, bits_f);
                            if ~isempty(dci_f)
                                fprintf('  [+] [DIAGNOSTIC SUCCESS] Found %d DCI Format 1A candidate(s) in %d PRB grid (CFI=%d)!\n', length(dci_f), bw_rbs, cfi_diag);
                                dci_decoded = dci_f;
                                decoded_cfi = cfi_diag;
                                sib1_prbs = lteDCIResourceAllocation(enb_full, dci_f{1});
                                sib1_mcs = dci_f{1}.ModCoding;
                                sib1_rv = dci_f{1}.RV;
                                break;
                            end
                        end
                    end
                catch ME_diag_pdcch
                    fprintf('  [-] [DIAGNOSTIC] PDCCH zero-padded search error: %s\n', ME_diag_pdcch.message);
                end
            end
            
            if isempty(dci_decoded)
                sib1_prbs = (0 : min(effective_rbs, 6) - 1).';
                sib1_mcs = 5;
                sib1_rv = 0;
                trblklen = 72;
            end
        end
        
        % SFN derived SIB1 RV sequence
        sib1_rv_seq = [0, 2, 3, 1];
        sib1_rv_actual = sib1_rv_seq(floor(mod(even_sfn_decoded, 8)/2) + 1);
        fprintf('  Actual SIB1 RV (from SFN): %d (DCI RV was %d)\n', sib1_rv_actual, sib1_rv);
        
        % Candidates for CFI search
        cfi_candidates = [decoded_cfi, 1, 2, 3];
        [~, unique_cfi_indices] = unique(cfi_candidates, 'stable');
        cfi_candidates = cfi_candidates(unique_cfi_indices);
        
        % Channel estimation window configurations (9x9 with averaging, 1x1 pure interpolation)
        window_options = [9, 9; 1, 1];
        
        sib1_rx_bits = [];
        sib1_crc = 1;
        sib1_decoded_successfully = false;
        
        % -------------------------------------------------------------------
        % PRB blind search: The PDCCH decode can occasionally latch onto a
        % false-positive DCI (SI-RNTI is 16 bits -- probability ~1/65536 per
        % candidate, but with many aggregation levels it can happen). When
        % the DCI-derived PRB allocation fails ALL TBS candidates even with
        % RV=0, the PRB set is almost certainly wrong.
        % Strategy: try DCI PRBs first; if they fail, sweep common SIB1
        % allocations (1-8 PRBs starting at PRB 0 -- SIB1 is always in the
        % common search space, starting at PRB 0).
        % -------------------------------------------------------------------
        dci_prbs = sib1_prbs(sib1_prbs < effective_rbs);
        if isempty(dci_prbs)
            dci_prbs = (0 : min(effective_rbs, 6) - 1).';
        end
        
        prb_candidates = {};
        prb_candidates{1} = dci_prbs;                    % Decoded DCI PRB allocation (highest priority)
        
        % Add PRB allocations starting from PRB 0 (common SIB1 placement 0 to x)
        for n_prb_blind = [6, 4, 2, 3, 5, 8, 1, 7]
            if n_prb_blind <= effective_rbs
                cand_prb = (0 : n_prb_blind - 1).';
                if ~any(cellfun(@(x) isequal(x, cand_prb), prb_candidates))
                    prb_candidates{end+1} = cand_prb;
                end
            end
        end
        
        for prb_cand_idx = 1:length(prb_candidates)
        sib1_prbs_try = prb_candidates{prb_cand_idx};
        if prb_cand_idx == 1
            fprintf('  [PRB] Trying DCI-derived PRBs: %d to %d (%d PRBs)\n', ...
                sib1_prbs_try(1), sib1_prbs_try(end), length(sib1_prbs_try));
        elseif prb_cand_idx <= 10
            fprintf('  [PRB] Blind fallback: trying %d PRBs (%d to %d)\n', ...
                length(sib1_prbs_try), sib1_prbs_try(1), sib1_prbs_try(end));
        end
        
        pdsch = struct;
        if ports_val > 1
            pdsch.TxScheme = 'TxDiversity';
            pdsch.NLayers  = ports_val;  % TxDiversity for P ports requires P layers (SFBC-FSTD)
        else
            pdsch.TxScheme = 'Port0';
            pdsch.NLayers  = 1;
        end
        pdsch.Modulation = 'QPSK';
        pdsch.PRBSet = sib1_prbs_try;
        pdsch.RNTI = 65535; % SI-RNTI
        
        % ---------------------------------------------------------------
        % HARQ-Combining: SIB1 is broadcast every 80 ms, cycling through
        % RV sequence [0,2,3,1] across 4 consecutive even-SFN frames.
        % ---------------------------------------------------------------
        
        % Build list: step frame_offset across full signal buffer around anchor.
        % SFN advances by 1 per 10 ms; filter to even SFNs (SIB1 rule).
        sf5_candidates = struct('start', {}, 'sfn', {}, 'rv', {});
        for frame_offset = -20:20   % full buffer search window
            cand_sfn   = even_sfn_decoded + frame_offset;   % 1 SFN per 10ms
            cand_start = subframe_5_start + frame_offset * SF_LEN_SAMPLES * 10;
            if cand_start >= 1 && cand_start + SF_LEN_SAMPLES - 1 <= length(rx_signal)
                if mod(cand_sfn, 2) == 0
                    cand_rv_idx = floor(mod(cand_sfn, 8) / 2) + 1;
                    cand_rv     = sib1_rv_seq(cand_rv_idx);
                    sf5_candidates(end+1) = struct('start', cand_start, 'sfn', cand_sfn, 'rv', cand_rv);
                end
            end
        end
        if prb_cand_idx == 1
            fprintf('  [HARQ] Found %d candidate SIB1 subframe-5 instances in buffer.\n', length(sf5_candidates));
            for cc = 1:length(sf5_candidates)
                fprintf('  [HARQ]   Candidate %d: SFN=%d, RV=%d, StartSample=%d\n', ...
                    cc, sf5_candidates(cc).sfn, sf5_candidates(cc).rv, sf5_candidates(cc).start);
            end
        end
        
        if isempty(sf5_candidates)
            if prb_cand_idx == 1
                fprintf('  [HARQ] No candidates found. Cannot decode SIB1.\n');
            end
        end
        
        % Pre-extract PDSCH LLRs for every candidate x every (window, CFI) combo.
        % This avoids re-extracting inside the TBS search loop.
        cand_llr_store     = cell(size(window_options, 1), length(cfi_candidates), length(sf5_candidates));
        cand_llr_store_zf  = cell(size(window_options, 1), length(cfi_candidates), length(sf5_candidates));  % ZF (nest→0) variant
        sf5_llr_variants = cell(1, length(sf5_candidates));
        cand_rv_store    = zeros(1, length(sf5_candidates));
        cand_sfn_store   = zeros(1, length(sf5_candidates));
        
        for w_idx_pre = 1:size(window_options, 1)
            fw = window_options(w_idx_pre, 1);
            tw = window_options(w_idx_pre, 2);
            for cfi_idx_pre = 1:length(cfi_candidates)
                cfi_pre = cfi_candidates(cfi_idx_pre);
                for cc = 1:length(sf5_candidates)
                    cand = sf5_candidates(cc);
                    cand_rv_store(cc)  = cand.rv;
                    cand_sfn_store(cc) = cand.sfn;
                    try
                        % Fine CRS timing re-synchronization for each candidate subframe
                        best_cand_start = cand.start;
                        try
                            best_dt_cand = 0;
                            max_crs_cand = -Inf;
                            eff_rbs_c = min(bw_rbs, NDLRB);
                            vsh_c = mod(pci, 6);
                            crs_seq_c = get_crs(pci, 10, 0, eff_rbs_c);
                            
                            for dt_try = -16:16
                                c_try = cand.start + dt_try;
                                if c_try < 1 || c_try + SF_LEN_SAMPLES > length(rx_signal); continue; end
                                sym0_t = rx_signal(c_try + CP_LEN_0 : c_try + CP_LEN_0 + FFT_SIZE - 1);
                                sym0_f = fft(sym0_t) / sqrt(FFT_SIZE);
                                sc_sym0 = [sym0_f(FFT_SIZE - eff_rbs_c*6 + 1 : end); sym0_f(2 : eff_rbs_c*6 + 1)];
                                
                                corr_val = 0;
                                for m_p = 0 : (2 * eff_rbs_c - 1)
                                    k_r = 6 * m_p + mod(0 + vsh_c, 6) + 1;
                                    corr_val = corr_val + sc_sym0(k_r) * conj(crs_seq_c(m_p + 1));
                                end
                                if abs(corr_val) > max_crs_cand
                                    max_crs_cand = abs(corr_val);
                                    best_dt_cand = dt_try;
                                end
                            end
                            best_cand_start = cand.start + best_dt_cand;
                        catch
                            best_cand_start = cand.start;
                        end

                        % Extract 14 OFDM symbols at fine-tuned timing offset
                        syms_fft_cand = zeros(14, FFT_SIZE);
                        cur_c = best_cand_start;
                        for s_c = 1:14
                            cp_c  = ternary(s_c == 1 || s_c == 8, CP_LEN_0, CP_LEN_N);
                            cur_c = cur_c + cp_c;
                            sym_fc = fft(rx_signal(cur_c : cur_c + FFT_SIZE - 1)) / sqrt(FFT_SIZE);
                            syms_fft_cand(s_c, :) = sym_fc;
                            cur_c = cur_c + FFT_SIZE;
                        end
                        sg_c = [syms_fft_cand(:, FFT_SIZE - effective_rbs*6 + 1 : end), ...
                                syms_fft_cand(:, 2 : effective_rbs*6 + 1)].';
                        
                        % Channel estimation
                        enb_c        = enb_sf5;
                        enb_c.NFrame = cand.sfn;
                        enb_c.CFI    = cfi_pre;
                        
                        % Custom 4-port CRS channel estimate or LTE Toolbox estimate
                        if w_idx_pre == 1 && cand.start == subframe_5_start && cand.sfn == even_sfn_decoded
                            h_c = h_est_sf5;
                        else
                            cec_c = struct('PilotAverage', 'UserDefined', 'FreqWindow', fw, 'TimeWindow', tw, ...
                                           'InterpType', 'Cubic', 'InterpWindow', 'Centred', 'InterpWinSize', 1);
                            h4d_c = lteDLChannelEstimate(enb_c, cec_c, reshape(sg_c, [num_subcarriers, 14, 1]));
                            h_c   = reshape(h4d_c, [num_subcarriers, 14, ports_val]);
                        end
                        
                        pdsch_c    = pdsch;
                        pdsch_c.RV = cand.rv;
                        
                        llr_variants = {};
                        rx_grid_3d = reshape(sg_c, [num_subcarriers, 14, 1]);
                        h_est_4d   = reshape(h_c, [num_subcarriers, 14, 1, ports_val]);
                        
                        for vrb_fmt = {'Localized', 'Distributed'}
                            pdsch_c.VRBFormat = vrb_fmt{1};
                            
                            % SIB1 requires RNTI 65535, but testing RNTI 0 handles potential masking artifacts
                            for rnti_val = [65535, 0]
                                pdsch_c.RNTI = rnti_val;
                                try
                                    % Dynamic noise estimate 'nest' as per MATLAB SIB1 Recovery tutorial
                                    [llr_tb, eq_tb] = ltePDSCHDecode(enb_c, pdsch_c, rx_grid_3d, h_est_4d, nest);
                                catch
                                    try
                                        % Fallback: Extract 1D resources using ltePDSCHIndices & lteExtractResources
                                        pdschIndices = ltePDSCHIndices(enb_c, pdsch_c, pdsch_c.PRBSet);
                                        [pdschRx, pdschHest] = lteExtractResources(pdschIndices, rx_grid_3d, h_est_4d);
                                        [llr_tb, eq_tb] = ltePDSCHDecode(enb_c, pdsch_c, pdschRx, pdschHest, nest);
                                    catch
                                        continue;
                                    end
                                end
                                
                                if iscell(llr_tb); llr_tb = llr_tb{1}; end
                                if iscell(eq_tb);  eq_tb  = eq_tb{1};  end
                                
                                p_h_mean = mean(abs(h_c).^2, 'all');
                                snr_lin  = p_h_mean / max(nest, 1e-9);
                                snr_scale = max(snr_lin, 1.0);
                                
                                % 1. Standard unscaled LLR (MathWorks official ltePDSCHDecode -> lteDLSCHDecode pipeline)
                                llr_variants{end+1} = struct('llr', double(llr_tb), 'eq', eq_tb, ...
                                                             'vrb', vrb_fmt{1}, 'rnti', rnti_val, ...
                                                             'w_idx', w_idx_pre, 'cfi_idx', cfi_idx_pre);
                                                             
                                % 2. SNR-scaled LLR variant
                                llr_variants{end+1} = struct('llr', double(llr_tb) * snr_scale, 'eq', eq_tb, ...
                                                             'vrb', vrb_fmt{1}, 'rnti', rnti_val, ...
                                                             'w_idx', w_idx_pre, 'cfi_idx', cfi_idx_pre);
                            end
                        end
                        
                        % ----------------------------------------------------------------
                        % Zero-Forcing variant: repeat with nest=1e-9 (≈ ZF equaliser).
                        % Tests the hypothesis that the MMSE noise estimate (nest from
                        % lteDLChannelEstimate) is inflated by frequency-selective channel
                        % variation, which suppresses LLR magnitudes toward zero and
                        % prevents the Turbo decoder from converging.
                        % ----------------------------------------------------------------
                        try
                            pdsch_c.VRBFormat = 'Localized';
                            pdsch_c.RNTI = 65535;
                            [llr_zf, eq_zf] = ltePDSCHDecode(enb_c, pdsch_c, rx_grid_3d, h_est_4d, 1e-9);
                            if iscell(llr_zf); llr_zf = llr_zf{1}; end
                            if iscell(eq_zf);  eq_zf  = eq_zf{1};  end
                            p_h_mean_zf = mean(abs(h_c).^2, 'all');
                            snr_lin_zf  = p_h_mean_zf / max(nest, 1e-9);
                            llr_variants{end+1} = struct('llr', double(llr_zf), 'eq', eq_zf, ...
                                                         'vrb', 'Localized', 'rnti', 65535, ...
                                                         'w_idx', w_idx_pre, 'cfi_idx', cfi_idx_pre);
                            llr_variants{end+1} = struct('llr', double(llr_zf) * max(snr_lin_zf, 1.0), 'eq', eq_zf, ...
                                                         'vrb', 'Localized', 'rnti', 65535, ...
                                                         'w_idx', w_idx_pre, 'cfi_idx', cfi_idx_pre);
                        catch
                        end
                        
                        % Store MMSE LLR (index 1) and ZF LLR (last entry) separately.
                        if ~isempty(llr_variants)
                            cand_llr_store{w_idx_pre, cfi_idx_pre, cc} = llr_variants{1}.llr;
                            if length(llr_variants) >= 5
                                cand_llr_store_zf{w_idx_pre, cfi_idx_pre, cc} = llr_variants{end}.llr;
                            else
                                cand_llr_store_zf{w_idx_pre, cfi_idx_pre, cc} = [];
                            end
                        else
                            cand_llr_store{w_idx_pre, cfi_idx_pre, cc}    = [];
                            cand_llr_store_zf{w_idx_pre, cfi_idx_pre, cc} = [];
                        end
                        
                        if w_idx_pre == 1 && cfi_idx_pre == 1
                            sf5_llr_variants{cc} = llr_variants;
                        end
                        
                        if cand.start == subframe_5_start && w_idx_pre == 1 && cfi_idx_pre == 1 && prb_cand_idx <= 10
                            try
                                if ~isempty(llr_variants)
                                    eq_s = llr_variants{1}.eq;
                                    eq_s_norm = eq_s(:) / max(sqrt(mean(abs(eq_s(:)).^2)), 1e-9);
                                    qpsk_ref = [1+1i, -1+1i, -1-1i, 1-1i] / sqrt(2);
                                    qpsk_ref_norm = qpsk_ref / sqrt(mean(abs(qpsk_ref).^2));
                                    [err_dist, ~] = min(abs(eq_s_norm - qpsk_ref_norm), [], 2);
                                    evm_val = mean(err_dist.^2);
                                    evm_rms_pct = sqrt(evm_val) * 100;
                                else
                                    evm_rms_pct = NaN;
                                end
                            catch
                                evm_rms_pct = NaN;
                            end
                            if ~isempty(llr_variants)
                                llr_m = llr_variants{1}.llr;
                                fprintf('  [DEBUG PDSCH] Anchor SFN=%d RV=%d: LLR Mean=%.4f Std=%.4f PctPos=%.2f%%  Size=%dx%d  PDSCH_EVM=%.2f%%\n', ...
                                    cand.sfn, cand.rv, mean(llr_m), std(llr_m), mean(llr_m > 0)*100, size(llr_m, 1), size(llr_m, 2), evm_rms_pct);
                                
                                % Plot PDSCH Constellation for the DCI-derived PRB candidate
                                if prb_cand_idx == 1 && ~isempty(llr_variants{1}.eq)
                                    try
                                        eq_s = llr_variants{1}.eq;
                                        figure('Name', sprintf('PDSCH Subframe 5 Constellation (PRBs %d..%d)', sib1_prbs_try(1), sib1_prbs_try(end)));
                                        plot(real(eq_s(:)), imag(eq_s(:)), 'b.', 'MarkerSize', 6);
                                        hold on;
                                        qpsk_pts = [1+1i, -1+1i, -1-1i, 1-1i];
                                        plot(real(qpsk_pts), imag(qpsk_pts), 'r+', 'MarkerSize', 12, 'LineWidth', 2);
                                        hold off;
                                        grid on;
                                        title(sprintf('PDSCH Equalized Constellation (PRBs %d..%d, EVM = %.2f%%)', ...
                                            sib1_prbs_try(1), sib1_prbs_try(end), evm_rms_pct));
                                        xlabel('In-Phase (I)'); ylabel('Quadrature (Q)');
                                        axis equal; axis([-2 2 -2 2]); drawnow;
                                    catch
                                    end
                                end
                            end
                        end
                    catch ME_pre
                        fprintf('  [HARQ] Pre-extract failed SFN=%d CFI=%d W=%dx%d: %s\n', ...
                            cand.sfn, cfi_pre, fw, tw, ME_pre.message);
                        cand_llr_store{w_idx_pre, cfi_idx_pre, cc} = [];
                    end
                end
            end
        end
        
        % Sort candidates in preferred HARQ order: RV=0 first (most systematic bits),
        % then 2, 3, 1. Within same RV, chronological order.
        rv_order_pref = [0, 2, 3, 1];
        rv_sort_keys  = arrayfun(@(c) find(rv_order_pref == c.rv, 1), sf5_candidates);
        [~, sorted_cand_idx] = sort(rv_sort_keys);
        
        % ---------------------------------------------------------------
        % FAST DIAGNOSTIC: Try single-frame decode on ALL candidates
        % (especially RV=0 candidates) across all LLR variants.
        % ---------------------------------------------------------------
        all_standard_tbs = [176; 208; 144; 256; 328; 120; 152; 224; 72; 56; 88; 104; 136; 168; 184];
        crc_passed_diag = false;
        tbs_diag_list = unique([trblklen; all_standard_tbs; lteTBS(length(sib1_prbs_try), 0:26)]);
        
        for cand_idx_diag = sorted_cand_idx
            if crc_passed_diag; break; end
            cand_rv_d  = cand_rv_store(cand_idx_diag);
            cand_sfn_d = cand_sfn_store(cand_idx_diag);
            llr_vars_cand = sf5_llr_variants{cand_idx_diag};
            if isempty(llr_vars_cand); continue; end
            
            enb_sf5_d = enb_sf5;
            enb_sf5_d.NFrame = cand_sfn_d;
            
            for v_idx = 1:length(llr_vars_cand)
                if crc_passed_diag; break; end
                v_item = llr_vars_cand{v_idx};
                best_llr = v_item.llr;
                
                for sign_flip = [1, -1]
                    if crc_passed_diag; break; end
                    llr_to_try = sign_flip * best_llr;
                    
                    for tbs_d = tbs_diag_list.'
                        pdsch_d = pdsch; pdsch_d.RV = cand_rv_d; pdsch_d.RNTI = v_item.rnti;
                        pdsch_d.VRBFormat = v_item.vrb;
                        pdsch_d.NLayers = 1;  % DL-SCH decoder operates on 1 codeword (1 layer)
                        try
                            [bd, cd] = lteDLSCHDecode(enb_sf5_d, pdsch_d, tbs_d, llr_to_try);
                            if iscell(cd); cd = cd{1}; end
                            if double(cd) == 0
                                if iscell(bd); bd = bd{1}; end
                                if any(double(bd))
                                    fprintf('\n  [+] [SIB1 DECODED SUCCESSFULLY!] Single-frame SFN=%d, RV=%d, VRB=%s, RNTI=%d, Sign=%+d, TBS=%d\n', ...
                                        cand_sfn_d, cand_rv_d, v_item.vrb, v_item.rnti, sign_flip, tbs_d);
                                    crc_passed_diag = true;
                                    sib1_rx_bits = double(bd);
                                    sib1_crc = 0;
                                    trblklen = tbs_d;
                                    sib1_decoded_successfully = true;
                                    break;
                                end
                            end
                        catch
                        end
                    end
                end
            end
        end
        if ~crc_passed_diag && prb_cand_idx <= 10
            fprintf('  [DIAG] Single-frame scan across all candidate frames: No TBS decoded with current PRB candidate.\n');
        end
        
        % Group candidates by 80ms SIB1 TTI window (floor(SFN/8))
        win_keys = arrayfun(@(c) floor(c.sfn / 8), sf5_candidates);
        unique_wins = unique(win_keys, 'stable');
        
        % HARQ decode loop: try all window x CFI combinations.
        % Outer loop tries both MMSE LLRs and ZF LLRs (nest=1e-9) so that an
        % inflated noise estimate from lteDLChannelEstimate is not fatal.
        for store_pair = {cand_llr_store, cand_llr_store_zf}
            active_store = store_pair{1};
            if sib1_decoded_successfully; break; end
            
            for w_idx = 1:size(window_options, 1)
                if sib1_decoded_successfully; break; end
                fw = window_options(w_idx, 1);
                tw = window_options(w_idx, 2);
                
                for cfi_idx = 1:length(cfi_candidates)
                    if sib1_decoded_successfully; break; end
                    cfi_val = cfi_candidates(cfi_idx);
                    enb_sf5.CFI = cfi_val;
                    
                    % TBS candidates: include all standard LTE SIB1 payload sizes.
                    mcs_to_itbs_inner = [0:9, 9:15, 15:26];
                    if sib1_mcs >= 0 && sib1_mcs <= 28
                        itbs_inner = mcs_to_itbs_inner(sib1_mcs + 1);
                        tbs_from_prb = lteTBS(length(sib1_prbs_try), itbs_inner);
                    else
                        tbs_from_prb = 72;
                    end
                    tbs_candidates = unique([tbs_from_prb; all_standard_tbs; lteTBS(length(sib1_prbs_try), 0:26)]);
                    
                    for tbs_val = tbs_candidates.'
                        if sib1_decoded_successfully; break; end
                        
                        for sign_flip = [1, -1]
                            if sib1_decoded_successfully; break; end
                            
                            % First strategy: HARQ combine within each 80ms window in chronological order (RV 0->2->3->1)
                            for win_id = unique_wins
                                if sib1_decoded_successfully; break; end
                                win_cand_indices = find(win_keys == win_id);
                                
                                % Sort candidates in this window by SFN (chronological)
                                [~, win_sort_idx] = sort(cand_sfn_store(win_cand_indices));
                                ordered_win_cands = win_cand_indices(win_sort_idx);
                                
                                harq_state = [];
                                n_combined = 0;
                                
                                for cc = ordered_win_cands
                                    llr_c = active_store{w_idx, cfi_idx, cc};
                                    if isempty(llr_c); continue; end
                                    
                                    llr_c_to_use = sign_flip * llr_c;
                                    rv_c = cand_rv_store(cc);
                                    sfn_c = cand_sfn_store(cc);
                                    enb_c2 = enb_sf5;
                                    enb_c2.NFrame = sfn_c;
                                    pdsch_c2 = pdsch;
                                    pdsch_c2.RV = rv_c;
                                    pdsch_c2.NLayers = 1;  % DL-SCH decoder operates on 1 codeword (1 layer)
                                    
                                    try
                                        if isempty(harq_state)
                                            [bits_try, crc_try, harq_state] = lteDLSCHDecode(enb_c2, pdsch_c2, tbs_val, llr_c_to_use);
                                        else
                                            [bits_try, crc_try, harq_state] = lteDLSCHDecode(enb_c2, pdsch_c2, tbs_val, llr_c_to_use, harq_state);
                                        end
                                        if iscell(bits_try); bits_try = bits_try{1}; end
                                        if iscell(crc_try);  crc_try  = crc_try{1};  end
                                        bits_try = double(bits_try);
                                        crc_try  = double(crc_try);
                                        n_combined = n_combined + 1;
                                        
                                        if crc_try == 0 && any(bits_try)
                                            sib1_rx_bits = bits_try;
                                            sib1_crc     = crc_try;
                                            trblklen     = tbs_val;
                                            fprintf('  [+] SIB1 Decoded! (80ms Window SFN=%d) Win=%dx%d CFI=%d TBS=%d Sign=%+d after %d HARQ frame(s)\n', ...
                                                win_id*8, fw, tw, cfi_val, tbs_val, sign_flip, n_combined);
                                            sib1_decoded_successfully = true;
                                            break;
                                        end
                                    catch ME_harq
                                    end
                                end
                            end
                            
                            % Fallback: HARQ combine across all windows sorted by RV preference
                            if ~sib1_decoded_successfully
                                harq_state = [];
                                n_combined = 0;
                                for cc = sorted_cand_idx
                                    llr_c = active_store{w_idx, cfi_idx, cc};
                                    if isempty(llr_c); continue; end
                                    llr_c_to_use = sign_flip * llr_c;
                                    rv_c = cand_rv_store(cc);
                                    sfn_c = cand_sfn_store(cc);
                                    enb_c2 = enb_sf5;
                                    enb_c2.NFrame = sfn_c;
                                    pdsch_c2 = pdsch;
                                    pdsch_c2.RV = rv_c;
                                    pdsch_c2.NLayers = 1;  % DL-SCH decoder operates on 1 codeword (1 layer)
                                    try
                                        if isempty(harq_state)
                                            [bits_try, crc_try, harq_state] = lteDLSCHDecode(enb_c2, pdsch_c2, tbs_val, llr_c_to_use);
                                        else
                                            [bits_try, crc_try, harq_state] = lteDLSCHDecode(enb_c2, pdsch_c2, tbs_val, llr_c_to_use, harq_state);
                                        end
                                        if iscell(bits_try); bits_try = bits_try{1}; end
                                        if iscell(crc_try);  crc_try  = crc_try{1};  end
                                        bits_try = double(bits_try);
                                        crc_try  = double(crc_try);
                                        n_combined = n_combined + 1;
                                        if crc_try == 0 && any(bits_try)
                                            sib1_rx_bits = bits_try;
                                            sib1_crc     = crc_try;
                                            trblklen     = tbs_val;
                                            fprintf('  [+] SIB1 Decoded! (Global HARQ) Win=%dx%d CFI=%d TBS=%d Sign=%+d after %d HARQ frame(s)\n', ...
                                                fw, tw, cfi_val, tbs_val, sign_flip, n_combined);
                                            sib1_decoded_successfully = true;
                                            break;
                                        end
                                    catch
                                    end
                                end
                            end
                        end
                    end
                    if sib1_decoded_successfully; break; end
                end
                if sib1_decoded_successfully; break; end
            end  % w_idx
            if sib1_decoded_successfully; break; end
        end  % store_pair

        if sib1_decoded_successfully
            sib1_prbs = sib1_prbs_try;  % record which PRB set succeeded
            fprintf('  [PRB] Succeeded with %d PRBs (0 to %d)\n', length(sib1_prbs_try), sib1_prbs_try(end));
            break;
        end
        end  % end PRB candidate loop
        
        if sib1_decoded_successfully
            break;
        end
    end
    
    if sib1_crc == 0
            fprintf('[+] SIB1 DL-SCH Decoding Succeeded! CRC Passed!\n');
            fprintf('  Raw Bits: %s\n', num2str(sib1_rx_bits.'));
            
            if length(sib1_rx_bits) == 72
                % Unpack custom SIB1 fields:
                % PLMN MCC (12 bits)
                mcc_val = 0;
                for d = 0:2
                    digit_bits = sib1_rx_bits(4*d + 1 : 4*d + 4).';
                    digit_val = digit_bits(1)*8 + digit_bits(2)*4 + digit_bits(3)*2 + digit_bits(4)*1;
                    mcc_val = mcc_val * 10 + digit_val;
                end
                
                % PLMN MNC (8 bits)
                mnc_val = 0;
                for d = 0:1
                    digit_bits = sib1_rx_bits(12 + 4*d + 1 : 12 + 4*d + 4).';
                    digit_val = digit_bits(1)*8 + digit_bits(2)*4 + digit_bits(3)*2 + digit_bits(4)*1;
                    mnc_val = mnc_val * 10 + digit_val;
                end
                
                % TAC (16 bits)
                tac_bits = sib1_rx_bits(21:36).';
                tac_val = 0;
                for b = 1:16
                    tac_val = tac_val * 2 + tac_bits(b);
                end
                
                % Cell ID (28 bits)
                cell_bits = sib1_rx_bits(37:64).';
                cell_val = 0;
                for b = 1:28
                    cell_val = cell_val * 2 + cell_bits(b);
                end
                
                % Active Band (8 bits)
                band_bits = sib1_rx_bits(65:72).';
                band_val = 0;
                for b = 1:8
                    band_val = band_val * 2 + band_bits(b);
                end
                
                fprintf('\n================ SIB1 DECODED VALUES ================\n');
                fprintf('  PLMN MCC (Mobile Country Code)   : %d\n', mcc_val);
                fprintf('  PLMN MNC (Mobile Network Code)   : %d\n', mnc_val);
                fprintf('  Tracking Area Code (TAC)         : %d (0x%s)\n', tac_val, dec2hex(tac_val));
                fprintf('  Cell Identity (Cell ID)          : %d (0x%s)\n', cell_val, dec2hex(cell_val));
                fprintf('  Active LTE Band                  : Band %d\n', band_val);
                fprintf('=====================================================\n\n');
                
                fd_debug = fopen('debug_output.txt', 'a');
                fprintf(fd_debug, 'SIB1 Decode SUCCESS: MCC=%d, MNC=%d, TAC=%d, CellID=%d, Band=%d\n', mcc_val, mnc_val, tac_val, cell_val, band_val);
                fclose(fd_debug);
            else
                fprintf('  Note: Real SIB1 detected (length %d bits). Skipping custom mock unpack.\n', length(sib1_rx_bits));
                fd_debug = fopen('debug_output.txt', 'a');
                fprintf(fd_debug, 'SIB1 Decode SUCCESS: length=%d\n', length(sib1_rx_bits));
                fclose(fd_debug);
            end
        else
            fprintf('[-] SIB1 DL-SCH Decoding Failed. CRC Mismatch.\n');
            fd_debug = fopen('debug_output.txt', 'a');
            fprintf(fd_debug, 'SIB1 Decode FAILED: CRC mismatch\n');
            fclose(fd_debug);
        end
    catch ME
        fprintf('[-] Subframe 5 Processing ERROR: %s\n', ME.message);
        fd_debug = fopen('debug_output.txt', 'a');
        fprintf(fd_debug, 'Subframe 5 Processing ERROR: %s\n', ME.message);
        fclose(fd_debug);
    end
else
    fprintf('[-] Not enough samples in buffer to decode Subframe 5.\n');
end


%% 14. Decoding SI-1 / SIB2 (PDSCH) on SI Window
fprintf('\n==================================================\n');
fprintf('=== Decoding SI-1 (SIB2) in SI Window ===\n');
fprintf('==================================================\n');

% SIB1 ASN.1 revealed:
% SI-1 Periodicity: rf16 (16 radio frames = 160 ms)
% SI Window Length: ms40 (40 ms = 40 subframes)
% SIB2 is always mapped to SI-1 (first element in schedulingInfoList).

% 1. Find SI-1 Window start frame (SFN mod 16 == 0)
si1_win_start_sfn = -1;
for f_off = [0, 16, -16, 32, -32]
    cand_sfn = sfn_sf0 + f_off;
    cand_sfn_mod16 = mod(cand_sfn, 16);
    sfn_win0 = cand_sfn - cand_sfn_mod16;
    sf_offset = (sfn_win0 - sfn_sf0) * 10;
    candidate_start = subframe_0_start + sf_offset * SF_LEN_SAMPLES;
    if candidate_start >= 1 && candidate_start + 40 * SF_LEN_SAMPLES <= length(rx_signal)
        si1_win_start_sfn = sfn_win0;
        break;
    end
end

if si1_win_start_sfn >= 0
    fprintf('[+] Found SI-1 Window starting at SFN = %d (SFN mod 16 = 0)\n', si1_win_start_sfn);
    
    sib2_decoded_successfully = false;
    sib2_rx_bits = [];
    
    % Find all SI-1 40ms windows in the sample buffer
    win_start_sfns = [];
    for f_off = -30:30
        cand_sfn = sfn_sf0 + f_off;
        if mod(cand_sfn, 16) == 0
            sf_offset = (cand_sfn - sfn_sf0) * 10;
            candidate_start = subframe_0_start + sf_offset * SF_LEN_SAMPLES;
            if candidate_start >= 1 && candidate_start + 40 * SF_LEN_SAMPLES <= length(rx_signal)
                win_start_sfns = [win_start_sfns, cand_sfn];
            end
        end
    end
    
    % Candidate subframes inside 40ms SI-1 window(s):
    % 3GPP TS 36.331: SI-1 can be in any DL subframe EXCEPT sf #0 (MIB) and sf #5 of EVEN frames (SIB1).
    cand_subframe_list = [];
    for w_sfn = win_start_sfns
        % Priority 1: Subframe 5 of ODD frames (e.g. SFN 721 SF 5, SFN 723 SF 5) - primary SI-1 location
        for f_idx = [1, 3]
            cand_subframe_list = [cand_subframe_list; w_sfn + f_idx, 5];
        end
        % Priority 2: Other DL subframes (1, 6, 7, 8, 9, 2, 3, 4) across all 4 frames in the window
        for f_idx = 0:3
            sfn_c = w_sfn + f_idx;
            for sf_c = [1, 6, 7, 8, 9, 2, 3, 4]
                cand_subframe_list = [cand_subframe_list; sfn_c, sf_c];
            end
        end
    end
    
    for sf_idx = 1:size(cand_subframe_list, 1)
        if sib2_decoded_successfully; break; end
        
        target_sfn = cand_subframe_list(sf_idx, 1);
        target_sf  = cand_subframe_list(sf_idx, 2);
        
        % Double check 3GPP exclusion rule: never search SF 5 of even frames for SIB2
        if mod(target_sfn, 2) == 0 && target_sf == 5
            continue;
        end
        
        % Calculate subframe start sample
        sf_diff = (target_sfn - sfn_sf0) * 10 + target_sf;
        sf_start_sample = subframe_0_start + sf_diff * SF_LEN_SAMPLES;
        
        if sf_start_sample < 1 || sf_start_sample + SF_LEN_SAMPLES - 1 > length(rx_signal)
            continue;
        end
        
        % Fine CRS timing alignment for target subframe
        best_dt_si = 0;
        max_crs_si = -Inf;
        vsh_si = mod(pci, 6);
        eff_rbs_si = min(bw_rbs, NDLRB);
        crs_seq_si = get_crs(pci, target_sf, 0, eff_rbs_si);
        
        for dt_try = -16:16
            c_try = sf_start_sample + dt_try;
            if c_try < 1 || c_try + SF_LEN_SAMPLES > length(rx_signal); continue; end
            sym0_t = rx_signal(c_try + CP_LEN_0 : c_try + CP_LEN_0 + FFT_SIZE - 1);
            sym0_f = fft(sym0_t) / sqrt(FFT_SIZE);
            sc_sym0 = [sym0_f(FFT_SIZE - eff_rbs_si*6 + 1 : end); sym0_f(2 : eff_rbs_si*6 + 1)];
            
            corr_val = 0;
            for m_p = 0 : (2 * eff_rbs_si - 1)
                k_r = 6 * m_p + mod(0 + vsh_si, 6) + 1;
                corr_val = corr_val + sc_sym0(k_r) * conj(crs_seq_si(m_p + 1));
            end
            if abs(corr_val) > max_crs_si
                max_crs_si = abs(corr_val);
                best_dt_si = dt_try;
            end
        end
        sf_start_sample = sf_start_sample + best_dt_si;
        
        % Extract 14 OFDM symbols
        symbols_fft_si = zeros(14, FFT_SIZE);
        cur_sample = sf_start_sample;
        for s_idx = 1:14
            cp_len = ternary(s_idx == 1 || s_idx == 8, CP_LEN_0, CP_LEN_N);
            cur_sample = cur_sample + cp_len;
            sym_t = rx_signal(cur_sample : cur_sample + FFT_SIZE - 1);
            sym_f = fft(sym_t) / sqrt(FFT_SIZE);
            symbols_fft_si(s_idx, :) = sym_f;
            cur_sample = cur_sample + FFT_SIZE;
        end
        
        effective_rbs = min(bw_rbs, NDLRB);
        num_subcarriers = effective_rbs * 12;
        sg_si = [symbols_fft_si(:, FFT_SIZE - effective_rbs*6 + 1 : end), symbols_fft_si(:, 2 : effective_rbs*6 + 1)].';
        
        % Channel estimate
        enb_si = struct('NCellID', pci, 'NDLRB', effective_rbs, 'CellRefP', ports_val, 'CyclicPrefix', 'Normal', ...
                        'NSubframe', target_sf, 'NFrame', target_sfn, 'Ng', ng_str, 'PHICHDuration', phich_dur, 'DuplexMode', 'FDD');
        cec_si = struct('PilotAverage', 'UserDefined', 'FreqWindow', 13, 'TimeWindow', 9, ...
                        'InterpType', 'Cubic', 'InterpWindow', 'Centred', 'InterpWinSize', 1);
        try
            [h4d_si, nest_si] = lteDLChannelEstimate(enb_si, cec_si, reshape(sg_si, [num_subcarriers, 14, 1]));
            h_est_si = reshape(h4d_si, [num_subcarriers, 14, ports_val]);
            nest_si = max(nest_si, 1e-6);
        catch
            continue;
        end
        
        % Decode PCFICH
        try
            pcfichIndices = ltePCFICHIndices(enb_si, 'ports');
            [r_pcfich, c_pcfich, ~] = ind2sub([num_subcarriers, 14, ports_val], pcfichIndices(:, 1));
            pcfich_rx_syms = sg_si(sub2ind([num_subcarriers, 14], r_pcfich, c_pcfich));
            pcfich_h = h_est_si(pcfichIndices);
            [cfi_bits_si, ~] = ltePCFICHDecode(enb_si, pcfich_rx_syms, reshape(pcfich_h, [], 1, ports_val), nest_si);
            cfi_si = lteCFIDecode(cfi_bits_si);
        catch
            cfi_si = 2;
        end
        enb_si.CFI = cfi_si;
        
        % Decode PDCCH & Search SI-RNTI (65535)
        dci_found_si = false;
        si_prbs = [];
        si_mcs = 2;
        si_rv = 0;
        
        try
            pdcchIndices = ltePDCCHIndices(enb_si, 'ports');
            [r_pdcch, c_pdcch, ~] = ind2sub([num_subcarriers, 14, ports_val], pdcchIndices(:, 1));
            pdcch_rx_syms = sg_si(sub2ind([num_subcarriers, 14], r_pdcch, c_pdcch));
            pdcch_h = h_est_si(pdcchIndices);
            [pdcch_bits, ~] = ltePDCCHDecode(enb_si, pdcch_rx_syms, reshape(pdcch_h, [], 1, ports_val), nest_si);
            
            searchConfig_si = struct('SearchSpace', 'Common', 'RNTI', 65535, 'DCIFormat', 'Format1A');
            [dci_si, ~] = ltePDCCHSearch(enb_si, searchConfig_si, pdcch_bits);
            if isempty(dci_si)
                searchConfig_si_1c = struct('SearchSpace', 'Common', 'RNTI', 65535, 'DCIFormat', 'Format1C');
                [dci_si, ~] = ltePDCCHSearch(enb_si, searchConfig_si_1c, pdcch_bits);
            end
            
            if ~isempty(dci_si)
                dci_found_si = true;
                si_prbs = lteDCIResourceAllocation(enb_si, dci_si{1});
                if isfield(dci_si{1}, 'ModCoding')
                    si_mcs = dci_si{1}.ModCoding;
                end
                if isfield(dci_si{1}, 'RV')
                    si_rv = dci_si{1}.RV;
                end
                fprintf('  [+] SI-1 PDCCH Found at SFN=%d SF=%d! PRBs: %d..%d, MCS: %d, RV: %d\n', ...
                    target_sfn, target_sf, si_prbs(1), si_prbs(end), si_mcs, si_rv);
            end
        catch
        end
        
        % PRB candidates: DCI allocation if found, else blind allocations (0..5, 0..3, 0..7, etc.)
        if dci_found_si && ~isempty(si_prbs)
            prb_list_si = {si_prbs};
        else
            prb_list_si = {(0:5).', (0:3).', (0:7).', (0:1).', (0:9).'};
        end
        
        rx_grid_3d_si = reshape(sg_si, [num_subcarriers, 14, 1]);
        h_est_4d_si   = reshape(h_est_si, [num_subcarriers, 14, 1, ports_val]);
        
        for prb_idx = 1:length(prb_list_si)
            if sib2_decoded_successfully; break; end
            curr_prbs = prb_list_si{prb_idx};
            curr_prbs = curr_prbs(curr_prbs < effective_rbs);
            if isempty(curr_prbs); continue; end
            
            pdsch_si = struct();
            if ports_val > 1
                pdsch_si.TxScheme = 'TxDiversity';
                pdsch_si.NLayers  = ports_val;
            else
                pdsch_si.TxScheme = 'Port0';
                pdsch_si.NLayers  = 1;
            end
            pdsch_si.Modulation = 'QPSK';
            pdsch_si.PRBSet = curr_prbs;
            pdsch_si.RNTI = 65535;
            pdsch_si.RV = si_rv;
            
            % Demodulate PDSCH
            try
                [llr_si, ~] = ltePDSCHDecode(enb_si, pdsch_si, rx_grid_3d_si, h_est_4d_si, nest_si);
                if iscell(llr_si); llr_si = llr_si{1}; end
            catch
                continue;
            end
            
            % Calculate TBS candidates based on DCI MCS and PRB count
            mcs_to_itbs_si = [0:9, 9:15, 15:26];
            if si_mcs >= 0 && si_mcs <= 28
                itbs_si = mcs_to_itbs_si(si_mcs + 1);
                tbs_from_dci = lteTBS(length(curr_prbs), itbs_si);
            else
                tbs_from_dci = 1032;
            end
            
            % Generate comprehensive TBS candidate list
            standard_tbs_list = [176; 208; 144; 256; 328; 400; 480; 504; 552; 616; 712; 120; 152; 224; 88; 104; 136; 168; 184];
            extended_tbs_list = [872; 936; 968; 1000; 1032; 1064; 1096; 1128; 1160; 1192; 1224; 1256; 1288; 1320; 1352; 1384; 1416; 1480; 1544; 1608; 1672; 1736; 1800; 1864; 1928; 1992; 2024; 2088; 2152; 2216; 2264; 2328; 2360; 2424; 2472];
            
            try
                all_prb_tbs = lteTBS(length(curr_prbs), 0:26);
            catch
                all_prb_tbs = [];
            end
            
            tbs_candidates_si = unique([tbs_from_dci; all_prb_tbs; standard_tbs_list; extended_tbs_list]);
            
            for sign_flip = [1, -1]
                if sib2_decoded_successfully; break; end
                llr_try_si = sign_flip * double(llr_si);
                
                for tbs_try = tbs_candidates_si.'
                    pdsch_dec_si = pdsch_si;
                    pdsch_dec_si.NLayers = 1;
                    try
                        [bd_si, cd_si] = lteDLSCHDecode(enb_si, pdsch_dec_si, tbs_try, llr_try_si);
                        if iscell(cd_si); cd_si = cd_si{1}; end
                        if double(cd_si) == 0
                            if iscell(bd_si); bd_si = bd_si{1}; end
                            if any(double(bd_si))
                                % Safeguard: skip if payload matches SIB1
                                if exist('sib1_rx_bits', 'var') && ~isempty(sib1_rx_bits) && isequal(double(bd_si), double(sib1_rx_bits))
                                    continue;
                                end
                                
                                fprintf('\n==================================================\n');
                                fprintf('  [+] [SIB2 / SI-1 DECODED SUCCESSFULLY!]\n');
                                fprintf('  SFN = %d, Subframe = %d, TBS = %d bits, RV = %d\n', target_sfn, target_sf, tbs_try, si_rv);
                                fprintf('==================================================\n');
                                
                                sib2_rx_bits = double(bd_si);
                                sib2_decoded_successfully = true;
                                
                                % Print bit stream and hex representation
                                bit_str = sprintf('%d', sib2_rx_bits.');
                                fprintf('  Raw Bits (%d bits): %s\n', length(sib2_rx_bits), bit_str);
                                
                                % Convert bits to Hex
                                num_bytes = floor(length(sib2_rx_bits) / 8);
                                hex_bytes = '';
                                for b_i = 1:num_bytes
                                    byte_bits = sib2_rx_bits((b_i-1)*8 + 1 : b_i*8).';
                                    byte_val = sum(byte_bits .* [128 64 32 16 8 4 2 1]);
                                    hex_bytes = [hex_bytes, sprintf('%02X ', byte_val)];
                                end
                                fprintf('  Payload Hex Bytes: %s\n\n', hex_bytes);
                                
                                fd_debug = fopen('debug_output.txt', 'a');
                                fprintf(fd_debug, 'SIB2 Decode SUCCESS: SFN=%d, SF=%d, TBS=%d, Hex=%s\n', ...
                                    target_sfn, target_sf, tbs_try, hex_bytes);
                                fclose(fd_debug);
                                break;
                            end
                        end
                    catch
                    end
                end
            end
        end
    end
    if ~sib2_decoded_successfully
        fprintf('[-] SIB2 / SI-1 decoding sweep complete: CRC check did not pass in SI window.\n');
    end
else
    fprintf('[-] Could not locate SFN mod 16 = 0 frame in sample buffer for SI-1 window.\n');
end



% Helper to generate CRS pilots
function crs = get_crs(pci, ns, l, ndl_rb)
    if nargin < 4
        ndl_rb = 6;
    end
    c_init = 1024 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + 1;
    seq = lte_prbs_gen(c_init, 440);
    crs = zeros(2 * ndl_rb, 1);
    for m_prime = 0 : (2 * ndl_rb - 1)
        m = m_prime + (110 - ndl_rb);
        re = (1 - 2 * seq(2 * m + 1)) / sqrt(2);
        im = (1 - 2 * seq(2 * m + 2)) / sqrt(2);
        crs(m_prime + 1) = re + 1i * im;
    end
end

%% Helper Functions
function out = ternary(cond, val1, val2)
    if cond
        out = val1;
    else
        out = val2;
    end
end

function sfn_val = SFN_reconstruct(sfn_msb, is_sf0)
    % Standard LTE SFN has 10 bits. The MIB carries the 8 MSBs.
    % The remaining 2 LSBs are determined by the 40ms frame boundary.
    % Since we know the subframe, we can reconstruct the frame offset.
    sfn_val = sfn_msb * 4; 
end

function output = srsran_rm_conv_rx(input_seq, in_len, out_len)
    NCOLS = 32;
    RM_PERM_CC = [0, 16, 8, 24, 4, 20, 12, 28, 2, 18, 10, 26, 6, 22, 14, 30, ...
                  1, 17, 9, 25, 5, 21, 13, 29, 3, 19, 11, 27, 7, 23, 15, 31];
    
    RM_PERM_CC_INV = zeros(1, 32);
    for idx = 1:32
        RM_PERM_CC_INV(RM_PERM_CC(idx) + 1) = idx - 1;
    end
    
    nrows = floor((out_len / 3 - 1) / NCOLS) + 1;
    K_p = nrows * NCOLS;
    ndummy = K_p - out_len / 3;
    if ndummy < 0
        ndummy = 0;
    end
    
    tmp = NaN(1, 3 * K_p);
    
    k = 0; j = 0;
    while k < in_len
        d_i = floor((mod(j, K_p)) / nrows);
        d_j = mod(mod(j, K_p), nrows);
        
        if (d_j * NCOLS + RM_PERM_CC(d_i + 1) >= ndummy)
            in_val = input_seq(k + 1);
            if isnan(tmp(j + 1))
                tmp(j + 1) = in_val;
            elseif ~isnan(in_val)
                tmp(j + 1) = tmp(j + 1) + in_val;
            end
            k = k + 1;
        end
        j = j + 1;
        if j == 3 * K_p
            j = 0;
        end
    end
    
    output = zeros(1, out_len);
    for i = 0:(out_len / 3 - 1)
        d_i = floor((i + ndummy) / NCOLS);
        d_j = mod(i + ndummy, NCOLS);
        for col = 0:2
            tmp_idx = K_p * col + RM_PERM_CC_INV(d_j + 1) * nrows + d_i;
            o = tmp(tmp_idx + 1);
            if ~isnan(o)
                output(i * 3 + col + 1) = o;
            else
                output(i * 3 + col + 1) = 0;
            end
        end
    end
end

function seq = lte_prbs_gen(c_init, len)
    x1 = uint32(zeros(1, 31));
    x2 = uint32(zeros(1, 31));
    
    x1(1) = 1;
    for idx = 1:31
        x2(idx) = bitand(bitshift(uint32(c_init), -(idx-1)), 1);
    end
    
    seq = zeros(1, len);
    
    for step = 1:1600
        x1_next = bitand(bitxor(x1(4), x1(1)), 1);
        x1 = [x1(2:end), x1_next];
        
        x2_next = bitand(bitxor(bitxor(bitxor(x2(4), x2(3)), x2(2)), x2(1)), 1);
        x2 = [x2(2:end), x2_next];
    end
    
    for step = 1:len
        out1 = x1(1);
        x1_next = bitand(bitxor(x1(4), x1(1)), 1);
        x1 = [x1(2:end), x1_next];
        
        out2 = x2(1);
        x2_next = bitand(bitxor(bitxor(bitxor(x2(4), x2(3)), x2(2)), x2(1)), 1);
        x2 = [x2(2:end), x2_next];
        
        seq(step) = double(bitxor(out1, out2));
    end
end
