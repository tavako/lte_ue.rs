%% generate_mock_lte.m
% This MATLAB script generates a simulated 20ms LTE downlink baseband signal
% at the standard sample rate of 1.92 MHz (representing 6 PRBs / 1.4 MHz channel).
% It populates the standard LTE subframes with correct PSS, SSS, CRS pilots,
% and precodes the PBCH using standard 4-port SFBC-FSTD.
% It performs OFDM modulation (IFFT + Cyclic Prefix insertion) and exports the resulting
% complex baseband signal as an interleaved float32 binary file for the Rust analyzer.

clear; clc;

%% 1. Parameters
Fs = 1.92e6;                 % LTE sample rate for 6 PRBs (1.92 MHz)
N_fft = 128;                 % 128-point FFT for 1.4 MHz BW
N_subcarriers = 72;          % Middle 72 subcarriers (6 PRBs)
N_frame_samples = Fs * 0.020;% 20ms of samples (38,400 samples)
pci = 0;                     % Physical Cell ID (3 * N_ID_1 + N_ID_2)
n_id_2 = mod(pci, 3);        % PSS Root index indicator (0 => root 25, 1 => root 29, 2 => root 34)
n_id_1 = floor(pci / 3);     % SSS Group index

fprintf('Generating simulated LTE signal at %.2f MHz for PCI %d...\n', Fs/1e6, pci);

%% 2. Generate Primary Synchronization Signal (PSS)
switch n_id_2
    case 0, u = 25;
    case 1, u = 29;
    case 2, u = 34;
end
d_pss = zeros(62, 1);
for n = 0:30
    d_pss(n+1) = exp(-1i * pi * u * n * (n+1) / 63);
end
for n = 31:61
    d_pss(n+1) = exp(-1i * pi * u * (n+1) * (n+2) / 63);
end

%% 3. Generate Secondary Synchronization Signal (SSS)
d_sss = generate_sss_sequence(n_id_1, n_id_2);

%% 4. Generate Cell-Specific Reference Signals (CRS)
% In Slot 1 (ns = 1):
% Port 0 and Port 1 use symbol 0 (l = 0).
% Port 2 and Port 3 use symbol 1 (l = 1).
crs0 = generate_crs(pci, 1, 0);
crs1 = generate_crs(pci, 1, 0);
crs2 = generate_crs(pci, 1, 1);
crs3 = generate_crs(pci, 1, 1);

% Slot 1 Symbol 4 (l = 4) is also used by Port 0 and Port 1 for interpolation
crs0_sym4 = generate_crs(pci, 1, 4);
crs1_sym4 = generate_crs(pci, 1, 4);

%% 5. Construct OFDM Grid (Middle 72 Subcarriers)
grid = zeros(N_fft, 14); % 1ms subframe grid
subcarriers = [-36:-1, 1:36];

% Map SSS to middle 62 subcarriers
sss_mapped = zeros(N_fft, 1);
sss_mapped(N_fft - 30 : N_fft) = d_sss(1:31);
sss_mapped(2:32) = d_sss(32:62);
grid(:, 6) = sss_mapped; % Subframe symbol 5 (Slot 1, symbol 5)

% Map PSS to middle 62 subcarriers
pss_mapped = zeros(N_fft, 1);
pss_mapped(N_fft - 30 : N_fft) = d_pss(1:31);
pss_mapped(2:32) = d_pss(32:62);
grid(:, 7) = pss_mapped; % Subframe symbol 6 (Slot 1, symbol 6)

% Map PBCH and CRS to Slot 1, symbols 0, 1, 2, 3 (subframe symbols 7, 8, 9, 10)
qpsk_const = [1+1i, -1+1i, -1-1i, 1-1i] ./ sqrt(2);
rng(42); % Seed for reproducible QPSK symbols
pbch_symbols = qpsk_const(randi(4, 240, 1));
pbch_idx = 1;

v_shift = mod(pci, 6);

for s = 0:3
    col = 8 + s; % grid column (8, 9, 10, 11)
    
    % Find CRS subcarriers
    is_crs = false(72, 1);
    if s == 0
        % Port 0 CRS
        v0 = mod(v_shift, 6);
        is_crs(mod(0:71, 6) == v0) = true;
        % Port 1 CRS
        v1 = mod(3 + v_shift, 6);
        is_crs(mod(0:71, 6) == v1) = true;
    elseif s == 1
        % Port 2 CRS
        v2 = mod(v_shift, 6);
        is_crs(mod(0:71, 6) == v2) = true;
        % Port 3 CRS
        v3 = mod(3 + v_shift, 6);
        is_crs(mod(0:71, 6) == v3) = true;
    end
    
    % Extract available subcarriers
    available = find(~is_crs);
    
    % Map CRS symbols onto the grid
    if s == 0
        % Port 0 CRS
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v0
                crs_val = crs0(m_prime + 1);
                m_prime = m_prime + 1;
                k_val = subcarriers(k_idx);
                grid(mod(k_val + N_fft, N_fft) + 1, col) = crs_val;
            end
        end
        % Port 1 CRS
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v1
                crs_val = crs1(m_prime + 1);
                m_prime = m_prime + 1;
                k_val = subcarriers(k_idx);
                grid(mod(k_val + N_fft, N_fft) + 1, col) = grid(mod(k_val + N_fft, N_fft) + 1, col) + crs_val;
            end
        end
    elseif s == 1
        % Port 2 CRS
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v2
                crs_val = crs2(m_prime + 1);
                m_prime = m_prime + 1;
                k_val = subcarriers(k_idx);
                grid(mod(k_val + N_fft, N_fft) + 1, col) = crs_val;
            end
        end
        % Port 3 CRS
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v3
                crs_val = crs3(m_prime + 1);
                m_prime = m_prime + 1;
                k_val = subcarriers(k_idx);
                grid(mod(k_val + N_fft, N_fft) + 1, col) = grid(mod(k_val + N_fft, N_fft) + 1, col) + crs_val;
            end
        end
    end
    
    % Precode and map PBCH symbols onto the available subcarriers in pairs
    for pair = 1:2:length(available)
        k0_idx = available(pair);
        k1_idx = available(pair + 1);
        
        k0_val = subcarriers(k0_idx);
        k1_val = subcarriers(k1_idx);
        
        x0 = pbch_symbols(pbch_idx);
        x1 = pbch_symbols(pbch_idx + 1);
        pbch_idx = pbch_idx + 2;
        
        % 4-port Alamouti precoding
        y0 = x0 - conj(x1);
        y1 = x1 + conj(x0);
        
        % Map to FFT grid
        grid(mod(k0_val + N_fft, N_fft) + 1, col) = y0;
        grid(mod(k1_val + N_fft, N_fft) + 1, col) = y1;
    end
end

% Map CRS on Slot 1 Symbol 4 (column 12 of subframe grid) for interpolation
col12 = 12;
v0_sym4 = mod(3 + v_shift, 6);
v1_sym4 = mod(v_shift, 6);

% Port 0 CRS on Symbol 4
m_prime = 0;
for k_idx = 1:72
    if mod(k_idx-1, 6) == v0_sym4
        crs_val = crs0_sym4(m_prime + 1);
        m_prime = m_prime + 1;
        k_val = subcarriers(k_idx);
        grid(mod(k_val + N_fft, N_fft) + 1, col12) = crs_val;
    end
end

% Port 1 CRS on Symbol 4
m_prime = 0;
for k_idx = 1:72
    if mod(k_idx-1, 6) == v1_sym4
        crs_val = crs1_sym4(m_prime + 1);
        m_prime = m_prime + 1;
        k_val = subcarriers(k_idx);
        grid(mod(k_val + N_fft, N_fft) + 1, col12) = grid(mod(k_val + N_fft, N_fft) + 1, col12) + crs_val;
    end
end

%% 6. OFDM Modulation (IFFT + CP Insertion)
subframe_samples = [];
for s = 1:14
    time_sym = ifft(grid(:, s)) * sqrt(N_fft);
    
    if s == 1 || s == 8
        cp_len = 10;
    else
        cp_len = 9;
    end
    
    sym_with_cp = [time_sym(end - cp_len + 1 : end); time_sym];
    subframe_samples = [subframe_samples; sym_with_cp];
end

%% 7. Replicate to form 20ms Frame
rx_signal = repmat(subframe_samples, 20, 1);

% Add zero noise (for perfect sharp QPSK constellation testing)
noise = (randn(length(rx_signal), 1) + 1i * randn(length(rx_signal), 1)) * 0.4;
rx_signal = rx_signal + noise;

%% 8. Interleave and Export as Float32 Binary
iq = zeros(2 * length(rx_signal), 1);
iq(1:2:end) = real(rx_signal);
iq(2:2:end) = imag(rx_signal);

filename = 'matlab_lte.bin';
fid = fopen(filename, 'wb');
fwrite(fid, iq, 'float32');
fclose(fid);

fprintf('[+] Successfully generated and exported %d baseband samples to "%s"\n', length(rx_signal), filename);

%% --- Helper function to generate LTE SSS sequence ---
function s = generate_sss_sequence(n_id_1, n_id_2)
    x = zeros(31, 1);
    x(5) = 1;
    for i = 0:25
        x(i+6) = mod(x(i+3) + x(i+1), 2);
    end
    
    c = zeros(31, 1);
    c(5) = 1;
    for i = 0:25
        c(i+6) = mod(c(i+4) + c(i+1), 2);
    end
    
    z = zeros(31, 1);
    z(5) = 1;
    for i = 0:25
        z(i+6) = mod(z(i+5) + z(i+3) + mod(z(i+2) + z(i+1), 2), 2);
    end
    
    s_bpsk = 1 - 2*x;
    c_bpsk = 1 - 2*c;
    z_bpsk = 1 - 2*z;
    
    q_prime = floor(n_id_1 / 30);
    q = floor((n_id_1 + q_prime * (q_prime + 1) / 2) / 30);
    m_prime = n_id_1 + q * (q + 1) / 2;
    m0 = mod(m_prime, 31);
    m1 = mod(m0 + floor(m_prime / 31) + 1, 31);
    
    s = zeros(62, 1);
    for n = 0:30
        idx0 = mod(n + m0, 31) + 1;
        idx1 = mod(n + m1, 31) + 1;
        idxc0 = mod(n + n_id_2, 31) + 1;
        idxc1 = mod(n + n_id_2 + 3, 31) + 1;
        idxz0 = mod(n + mod(m0, 8), 31) + 1;
        
        s(2*n + 1) = s_bpsk(idx0) * c_bpsk(idxc0);
        s(2*n + 2) = s_bpsk(idx1) * c_bpsk(idxc1) * z_bpsk(idxz0);
    end
end

%% --- Helper function to generate Gold sequence ---
function seq = lte_gold_seq(c_init, len)
    x1 = zeros(len + 1600 + 31, 1);
    x1(1) = 1;
    
    x2 = zeros(len + 1600 + 31, 1);
    for b = 1:31
        x2(b) = bitand(bitshift(c_init, -(b-1)), 1);
    end
    
    for i = 1:(len + 1600)
        x1(i + 31) = mod(x1(i + 3) + x1(i), 2);
        x2(i + 31) = mod(x2(i + 3) + x2(i + 2) + x2(i + 1) + x2(i), 2);
    end
    
    seq = zeros(len, 1);
    for n = 1:len
        seq(n) = mod(x1(n + 1600) + x2(n + 1600), 2);
    end
end

%% --- Helper function to generate CRS sequence ---
function crs = generate_crs(pci, ns, l)
    N_cp = 1;
    c_init = 2^10 * (7 * (ns + 1) + l + 1) * (2 * pci + 1) + 2 * pci + N_cp;
    
    seq = lte_gold_seq(c_init, 440);
    
    crs = zeros(12, 1);
    for m_prime = 0:11
        m = m_prime + 104;
        re = (1.0 - 2.0 * seq(2*m + 1)) / sqrt(2);
        im = (1.0 - 2.0 * seq(2*m + 2)) / sqrt(2);
        crs(m_prime + 1) = re + 1i * im;
    end
end
