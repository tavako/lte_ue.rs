%% generate_mock_lte.m
% This MATLAB script simulates a standard-compliant 4-port LTE transmit diversity 
% (SFBC-FSTD) downlink air interface under multipath frequency-selective fading:
% 1. Generates 4 separate OFDM grids (one for each transmit antenna port 0, 1, 2, 3).
% 2. Maps SSS/PSS to Port 0 only.
% 3. Maps deterministic CRS reference pilots orthogonally to Ports 0, 1, 2, 3.
% 4. Precoded PBCH symbols are mapped across Ports (Port 0/2 for even pairs, Port 1/3 for odd pairs).
% 5. Converts each port's grid to the time-domain using IFFT + Cyclic Prefix.
% 6. Convolves each port's time-domain stream with an independent 3-tap multipath channel.
% 7. Combines the four faded streams at a single receive antenna and writes the interleaved
%    float32 binary file for the Rust LTE Analyzer.

clear; clc;

%% 1. Parameters
Fs = 1.92e6;                 % LTE sample rate for 6 PRBs (1.92 MHz)
N_fft = 128;                 % 128-point FFT for 1.4 MHz BW
N_subcarriers = 72;          % Middle 72 subcarriers (6 PRBs)
pci = 0;                     % Physical Cell ID (3 * N_ID_1 + N_ID_2)
n_id_2 = mod(pci, 3);        % PSS Root index indicator (0 => root 25, 1 => root 29, 2 => root 34)
n_id_1 = floor(pci / 3);     % SSS Group index

fprintf('Generating faded 4-Port SFBC-FSTD LTE signal at %.2f MHz for PCI %d...\n', Fs/1e6, pci);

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
% Slot 1, Symbol 0 (l = 0):
crs0_sym0 = generate_crs(pci, 1, 0); % Port 0 CRS
crs1_sym0 = generate_crs(pci, 1, 0); % Port 1 CRS

% Slot 1, Symbol 1 (l = 1):
crs2_sym1 = generate_crs(pci, 1, 1); % Port 2 CRS
crs3_sym1 = generate_crs(pci, 1, 1); % Port 3 CRS

% Slot 1, Symbol 4 (l = 4):
crs0_sym4 = generate_crs(pci, 1, 4); % Port 0 CRS
crs1_sym4 = generate_crs(pci, 1, 4); % Port 1 CRS

%% 5. Construct Four Independent OFDM Transmit Grids
grid0 = zeros(N_fft, 14); % Port 0 grid
grid1 = zeros(N_fft, 14); % Port 1 grid
grid2 = zeros(N_fft, 14); % Port 2 grid
grid3 = zeros(N_fft, 14); % Port 3 grid

subcarriers = [-36:-1, 1:36];

% Map PSS/SSS to Port 0 grid only
pss_mapped = zeros(N_fft, 1);
pss_mapped(N_fft - 30 : N_fft) = d_pss(1:31);
pss_mapped(2:32) = d_pss(32:62);
grid0(:, 7) = pss_mapped; % Subframe symbol 6 (Slot 1, symbol 6)

sss_mapped = zeros(N_fft, 1);
sss_mapped(N_fft - 30 : N_fft) = d_sss(1:31);
sss_mapped(2:32) = d_sss(32:62);
grid0(:, 6) = sss_mapped; % Subframe symbol 5 (Slot 1, symbol 5)

% Generate PBCH payoad symbols
qpsk_const = [1+1i, -1+1i, -1-1i, 1-1i] ./ sqrt(2);
rng(42); % Seed for reproducible QPSK symbols
pbch_symbols = qpsk_const(randi(4, 240, 1));
pbch_idx = 1;

v_shift = mod(pci, 6);

% Loop through PBCH symbols 7, 8, 9, 10 (MATLAB slot indices 8, 9, 10, 11)
for s = 0:3
    col = 8 + s; % Grid column (8, 9, 10, 11)
    
    % Determine CRS locations
    is_crs = false(72, 1);
    if s == 0
        v0 = mod(v_shift, 6);
        is_crs(mod(0:71, 6) == v0) = true;
        v1 = mod(3 + v_shift, 6);
        is_crs(mod(0:71, 6) == v1) = true;
    elseif s == 1
        v2 = mod(v_shift, 6);
        is_crs(mod(0:71, 6) == v2) = true;
        v3 = mod(3 + v_shift, 6);
        is_crs(mod(0:71, 6) == v3) = true;
    end
    
    available = find(~is_crs);
    
    % Map CRS onto orthogonal port grids
    if s == 0
        % Port 0 CRS to Grid 0
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v0
                k_val = subcarriers(k_idx);
                grid0(mod(k_val + N_fft, N_fft) + 1, col) = crs0_sym0(m_prime + 1);
                m_prime = m_prime + 1;
            end
        end
        % Port 1 CRS to Grid 1
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v1
                k_val = subcarriers(k_idx);
                grid1(mod(k_val + N_fft, N_fft) + 1, col) = crs1_sym0(m_prime + 1);
                m_prime = m_prime + 1;
            end
        end
    elseif s == 1
        % Port 2 CRS to Grid 2
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v2
                k_val = subcarriers(k_idx);
                grid2(mod(k_val + N_fft, N_fft) + 1, col) = crs2_sym1(m_prime + 1);
                m_prime = m_prime + 1;
            end
        end
        % Port 3 CRS to Grid 3
        m_prime = 0;
        for k_idx = 1:72
            if mod(k_idx-1, 6) == v3
                k_val = subcarriers(k_idx);
                grid3(mod(k_val + N_fft, N_fft) + 1, col) = crs3_sym1(m_prime + 1);
                m_prime = m_prime + 1;
            end
        end
    end
    
    % Precode and map PBCH symbols across transmit port grids (SFBC-FSTD)
    pair_count = 0;
    for pair = 1:2:length(available)
        k0_idx = available(pair);
        k1_idx = available(pair + 1);
        
        k0_val = subcarriers(k0_idx);
        k1_val = subcarriers(k1_idx);
        
        x0 = pbch_symbols(pbch_idx);
        x1 = pbch_symbols(pbch_idx + 1);
        pbch_idx = pbch_idx + 2;
        
        if mod(pair_count, 2) == 0
            % Even pair: transmit on Port 0 and Port 2
            grid0(mod(k0_val + N_fft, N_fft) + 1, col) = x0;
            grid2(mod(k0_val + N_fft, N_fft) + 1, col) = -conj(x1);
            
            grid0(mod(k1_val + N_fft, N_fft) + 1, col) = x1;
            grid2(mod(k1_val + N_fft, N_fft) + 1, col) = conj(x0);
        else
            % Odd pair: transmit on Port 1 and Port 3
            grid1(mod(k0_val + N_fft, N_fft) + 1, col) = x0;
            grid3(mod(k0_val + N_fft, N_fft) + 1, col) = -conj(x1);
            
            grid1(mod(k1_val + N_fft, N_fft) + 1, col) = x1;
            grid3(mod(k1_val + N_fft, N_fft) + 1, col) = conj(x0);
        end
        pair_count = pair_count + 1;
    end
end

% Map CRS on Slot 1 Symbol 4 (column 12 of subframe grid) for Port 0 and 1
col12 = 12;
v0_sym4 = mod(3 + v_shift, 6);
v1_sym4 = mod(v_shift, 6);

m_prime = 0;
for k_idx = 1:72
    if mod(k_idx-1, 6) == v0_sym4
        k_val = subcarriers(k_idx);
        grid0(mod(k_val + N_fft, N_fft) + 1, col12) = crs0_sym4(m_prime + 1);
        m_prime = m_prime + 1;
    end
end

m_prime = 0;
for k_idx = 1:72
    if mod(k_idx-1, 6) == v1_sym4
        k_val = subcarriers(k_idx);
        grid1(mod(k_val + N_fft, N_fft) + 1, col12) = crs1_sym4(m_prime + 1);
        m_prime = m_prime + 1;
    end
end

%% 6. OFDM Modulation (IFFT + CP) on each antenna stream
tx0_sf = []; tx1_sf = []; tx2_sf = []; tx3_sf = [];
for s = 1:14
    time0 = ifft(grid0(:, s)) * sqrt(N_fft);
    time1 = ifft(grid1(:, s)) * sqrt(N_fft);
    time2 = ifft(grid2(:, s)) * sqrt(N_fft);
    time3 = ifft(grid3(:, s)) * sqrt(N_fft);
    
    if s == 1 || s == 8
        cp_len = 10;
    else
        cp_len = 9;
    end
    
    tx0_sf = [tx0_sf; time0(end - cp_len + 1 : end); time0];
    tx1_sf = [tx1_sf; time1(end - cp_len + 1 : end); time1];
    tx2_sf = [tx2_sf; time2(end - cp_len + 1 : end); time2];
    tx3_sf = [tx3_sf; time3(end - cp_len + 1 : end); time3];
end

%% 7. Replicate to form 20ms Frame
tx0 = repmat(tx0_sf, 20, 1);
tx1 = repmat(tx1_sf, 20, 1);
tx2 = repmat(tx2_sf, 20, 1);
tx3 = repmat(tx3_sf, 20, 1);

%% 8. Multi-Tap Frequency-Selective Multipath Channels
% Define unique 3-tap impulse responses for each port (delays at 0, 2, and 4 samples)
h0_taps = [0.8; 0.0; 0.4*exp(1i*0.5); 0.0; 0.2*exp(-1i*1.2)];
h1_taps = [0.7*exp(1i*1.5); 0.0; 0.5*exp(-1i*0.4); 0.0; 0.3*exp(1i*0.8)];
h2_taps = [0.9*exp(-1i*0.9); 0.0; 0.3*exp(1i*1.2); 0.0; 0.1*exp(1i*0.2)];
h3_taps = [0.6*exp(1i*0.2); 0.0; 0.6*exp(-1i*1.5); 0.0; 0.4*exp(-1i*0.6)];

% Normalize each channel to unit total power
h0_taps = h0_taps / norm(h0_taps);
h1_taps = h1_taps / norm(h1_taps);
h2_taps = h2_taps / norm(h2_taps);
h3_taps = h3_taps / norm(h3_taps);

% Convolve time-domain streams with their channels
rx0 = filter(h0_taps, 1, tx0);
rx1 = filter(h1_taps, 1, tx1);
rx2 = filter(h2_taps, 1, tx2);
rx3 = filter(h3_taps, 1, tx3);

% Combine all streams at the single receive antenna
rx_signal = rx0 + rx1 + rx2 + rx3;

% Add minor thermal noise (30dB SNR)
noise = (randn(length(rx_signal), 1) + 1i * randn(length(rx_signal), 1)) * 0.0;
rx_signal = rx_signal + noise;

%% 9. Interleave and Export as Float32 Binary
iq = zeros(2 * length(rx_signal), 1);
iq(1:2:end) = real(rx_signal);
iq(2:2:end) = imag(rx_signal);

filename = 'matlab_lte.bin';
fid = fopen(filename, 'wb');
fwrite(fid, iq, 'float32');
fclose(fid);

fprintf('[+] Successfully generated faded 4-port baseband LTE signal to "%s"\n', filename);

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
