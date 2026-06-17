%% generate_mock_lte.m
% This MATLAB script simulates a standard-compliant 4-port LTE transmit diversity 
% (SFBC-FSTD) downlink air interface using MATLAB's official LTE Toolbox.
% 1. Configures a standard 1.4 MHz (6 PRB) cell with 4 Antenna Ports.
% 2. Generates standard SSS, PSS, CRS pilots, and PBCH symbols using LTE Toolbox.
% 3. Modulates to the time domain using lteOFDMModulate.
% 4. Applies a toggleable 4-channel independent multipath fading channel.
% 5. Saves the resulting interleaved float32 binary file for the Rust LTE Analyzer.

clear; clc;

%% 1. Configuration Switches
enable_multipath = false;     % Toggle multipath frequency-selective fading (true/false)
enable_noise     = false;     % Toggle minor AWGN noise floor (true/false)
pci              = 0;        % Physical Cell ID (PCI)

%% 2. Configure LTE Cell using LTE Toolbox
enb = struct;
enb.NDLRB = 6;               % 6 Resource Blocks (1.4 MHz bandwidth)
enb.CellRefP = 4;            % 4 Antenna Ports
enb.NCellID = pci;           % Physical Cell ID
enb.CP = 'Normal';           % Normal Cyclic Prefix
enb.NSubframe = 0;           % Subframe 0 (where PBCH, PSS, SSS are transmitted)

fprintf('Generating MATLAB LTE Toolbox baseband signal (Multipath: %s, PCI: %d)...\n', ...
    string(enable_multipath), pci);

%% 3. Construct 3D Resource Grid
% Grid dimensions: [N_subcarriers, N_symbols, N_ports] = [72, 14, 4]
subframe_grid = lteDLResourceGrid(enb);

% A. Generate SSS (Secondary Synchronization Signal)
sssSym = lteSSS(enb);
sssInd = lteSSSIndices(enb);
subframe_grid(sssInd) = sssSym;

% B. Generate PSS (Primary Synchronization Signal)
pssSym = ltePSS(enb);
pssInd = ltePSSIndices(enb);
subframe_grid(pssInd) = pssSym;

% C. Generate Cell-Specific Reference Signals (CRS Pilots for all 4 ports)
crsSym = lteCellRS(enb);
crsInd = lteCellRSIndices(enb);
subframe_grid(crsInd) = crsSym;

% D. Generate PBCH (Physical Broadcast Channel) modulated data
% Configure standard MIB
mib = struct;
mib.NDLRB = enb.NDLRB;                     % 6 Resource Blocks
mib.PHICHConfig.Duration = 'Normal';       % Normal PHICH duration
mib.PHICHConfig.Resource = 'OneSixth';     % 1/6 PHICH resource scale
mib.NFrame = 0;                            % SFN 0
mib.TxPort = enb.CellRefP;                 % 4 Tx ports

% Encode MIB payload to BCH bits (24 bits)
bchBits = lteMIB(enb, mib);

% Standard BCH encoder (includes CRC-16 attachment and 1/3 tail-biting convolutional coding)
% Output is 120 bits
bchCoded = lteBCH(enb, bchBits);

% Set transmission scheme before calling ltePBCH so it performs precoding internally
txscheme = 'TxDiversity';
enb.TxScheme = txscheme;
enb.NLayers = enb.CellRefP; % Explicitly specify number of layers to satisfy MEX interface

% Rate matching, Gold sequence scrambling, QPSK modulation, layer mapping, and precoding
% Output is a matrix of size [960, 4] representing the precoded symbols for all 4 subframes (40ms)
pbchPrecoded = ltePBCH(enb, bchCoded);

% Extract the first subframe's symbols (240 symbols per port, total 960 elements)
pbchPrecodedSubframe = pbchPrecoded(1:240, :);

pbchInd = ltePBCHIndices(enb);
subframe_grid(pbchInd) = pbchPrecodedSubframe;

%% 4. OFDM Modulation to Time Domain
% lteOFDMModulate performs IFFT, scaling, and Cyclic Prefix insertion.
% Output dimensions: [N_samples, N_ports] = [1920, 4]
[time_waveform, info] = lteOFDMModulate(enb, subframe_grid, 5);
Fs = info.SamplingRate;      % Standard 1.92 MHz sample rate

%% 5. Replicate to form 20ms Frame
tx0 = repmat(time_waveform(:, 1), 20, 1);
tx1 = repmat(time_waveform(:, 2), 20, 1);
tx2 = repmat(time_waveform(:, 3), 20, 1);
tx3 = repmat(time_waveform(:, 4), 20, 1);

%% 6. Channel Model (Multipath / Fading / AWGN)
if enable_multipath
    % Unique 3-tap impulse responses for Port 0, 1, 2, 3 (delays at 0, 2, 4 samples)
    h0_taps = [0.8; 0.0; 0.4*exp(1i*0.5); 0.0; 0.2*exp(-1i*1.2)];
    h1_taps = [0.7*exp(1i*1.5); 0.0; 0.5*exp(-1i*0.4); 0.0; 0.3*exp(1i*0.8)];
    h2_taps = [0.9*exp(-1i*0.9); 0.0; 0.3*exp(1i*1.2); 0.0; 0.1*exp(1i*0.2)];
    h3_taps = [0.6*exp(1i*0.2); 0.0; 0.6*exp(-1i*1.5); 0.0; 0.4*exp(-1i*0.6)];

    % Normalize channels to unit average power
    h0_taps = h0_taps / norm(h0_taps);
    h1_taps = h1_taps / norm(h1_taps);
    h2_taps = h2_taps / norm(h2_taps);
    h3_taps = h3_taps / norm(h3_taps);

    % Filter each port time-domain stream through its fading channel
    rx0 = filter(h0_taps, 1, tx0);
    rx1 = filter(h1_taps, 1, tx1);
    rx2 = filter(h2_taps, 1, tx2);
    rx3 = filter(h3_taps, 1, tx3);

    % Combine streams at the single receive antenna
    rx_signal = rx0 + rx1 + rx2 + rx3;
else
    % Flat AWGN channel: direct sum of the four port streams (identity channels, h = 1.0)
    rx_signal = tx0 + tx1 + tx2 + tx3;
end
target_snr_db = 20; % <--- CHANGE THIS TO 10, 5, OR 3 DEPENDING ON YOUR TEST
    
    % 1. Measure the actual empirical power of your generated signal
    P_signal = mean(abs(rx_signal).^2); 
    
    % 2. Convert target SNR from dB to linear scale
    snr_linear = 10^(target_snr_db / 10);
    
    % 3. Calculate total required noise power
    P_noise_required = P_signal / snr_linear;
    
    % 4. Calculate amplitude multiplier (accounting for complex noise variance of 2)
    noise_multiplier = sqrt(P_noise_required / 2);

% Add AWGN thermal noise floor
if enable_noise
    noise = (randn(length(rx_signal), 1) + 1i * randn(length(rx_signal), 1)) * noise_multiplier;
    rx_signal = rx_signal + noise;
end

%% 7. Interleave and Export as Float32 Binary
iq = zeros(2 * length(rx_signal), 1);
iq(1:2:end) = real(rx_signal);
iq(2:2:end) = imag(rx_signal);

filename = 'matlab_lte.bin';
fid = fopen(filename, 'wb');
fwrite(fid, iq, 'float32');
fclose(fid);

fprintf('[+] Successfully generated LTE baseband file using LTE Toolbox to "%s"\n', filename);
