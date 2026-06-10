% Set up full_input (pad with zeros after descrambled LLRs)
full_input = zeros(1920, 1);
% We use the raw LLRs from your earlier printout
llr_test = [1 -1 1 1 -1 1 -1 1 -1 -1 1 -1 -1 -1 1 1 -1 1 1 1]; % first 20 raw LLRs
% Descramble them using PCI=0 (since PCI=0, scram_seq(1:10) is 0 0 0 0 0 0 1 0 0 0)
scram_seq = lte_prbs_gen(0, 1920);
descrambled_llr = zeros(1, 480);
% Let's just put some dummy non-zero values for the rest of the 480 bits to see the pattern
descrambled_llr(1:20) = llr_test(1:20) .* (1 - 2 * scram_seq(1:20));
full_input(1:480) = descrambled_llr;

rm_output_ref = lteRateRecoverConvolutional(full_input, 120).';
rm_output_custom = srsran_rm_conv_rx(full_input, 1920, 120);

disp('Ref first 20:');
disp(rm_output_ref(1:20));
disp('Custom first 20:');
disp(rm_output_custom(1:20));
