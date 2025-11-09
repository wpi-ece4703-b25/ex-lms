% Assignment 3: System Identification
% Create unknown FIR/IIR systems and identify them using LMS

clear all; close all; clc;

%% Part 1: Identify an Unknown FIR System

fprintf('=== Part 1: FIR System Identification ===\n');

% Define the "unknown" FIR system (5 taps)
h_unknown = [0.2, 0.5, 0.8, 0.5, 0.2];  % Symmetric filter
h_unknown = h_unknown / sum(h_unknown);  % Normalize

% Generate white noise input
N_samples = 2000;
rng(42);  % For reproducibility
x = randn(1, N_samples) * 0.5;  % White noise input

% Generate desired signal (output of unknown system)
d = filter(h_unknown, 1, x);

% Add small measurement noise
d = d + 0.01 * randn(1, N_samples);

% LMS Adaptive Filter
N_taps = 10;  % Use more taps than unknown system
beta = 0.01;
w = zeros(N_taps, 1);
x_buffer = zeros(N_taps, 1);

e_history = zeros(1, N_samples);
w_history = zeros(N_taps, N_samples);

for n = 1:N_samples
    % Update input buffer
    x_buffer = [x(n); x_buffer(1:end-1)];
    
    % Compute output
    y = w' * x_buffer;
    
    % Compute error
    e = d(n) - y;
    e_history(n) = e;
    
    % Update weights
    w = w + beta * e * x_buffer;
    
    % Store weights
    w_history(:, n) = w;
end

% Plot results
figure('Position', [100 100 1400 900]);

subplot(3,2,1);
plot(10*log10(e_history.^2 + eps), 'b-', 'LineWidth', 1.5);
xlabel('Sample Index'); ylabel('MSE (dB)');
title('Learning Curve (FIR Identification)');
grid on;

subplot(3,2,2);
stem(0:length(h_unknown)-1, h_unknown, 'r-o', 'LineWidth', 2, 'MarkerSize', 8);
hold on;
stem(0:N_taps-1, w, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('Tap Index'); ylabel('Coefficient Value');
title('True vs Identified Coefficients');
legend('True System', 'Identified System');
grid on;

% Compare frequency responses
[H_true, f_true] = freqz(h_unknown, 1, 512, 'whole');
[H_ident, f_ident] = freqz(w, 1, 512, 'whole');

subplot(3,2,3);
plot(f_true/(2*pi), 20*log10(abs(H_true)), 'r-', 'LineWidth', 2);
hold on;
plot(f_ident/(2*pi), 20*log10(abs(H_ident)), 'b--', 'LineWidth', 1.5);
xlabel('Normalized Frequency'); ylabel('Magnitude (dB)');
title('Frequency Response Comparison');
legend('True System', 'Identified System');
grid on;

fprintf('FIR System Identification Error: %.6f\n', norm(w(1:5) - h_unknown') / norm(h_unknown));

%% Part 2: Try to Identify an IIR System with FIR Filter

fprintf('\n=== Part 2: IIR System Identification (with FIR) ===\n');

% Define unknown IIR system (first-order lowpass)
a_iir = [1, -0.9];  % Denominator (poles)
b_iir = [0.05, 0.05];  % Numerator (zeros)

% Generate input and output
x_iir = randn(1, N_samples) * 0.5;
d_iir = filter(b_iir, a_iir, x_iir);
d_iir = d_iir + 0.01 * randn(1, N_samples);

% LMS with FIR filter
N_taps_iir = 10;  % Need more taps to approximate IIR
beta_iir = 0.01;
w_iir = zeros(N_taps_iir, 1);
x_buffer_iir = zeros(N_taps_iir, 1);

e_history_iir = zeros(1, N_samples);

for n = 1:N_samples
    x_buffer_iir = [x_iir(n); x_buffer_iir(1:end-1)];
    y = w_iir' * x_buffer_iir;
    e = d_iir(n) - y;
    e_history_iir(n) = e;
    w_iir = w_iir + beta_iir * e * x_buffer_iir;
end

subplot(3,2,4);
plot(10*log10(e_history_iir.^2 + eps), 'b-', 'LineWidth', 1.5);
xlabel('Sample Index'); ylabel('MSE (dB)');
title('Learning Curve (IIR→FIR Identification)');
grid on;

subplot(3,2,5);
stem(0:N_taps_iir-1, w_iir, 'b-s', 'LineWidth', 1.5, 'MarkerSize', 6);
xlabel('Tap Index'); ylabel('Coefficient Value');
title('FIR Approximation of IIR System');
grid on;

% True IIR impulse response (first 30 samples)
[h_iir_true, ~] = impz(b_iir, a_iir, N_taps_iir);

subplot(3,2,6);
[H_iir_true, f] = freqz(b_iir, a_iir, 512, 'whole');
[H_iir_ident, ~] = freqz(w_iir, 1, 512, 'whole');
plot(f/(2*pi), 20*log10(abs(H_iir_true)), 'r-', 'LineWidth', 2);
hold on;
plot(f/(2*pi), 20*log10(abs(H_iir_ident)), 'b--', 'LineWidth', 1.5);
xlabel('Normalized Frequency'); ylabel('Magnitude (dB)');
title('IIR vs FIR Approximation - Frequency Response');
legend('True IIR System', 'FIR Approximation');
grid on;

fprintf('IIR→FIR Approximation Error (first 30 samples): %.6f\n', ...
        norm(w_iir - h_iir_true) / norm(h_iir_true));
