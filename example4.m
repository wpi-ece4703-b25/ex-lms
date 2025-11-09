% Assignment 4: Real-World Noise Removal
% Remove 60Hz hum and harmonics from speech signal

clear all; close all; clc;

%% Generate synthetic speech-like signal 
Fs = 8000;  % Sampling frequency
duration = 3;  % seconds
t = 0:1/Fs:duration-1/Fs;
N_samples = length(t);

% Synthetic speech: sum of formants
speech = 0.5*sin(2*pi*700*t) .* (1 + 0.5*sin(2*pi*3*t)) + ...
         0.3*sin(2*pi*1200*t) .* (1 + 0.5*sin(2*pi*5*t)) + ...
         0.2*sin(2*pi*2500*t) .* (1 + 0.3*sin(2*pi*7*t));

% Add slow amplitude modulation
speech = speech .* (0.7 + 0.3*sin(2*pi*2*t));

% Normalize
speech = speech / max(abs(speech)) * 0.8;

%% Create interference: 60Hz hum with harmonics
f_hum = 60;  % 60 Hz power line frequency
interference_direct = 0.3*sin(2*pi*f_hum*t) + ...        % Fundamental
                      0.15*sin(2*pi*2*f_hum*t) + ...     % 2nd harmonic
                      0.08*sin(2*pi*3*f_hum*t);          % 3rd harmonic

% Pass interference through random channel to make it realistic
% (simulates unknown acoustic/electrical path)
h_channel = [1, 0.5, 0.3, 0.1];  % Simple channel impulse response
interference = filter(h_channel, 1, interference_direct);

% Create corrupted signal
noisy_speech = speech + interference;

%% LMS Adaptive Noise Canceller
fprintf('=== LMS Adaptive Noise Cancellation ===\n');

N_taps = 32;  % Filter length
beta = 0.01;  % Step size

w = zeros(N_taps, 1);
ref_buffer = zeros(N_taps, 1);  % Buffer for reference (interference)

output = zeros(1, N_samples);
error = zeros(1, N_samples);
w_history = zeros(N_taps, N_samples);

for n = 1:N_samples
    % Update reference buffer with direct interference
    ref_buffer = [interference_direct(n); ref_buffer(1:end-1)];
    
    % Adaptive filter output (estimate of interference)
    y = w' * ref_buffer;
    
    % Error signal = noisy speech - estimated interference
    % This is our cleaned speech!
    e = noisy_speech(n) - y;
    error(n) = e;
    
    % Update weights
    w = w + beta * e * ref_buffer;
    
    % Store
    output(n) = e;
    w_history(:, n) = w;
end

%% Compute SNR improvements
signal_power = mean(speech.^2);
noise_power_before = mean((noisy_speech - speech).^2);
noise_power_after = mean((output - speech).^2);

SNR_before = 10*log10(signal_power / noise_power_before);
SNR_after = 10*log10(signal_power / noise_power_after);
SNR_improvement = SNR_after - SNR_before;

fprintf('SNR before cancellation: %.2f dB\n', SNR_before);
fprintf('SNR after cancellation: %.2f dB\n', SNR_after);
fprintf('SNR improvement: %.2f dB\n', SNR_improvement);

%% Visualization
figure('Position', [100 100 1400 1000]);

% Time domain signals
subplot(4,2,1);
plot(t, speech, 'b-', 'LineWidth', 1);
xlabel('Time (s)'); ylabel('Amplitude');
title('Original Clean Speech');
grid on; xlim([0 0.5]);

subplot(4,2,2);
plot(t, noisy_speech, 'r-', 'LineWidth', 1);
xlabel('Time (s)'); ylabel('Amplitude');
title('Noisy Speech (with 60Hz hum)');
grid on; xlim([0 0.5]);

subplot(4,2,3);
plot(t, output, 'g-', 'LineWidth', 1);
xlabel('Time (s)'); ylabel('Amplitude');
title('Cleaned Speech (LMS output)');
grid on; xlim([0 0.5]);

subplot(4,2,4);
plot(t, speech, 'b-', 'LineWidth', 1);
hold on;
plot(t, output, 'g--', 'LineWidth', 1);
xlabel('Time (s)'); ylabel('Amplitude');
title('Original vs Cleaned (overlay)');
legend('Original', 'Cleaned');
grid on; xlim([0 0.5]);

% Frequency domain
subplot(4,2,5);
[Pxx_speech, f] = pwelch(speech, hanning(512), 256, 512, Fs);
plot(f, 10*log10(Pxx_speech), 'b-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Spectrum: Original Speech');
grid on; xlim([0 1000]);

subplot(4,2,6);
[Pxx_noisy, f] = pwelch(noisy_speech, hanning(512), 256, 512, Fs);
plot(f, 10*log10(Pxx_noisy), 'r-', 'LineWidth', 1.5);
hold on;
plot([60 60], ylim, 'k--', 'LineWidth', 1);
plot([120 120], ylim, 'k--', 'LineWidth', 1);
plot([180 180], ylim, 'k--', 'LineWidth', 1);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Spectrum: Noisy Speech (note 60Hz peaks)');
grid on; xlim([0 1000]);

subplot(4,2,7);
[Pxx_output, f] = pwelch(output, hanning(512), 256, 512, Fs);
plot(f, 10*log10(Pxx_output), 'g-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Spectrum: Cleaned Speech');
grid on; xlim([0 1000]);

subplot(4,2,8);
plot(f, 10*log10(Pxx_speech), 'b-', 'LineWidth', 1.5);
hold on;
plot(f, 10*log10(Pxx_noisy), 'r-', 'LineWidth', 1);
plot(f, 10*log10(Pxx_output), 'g-', 'LineWidth', 1.5);
xlabel('Frequency (Hz)'); ylabel('Power (dB)');
title('Spectrum Comparison');
legend('Original', 'Noisy', 'Cleaned');
grid on; xlim([0 1000]);

% Filter coefficient evolution
figure('Position', [100 100 800 400]);
imagesc(t, 0:N_taps-1, w_history);
colorbar;
xlabel('Time (s)'); ylabel('Filter Tap Index');
title('Evolution of Adaptive Filter Coefficients');
