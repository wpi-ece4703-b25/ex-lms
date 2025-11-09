% LMS Parameter Exploration
% Investigate effects of beta (step size) and N (number of taps)

clear all; close all; clc;

%% Part 1: Effect of Step Size (Beta)
fprintf('=== Part 1: Effect of Step Size (Beta) ===\n');

N_samples = 300;
t = 0:N_samples-1;
x = sin(2*pi*t/8);  % Input signal
d = 2*cos(2*pi*t/8);  % Desired output (90 degree phase shift, 2x amplitude)

N_taps = 21;
beta_values = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.3];

figure('Position', [100 100 1200 800]);

for idx = 1:length(beta_values)
    beta = beta_values(idx);
    
    % Initialize filter
    w = zeros(N_taps, 1);
    x_buffer = zeros(N_taps, 1);
    
    e_history = zeros(1, N_samples);
    y_history = zeros(1, N_samples);
    
    for n = 1:N_samples
        % Update input buffer
        x_buffer = [x(n); x_buffer(1:end-1)];
        
        % Compute output
        y = w' * x_buffer;
        y_history(n) = y;
        
        % Compute error
        e = d(n) - y;
        e_history(n) = e;
        
        % Update weights
        w = w + beta * e * x_buffer;
    end
    
    % Plot error convergence
    subplot(3, 2, idx);
    plot(t, abs(e_history), 'b-', 'LineWidth', 1.5);
    xlabel('Sample Index'); ylabel('|Error|');
    title(sprintf('\\beta = %.4f', beta));
    grid on;
    
    % Check for divergence
    if max(abs(e_history)) > 10
        text(N_samples/2, max(abs(e_history))/2, 'DIVERGED!', ...
             'FontSize', 14, 'Color', 'r', 'FontWeight', 'bold');
    end
    
    fprintf('Beta = %.4f: Final |error| = %.6f\n', beta, abs(e_history(end)));
end

sgtitle('Effect of Step Size (Beta) on Convergence');

%% Part 2: Effect of Number of Taps
fprintf('\n=== Part 2: Effect of Number of Taps ===\n');

beta = 0.01;
N_taps_values = [5, 11, 21, 41, 81];

figure('Position', [100 100 1200 400]);

subplot(1,2,1);
hold on;
colors = lines(length(N_taps_values));

for idx = 1:length(N_taps_values)
    N_taps = N_taps_values(idx);
    
    % Initialize filter
    w = zeros(N_taps, 1);
    x_buffer = zeros(N_taps, 1);
    
    e_squared_history = zeros(1, N_samples);
    
    for n = 1:N_samples
        % Update input buffer
        x_buffer = [x(n); x_buffer(1:end-1)];
        
        % Compute output
        y = w' * x_buffer;
        
        % Compute error
        e = d(n) - y;
        e_squared_history(n) = e^2;
        
        % Update weights
        w = w + beta * e * x_buffer;
    end
    
    % Plot convergence
    plot(t, 10*log10(e_squared_history + eps), 'Color', colors(idx,:), 'LineWidth', 1.5);
    
    fprintf('N = %d taps: Final MSE = %.6f dB\n', N_taps, 10*log10(e_squared_history(end) + eps));
end

xlabel('Sample Index'); ylabel('MSE (dB)');
title('Convergence Speed vs. Number of Taps');
legend(arrayfun(@(x) sprintf('%d taps', x), N_taps_values, 'UniformOutput', false));
grid on; hold off;
