% Visualizing the Error Surface for 2-tap LMS Filter
% This demonstrates why gradient descent works

clear all; close all; clc;

% Generate input signal (sine wave) and desired output (cosine wave)
N_samples = 500;
t = 0:N_samples-1;
x = sin(2*pi*t/8);  % Input signal
d = 2*cos(2*pi*t/8);  % Desired output

% Create meshgrid for two filter coefficients
w0_range = linspace(-3, 2, 50);
w1_range = linspace(-3, 2, 50);
[W0, W1] = meshgrid(w0_range, w1_range);

% Calculate mean squared error for each coefficient pair
MSE = zeros(size(W0));
for i = 1:length(w0_range)
    for j = 1:length(w1_range)
        w = [W0(j,i); W1(j,i)];
        
        % Compute filter output for all samples
        error_sum = 0;
        for n = 2:N_samples
            % Filter output: y[n] = w0*x[n] + w1*x[n-1]
            y = w(1)*x(n) + w(2)*x(n-1);
            e = d(n) - y;
            error_sum = error_sum + e^2;
        end
        MSE(j,i) = error_sum / N_samples;
    end
end

% Now run LMS algorithm and track convergence path
beta = 0.02;  % Step size
N_taps = 2;
w = zeros(N_taps, 1);  % Initialize weights
w_history = zeros(N_taps, N_samples);

x_buffer = zeros(N_taps, 1);

for n = 1:N_samples
    % Update input buffer
    x_buffer = [x(n); x_buffer(1:end-1)];
    
    % Compute output
    y = w' * x_buffer;
    
    % Compute error
    e = d(n) - y;
    
    % Update weights (LMS algorithm)
    w = w + beta * e * x_buffer;
    
    % Store weight history
    w_history(:, n) = w;
end

% Create visualization
figure('Position', [100 100 1200 500]);

% 3D Surface plot
subplot(1,2,1);
surf(W0, W1, MSE, 'EdgeColor', 'none', 'FaceAlpha', 0.8);
hold on;
% Plot convergence path
plot3(w_history(1,:), w_history(2,:), ...
      interp2(W0, W1, MSE, w_history(1,:), w_history(2,:)), ...
      'r-', 'LineWidth', 2);
plot3(w_history(1,1), w_history(2,1), ...
      interp2(W0, W1, MSE, w_history(1,1), w_history(2,1)), ...
      'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g');
plot3(w_history(1,end), w_history(2,end), ...
      interp2(W0, W1, MSE, w_history(1,end), w_history(2,end)), ...
      'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');
xlabel('w_0'); ylabel('w_1'); zlabel('Mean Squared Error');
title('3D Error Surface with LMS Convergence Path');
colorbar; view(-30, 30);
legend('Error Surface', 'LMS Path', 'Start', 'End', 'Location', 'best');

% Contour plot with convergence path
subplot(1,2,2);
contourf(W0, W1, MSE, 20);
hold on;
plot(w_history(1,:), w_history(2,:), 'r-', 'LineWidth', 2);
plot(w_history(1,1), w_history(2,1), 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'g');
plot(w_history(1,end), w_history(2,end), 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'r');
xlabel('w_0'); ylabel('w_1');
title('Contour Plot of Error Surface');
colorbar;
legend('', 'LMS Path', 'Start', 'End', 'Location', 'best');
grid on;

% Display final weights
fprintf('Final weights: w0 = %.4f, w1 = %.4f\n', w(1), w(2));
fprintf('Number of iterations: %d\n', N_samples);
