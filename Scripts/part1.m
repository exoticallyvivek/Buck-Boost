% =========================================================================
% Part 1: Open-Loop Buck Converter Averaged State-Space Model
% Tool: Standard GNU Octave / MATLAB (No toolboxes required)
% =========================================================================
clear; clc; close all;

% --- 1. Circuit Parameters ---
Vin     = 12.0;       % Input voltage [V]
Vtarget = 5.0;        % Target output voltage [V]
D       = Vtarget/Vin;% Fixed Duty Cycle (0.4167)
L       = 47e-6;      % Inductance [H] (47 uH)
C       = 100e-6;     % Capacitance [F] (100 uF)
RL      = 30e-3;      % Inductor DCR [Ohm] (30 mOhm)
RC      = 15e-3;      % Capacitor ESR [Ohm] (15 mOhm)

% --- 2. Continuous State-Space Matrices ---
% State vector: x = [iL; vC]
% Input vector: u = [Vin; iload]
A = [ -(RL + RC)/L ,  -1/L ;
         1/C        ,   0   ];

B = [  D/L  ,  RC/L ;
        0   , -1/C  ];

C_out = [ RC , 1 ];
D_out = [ 0  , -RC ];

% --- 3. Simulation Timeline & Step Disturbance ---
dt    = 1e-7;         % Numerical integration timestep [s] (0.1 us)
t_end = 6e-3;         % Total simulation time [s] (6 ms)
t     = 0:dt:t_end;
N     = length(t);

% Load current step profile: 1.0 A initially, steps to 1.5 A at t = 2.0 ms
i_load = ones(1, N) * 1.0;
step_idx = find(t >= 2e-3, 1);
i_load(step_idx:end) = 1.5;

% Pre-allocate memory
x     = zeros(2, N);
v_out = zeros(1, N);

% Initialize state vector to DC steady-state for Iload = 1.0 A
% Solving A * x_ss + B * u_ss = 0 => x_ss = -A \ (B * u_ss)
u_ss = [Vin; 1.0];
x(:, 1) = -A \ (B * u_ss);
v_out(1) = C_out * x(:, 1) + D_out * u_ss;

% --- 4. Forward Euler Numerical Integration Loop ---
for k = 1:N-1
    u_k = [Vin; i_load(k)];

    % dx/dt = A*x + B*u
    dxdt = A * x(:, k) + B * u_k;

    % State update: x[k+1] = x[k] + dxdt * dt
    x(:, k+1) = x(:, k) + dxdt * dt;

    % Calculate output voltage: v_out = vC + RC*(iL - i_load)
    u_k1 = [Vin; i_load(k+1)];
    v_out(k+1) = C_out * x(:, k+1) + D_out * u_k1;
end

iL = x(1, :);

% --- 5. Output Plots ---
figure('Name', 'Part 1 - Open-Loop Response', 'NumberTitle', 'off');

% Subplot 1: Output Voltage & Load Current (Dual Y-Axis)
subplot(2,1,1);
[ax, h1, h2] = plotyy(t*1e3, v_out, t*1e3, i_load);

% Style Left Y-Axis (Output Voltage)
set(h1, 'Color', 'b', 'LineWidth', 1.5);
ylabel(ax(1), 'Output Voltage v_{out} [V]', 'Color', 'b');
ylim(ax(1), [4.6, 5.3]);
set(ax(1), 'YColor', 'b');

% Style Right Y-Axis (Load Current)
set(h2, 'Color', 'r', 'LineStyle', '--', 'LineWidth', 1.5);
ylabel(ax(2), 'Load Current i_{load} [A]', 'Color', 'r');
ylim(ax(2), [0, 2.0]);
set(ax(2), 'YColor', 'r');

grid(ax(1), 'on');
xlabel('Time [ms]');
title('Open-Loop Step Response to Load-Current Disturbance (no controller)');
legend([h1, h2], 'Output Voltage v_{out} [V]', 'Load Current i_{load} [A]', 'Location', 'northeast');

% Subplot 2: Inductor Current Response vs Load Demand
subplot(2,1,2);
plot(t*1e3, iL, 'k-', 'LineWidth', 1.5); hold on;
plot(t*1e3, i_load, 'r--', 'LineWidth', 1.2);
grid on;
title('Inductor Current Response i_L(t) vs Load Demand');
xlabel('Time [ms]');
ylabel('Current [A]');
legend('Inductor Current i_L [A]', 'Load Current Demand i_{load} [A]', 'Location', 'northeast');

% Export figure
print('open_loop_step_response.png', '-dpng', '-r300');
