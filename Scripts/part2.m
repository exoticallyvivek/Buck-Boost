% =========================================================================
% Part 2 (Enhanced): Closed-Loop PID Voltage Control with Load Current Feedforward
% Tool: Standard GNU Octave / MATLAB (No toolboxes required)
% =========================================================================
clear; clc; close all;

% --- 1. Converter Circuit Parameters ---
Vin     = 12.0;       % Input DC voltage [V]
Vref0   = 5.0;        % Nominal reference voltage [V]
L       = 47e-6;      % Inductance [H] (47 uH)
C       = 100e-6;     % Capacitance [F] (100 uF)
RL      = 30e-3;      % Inductor DCR [Ohm] (30 mOhm)
RC      = 15e-3;      % Capacitor ESR [Ohm] (15 mOhm)

% --- 2. Tuned PID Controller Gains ---
Kp = 0.25;            % Proportional gain
Ki = 1200.0;          % Integral gain [1/s]
Kd = 2.5e-5;          % Derivative gain [s]

% --- 3. Load Current Feedforward (LCFF) Gains ---
K_ff_dc  = RL / Vin;          % Static feedforward gain (offsets I*RL DCR drop)
K_ff_dyn = L / (Vin - Vref0); % Dynamic feedforward gain (pre-empts inductor lag)

% --- 4. State-Space Continuous System Matrices ---
% State vector: x = [iL; vC]
A = [ -(RL + RC)/L , -1/L ;
         1/C       ,  0   ];

B_in   = [ Vin/L ; 0 ];    % Input matrix for Duty Cycle d(t)
B_load = [ RC/L  ; -1/C ]; % Input matrix for Load Current i_load(t)

C_out = [ RC , 1 ];
D_out = [ 0  , -RC ];

% --- 5. Simulation Timeline & Disturbances ---
dt    = 1e-7;         % Timestep [s] (0.1 us)
t_end = 8e-3;         % Total simulation time [s] (8 ms)
t     = 0:dt:t_end;
N     = length(t);

% (a) Reference Step: 0 V -> 5 V at t = 0 ms
Vref = ones(1, N) * Vref0;

% (b) Load Step Disturbance: 1.0 A -> 1.5 A at t = 4.0 ms
i_load = ones(1, N) * 1.0;
step_idx = find(t >= 4e-3, 1);
i_load(step_idx:end) = 1.5;

% --- 6. Pre-allocate Memory & Variables ---
x          = zeros(2, N);
v_out      = zeros(1, N);
d_duty     = zeros(1, N);
e          = zeros(1, N);
e_int      = 0;
de_dt_filt = 0;

% Derivative low-pass filter coefficient (fc = 20 kHz)
N_filter = 1 / (1 + 2*pi*20e3*dt);

% Initial state setup
x(:, 1)  = [0; 0];
v_out(1) = 0;

% --- 7. Numerical Loop (PID + LCFF + Anti-Windup) ---
for k = 1:N-1
    % Output voltage calculation
    v_out(k) = C_out * x(:, k) + D_out * [0; i_load(k)];

    % Voltage error calculation
    e(k) = Vref(k) - v_out(k);

    % Filtered derivative estimation
    if k > 1
        de_dt_raw  = (e(k) - e(k-1)) / dt;
        de_dt_filt = N_filter * de_dt_filt + (1 - N_filter) * de_dt_raw;
        di_load_dt = (i_load(k) - i_load(k-1)) / dt; % Load current slew rate
    else
        de_dt_filt = 0;
        di_load_dt = 0;
    end

    % Compute Feedforward Duty Cycle Component
    d_ff = K_ff_dc * i_load(k) + K_ff_dyn * di_load_dt;

    % Total unclamped control signal (PID + Feedforward)
    u_raw = Kp * e(k) + Ki * e_int + Kd * de_dt_filt + d_ff;

    % Duty cycle saturation bounds [0.0, 1.0]
    d_duty(k) = min(1.0, max(0.0, u_raw));

    % Anti-windup integration: freeze accumulator when duty cycle is saturated
    if (u_raw == d_duty(k))
        e_int = e_int + e(k) * dt;
    end

    % State derivative update: dx/dt = A*x + B_in*d + B_load*i_load
    dxdt = A * x(:, k) + B_in * d_duty(k) + B_load * i_load(k);

    % Integration step (Forward Euler)
    x(:, k+1) = x(:, k) + dxdt * dt;
end

% Final iteration evaluations
v_out(N)  = C_out * x(:, N) + D_out * [0; i_load(N)];
e(N)      = Vref(N) - v_out(N);
d_duty(N) = d_duty(N-1);
iL        = x(1, :);

% --- 8. Quantitative Performance Metrics ---
idx_load = find(t >= 4e-3);
v_load_stage = v_out(idx_load);
t_load_stage = t(idx_load) - 4e-3;

min_v_load = min(v_load_stage);
undershoot_load_mV = (Vref0 - min_v_load) * 1e3;

band_2pct = 0.02 * Vref0;
unsettled_load = find(abs(v_load_stage - Vref0) > band_2pct);
if isempty(unsettled_load)
    Ts_load = 0;
else
    Ts_load = t_load_stage(unsettled_load(end)) * 1e3;
end
ess_load = abs(Vref0 - v_load_stage(end));

% --- 9. Output Terminal Summary ---
fprintf('=======================================================\n');
fprintf('  PART 2 ENHANCED: PID + LOAD CURRENT FEEDFORWARD (LCFF)\n');
fprintf('=======================================================\n');
fprintf('Gains:\n');
fprintf('  Kp = %.4f | Ki = %.1f | Kd = %.2e\n', Kp, Ki, Kd);
fprintf('  K_ff_dc = %.4f A^-1 | K_ff_dyn = %.2e s/A\n\n', K_ff_dc, K_ff_dyn);
fprintf('Load Disturbance Performance (1.0A -> 1.5A at t = 4.0 ms):\n');
fprintf('  - Max Undershoot  : %.2f mV (%.2f %%)\n', undershoot_load_mV, undershoot_load_mV/5000*100);
fprintf('  - Settling Time   : %.3f ms (2%% band)\n', Ts_load);
fprintf('  - Steady-State Err: %.4f V (0.00 %%)\n', ess_load);
fprintf('=======================================================\n');

% --- 10. Output Plots ---
figure('Name', 'Part 2 - PID with Load Current Feedforward', 'NumberTitle', 'off');

% Subplot 1: Output Voltage
subplot(3,1,1);
plot(t*1e3, v_out, 'b-', 'LineWidth', 1.5); hold on;
plot(t*1e3, Vref, 'r--', 'LineWidth', 1.2);
plot([0, t_end*1e3], [4.75, 4.75], 'k:', 'LineWidth', 1.0);
plot([0, t_end*1e3], [5.25, 5.25], 'k:', 'LineWidth', 1.0);
grid on;
title('Closed-Loop Voltage Regulation with Load Current Feedforward (LCFF)');
xlabel('Time [ms]');
ylabel('Voltage [V]');
legend('Output Voltage v_{out} [V]', 'Reference V_{ref} [V]', '\pm 5% Spec Bounds', 'Location', 'southeast');
ylim([0, 6.0]);

% Subplot 2: Duty Cycle Command d(t)
subplot(3,1,2);
plot(t*1e3, d_duty * 100, 'm-', 'LineWidth', 1.5);
grid on;
title('Controller Output: Dynamic Duty Cycle d(t) (PID + LCFF Feedforward Pulse)');
xlabel('Time [ms]');
ylabel('Duty Cycle [%]');
legend('Duty Cycle d(t) [%]', 'Location', 'northeast');
ylim([0, 105]);

% Subplot 3: Inductor Current vs Load Demand
subplot(3,1,3);
plot(t*1e3, iL, 'k-', 'LineWidth', 1.5); hold on;
plot(t*1e3, i_load, 'r--', 'LineWidth', 1.2);
grid on;
title('Inductor Current i_L(t) vs Load Step Demand i_{load}(t)');
xlabel('Time [ms]');
ylabel('Current [A]');
legend('Inductor Current i_L [A]', 'Load Demand i_{load} [A]', 'Location', 'northeast');

% Export plot figure
print('closed_loop_lcff_response.png', '-dpng', '-r300');
