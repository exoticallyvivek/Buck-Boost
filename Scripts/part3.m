function part3()
    % =========================================================================
    % Part 3: AI-Assisted Multi-Objective Optimization of Buck Converter
    % Optimization Algorithm: Real-Coded Genetic Algorithm (GA)
    % Tool: Standard GNU Octave / MATLAB (No Toolboxes Required)
    % =========================================================================
    clear; clc; close all;

    % --- 1. System Constants & Base Parameters ---
    Vin      = 12.0;       % Input voltage [V]
    Vref0    = 5.0;        % Output target voltage [V]
    RL       = 30e-3;      % Inductor DCR [Ohm]
    RC       = 15e-3;      % Capacitor ESR [Ohm]
    Rds_on   = 20e-3;      % MOSFET switch ON-resistance [Ohm]
    t_sw     = 30e-9;      % Total switching transition time (tr + tf) [s]
    Iout_max = 1.5;        % Peak load current [A]

    % Baseline parameters for metric normalization
    fsw_base    = 100e3;   % Base switching frequency (100 kHz)
    Vunder_base = 100e-3;  % Base undershoot normalization (100 mV)
    Vover_base  = 100e-3;  % Base overshoot normalization (100 mV)
    Ts_base     = 1.0e-3;  % Base settling time normalization (1.0 ms)
    Vrip_base   = 20e-3;   % Base ripple normalization (20 mV)
    Ploss_base  = 0.20;    % Base power loss normalization (0.20 W)

    % --- 2. Optimization Search Bounds [Min, Max] ---
    % Order: [L (H), C (F), fsw (Hz), Kp, Ki (1/s), Kd (s)]
    lb = [ 10e-6,  22e-6,  50e3, 0.05,  100, 1.0e-6 ];
    ub = [220e-6, 470e-6, 500e3, 1.50, 5000, 100e-6 ];
    num_vars = length(lb);

    % --- 3. Genetic Algorithm Hyperparameters ---
    pop_size  = 40;        % Population size
    num_gen   = 25;        % Number of generations
    p_cross   = 0.85;      % Crossover probability
    p_mut     = 0.15;      % Mutation probability
    eta_c     = 15;        % SBX crossover distribution index
    eta_m     = 20;        % Polynomial mutation distribution index
    num_elite = 2;         % Elitism count

    % --- 4. Initialize Population Randomly within Bounds ---
    rand('seed', 42);      % Reproducible random seed
    pop = zeros(pop_size, num_vars);
    for i = 1:num_vars
        pop(:, i) = lb(i) + (ub(i) - lb(i)) * rand(pop_size, 1);
    end

    fitness = zeros(pop_size, 1);
    cost_history = zeros(num_gen, 1);

    fprintf('=======================================================\n');
    fprintf('  STARTING GA MULTI-OBJECTIVE OPTIMIZATION (25 GEN)\n');
    fprintf('=======================================================\n');

    % --- 5. Main Genetic Algorithm Loop ---
    for gen = 1:num_gen
        % Evaluate cost for all candidates in population
        for i = 1:pop_size
            fitness(i) = evaluate_cost(pop(i, :), Vin, Vref0, RL, RC, Rds_on, ...
                                       t_sw, Iout_max, Vunder_base, Vover_base, ...
                                       Ts_base, Vrip_base, Ploss_base, fsw_base);
        end

        % Track best individual of current generation
        [best_cost, best_idx] = min(fitness);
        cost_history(gen) = best_cost;

        fprintf('Generation %02d/%02d | Best Cost J = %.4f | Best fsw = %.1f kHz | L = %.1f uH | C = %.1f uF\n', ...
                gen, num_gen, best_cost, pop(best_idx, 3)/1e3, pop(best_idx, 1)*1e6, pop(best_idx, 2)*1e6);

        % Sort population by fitness (Elitism)
        [fitness, sort_idx] = sort(fitness);
        pop = pop(sort_idx, :);

        % Create new generation
        new_pop = zeros(pop_size, num_vars);
        new_pop(1:num_elite, :) = pop(1:num_elite, :); % Retain elites

        % Fill remainder via Tournament Selection, SBX Crossover & Mutation
        count = num_elite + 1;
        while count <= pop_size
            % Tournament Selection (Size 2)
            idx1 = tournament_select(fitness, pop_size);
            idx2 = tournament_select(fitness, pop_size);
            parent1 = pop(idx1, :);
            parent2 = pop(idx2, :);

            % Simulated Binary Crossover (SBX)
            if rand() < p_cross
                [child1, child2] = sbx_crossover(parent1, parent2, lb, ub, eta_c);
            else
                child1 = parent1;
                child2 = parent2;
            end

            % Polynomial Mutation
            child1 = polynomial_mutation(child1, lb, ub, p_mut, eta_m);
            child2 = polynomial_mutation(child2, lb, ub, p_mut, eta_m);

            new_pop(count, :) = child1;
            if count + 1 <= pop_size
                new_pop(count+1, :) = child2;
            end
            count = count + 2;
        end

        pop = new_pop;
    end

    % Evaluate final generation
    for i = 1:pop_size
        fitness(i) = evaluate_cost(pop(i, :), Vin, Vref0, RL, RC, Rds_on, ...
                                   t_sw, Iout_max, Vunder_base, Vover_base, ...
                                   Ts_base, Vrip_base, Ploss_base, fsw_base);
    end
    [opt_cost, opt_idx] = min(fitness);
    opt_theta = pop(opt_idx, :);

    % --- 6. Extract Optimized Parameters ---
    L_opt   = opt_theta(1);
    C_opt   = opt_theta(2);
    fsw_opt = opt_theta(3);
    Kp_opt  = opt_theta(4);
    Ki_opt  = opt_theta(5);
    Kd_opt  = opt_theta(6);

    % --- 7. Print Optimized Results Summary ---
    fprintf('\n=======================================================\n');
    fprintf('  PART 3: OPTIMIZATION CONVERGENCE REPORT\n');
    fprintf('=======================================================\n');
    fprintf('Optimized Circuit Components:\n');
    fprintf('  Inductor  (L)   : %.2f uH\n', L_opt * 1e6);
    fprintf('  Capacitor (C)   : %.2f uF\n', C_opt * 1e6);
    fprintf('  Switching (fsw) : %.2f kHz\n\n', fsw_opt / 1e3);
    fprintf('Optimized PID Gains:\n');
    fprintf('  Kp = %.4f | Ki = %.1f | Kd = %.2e\n', Kp_opt, Ki_opt, Kd_opt);
    fprintf('Final Minimum Cost J = %.4f\n', opt_cost);
    fprintf('=======================================================\n');

    % --- 8. Output Convergence Plot ---
    figure('Name', 'Part 3 - AI Optimization Convergence', 'NumberTitle', 'off');
    plot(1:num_gen, cost_history, 'b-o', 'LineWidth', 2.0, 'MarkerSize', 6);
    grid on;
    title('Genetic Algorithm Cost Function Convergence (25 Generations)');
    xlabel('Generation');
    ylabel('Best Normalized Cost J');
    print('optimization_convergence.png', '-dpng', '-r300');
end

% =========================================================================
% LOCAL SUBFUNCTIONS
% =========================================================================

% --- Cost Function Evaluation Function ---
function J = evaluate_cost(theta, Vin, Vref0, RL, RC, Rds_on, t_sw, Iout, ...
                           Vunder_b, Vover_b, Ts_b, Vrip_b, Ploss_b, fsw_b)
    L   = theta(1);
    C   = theta(2);
    fsw = theta(3);
    Kp  = theta(4);
    Ki  = theta(5);
    Kd  = theta(6);

    D = Vref0 / Vin;

    % 1. Steady-State Ripple & Power Loss Analytical Modeling
    delta_iL = (Vin * D * (1 - D)) / (L * fsw);
    v_ripple = (Vin * D * (1 - D)) / (8 * L * C * fsw^2) + delta_iL * RC;

    P_cond = (Iout^2) * (RL + Rds_on);
    P_sw   = 0.5 * Vin * Iout * t_sw * fsw;
    P_esr  = ((delta_iL / sqrt(12))^2) * RC;
    P_loss = P_cond + P_sw + P_esr;

    % 2. Dynamic State-Space Transient Simulation (Load Step 1.0A -> 1.5A)
    dt    = 1e-6; % Timestep [s]
    t_end = 3e-3; % 3 ms simulation
    t     = 0:dt:t_end;
    N     = length(t);

    A = [ -(RL + RC)/L , -1/L ; 1/C , 0 ];
    B_in   = [ Vin/L ; 0 ];
    B_load = [ RC/L  ; -1/C ];
    C_out  = [ RC , 1 ];
    D_out  = [ 0  , -RC ];

    i_load = ones(1, N) * 1.0;
    step_start = find(t >= 1.5e-3, 1);
    i_load(step_start:end) = 1.5;

    x     = zeros(2, N);
    v_out = zeros(1, N);
    e_int = 0;

    % Initialize to initial 1.0A steady state
    x(:, 1) = [1.0; Vref0 - 1.0*RL];

    unstable = false;
    for k = 1:N-1
        v_out(k) = C_out * x(:, k) + D_out * [0; i_load(k)];

        % Numerical explosion or instability check
        if isnan(v_out(k)) || isinf(v_out(k)) || v_out(k) < 0 || v_out(k) > 10.0
            unstable = true;
            break;
        end

        err = Vref0 - v_out(k);
        if k > 1
            de_dt = (v_out(k-1) - v_out(k)) / dt;
            di_dt = (i_load(k) - i_load(k-1)) / dt;
        else
            de_dt = 0;
            di_dt = 0;
        end

        % Load Current Feedforward
        K_ff_dc  = RL / Vin;
        K_ff_dyn = L / (Vin - Vref0);
        d_ff     = K_ff_dc * i_load(k) + K_ff_dyn * di_dt;

        u_raw = Kp * err + Ki * e_int + Kd * de_dt + d_ff;
        d_duty = min(1.0, max(0.0, u_raw));

        if (u_raw == d_duty)
            e_int = e_int + err * dt;
        end

        dxdt = A * x(:, k) + B_in * d_duty + B_load * i_load(k);
        x(:, k+1) = x(:, k) + dxdt * dt;
    end
    v_out(N) = C_out * x(:, N) + D_out * [0; i_load(N)];

    if unstable
        J = 1e6; % heavy penalty cost for unstable parameters
        return;
    end

    % 3. Extract Transient Metrics
    idx_step = find(t >= 1.5e-3);
    v_step   = v_out(idx_step);
    t_step   = t(idx_step) - 1.5e-3;

    v_under = max(0, (Vref0 - min(v_step)) * 1e3); % in mV
    v_over  = max(0, (max(v_step) - Vref0) * 1e3); % in mV

    unsettled = find(abs(v_step - Vref0) > 0.02 * Vref0);
    if isempty(unsettled)
        t_settle = 0;
    else
        t_settle = t_step(unsettled(end)) * 1e3; % in ms
    end

    % 4. Multi-Objective Normalized Weighted Cost Function Calculation
    w_under = 1.5;
    w_over  = 1.0;
    w_ts    = 1.5;
    w_rip   = 1.2;
    w_loss  = 1.0;
    w_fsw   = 0.5;

    J = w_under * (v_under / (Vunder_b * 1e3)) + ...
        w_over  * (v_over  / (Vover_b  * 1e3)) + ...
        w_ts    * (t_settle / Ts_b) + ...
        w_rip   * ((v_ripple * 1e3) / (Vrip_b * 1e3)) + ...
        w_loss  * (P_loss / Ploss_b) + ...
        w_fsw   * (fsw / fsw_b);
end

% Tournament Selection
function idx = tournament_select(fitness, pop_size)
    i1 = randi(pop_size);
    i2 = randi(pop_size);
    if fitness(i1) < fitness(i2)
        idx = i1;
    else
        idx = i2;
    end
end

% Simulated Binary Crossover (SBX)
function [c1, c2] = sbx_crossover(p1, p2, lb, ub, eta_c)
    n = length(p1);
    c1 = zeros(1, n);
    c2 = zeros(1, n);
    for i = 1:n
        if rand() <= 0.5
            if abs(p1(i) - p2(i)) > 1e-12
                if p1(i) < p2(i)
                    y1 = p1(i); y2 = p2(i);
                else
                    y1 = p2(i); y2 = p1(i);
                end
                beta = 1.0 + (2.0 * (y1 - lb(i)) / (y2 - y1));
                alpha = 2.0 - beta^(-(eta_c + 1.0));
                rand_u = rand();
                if rand_u <= (1.0 / alpha)
                    betaq = (rand_u * alpha)^(1.0 / (eta_c + 1.0));
                else
                    betaq = (1.0 / (2.0 - rand_u * alpha))^(1.0 / (eta_c + 1.0));
                end
                c1(i) = 0.5 * ((y1 + y2) - betaq * (y2 - y1));

                beta = 1.0 + (2.0 * (ub(i) - y2) / (y2 - y1));
                alpha = 2.0 - beta^(-(eta_c + 1.0));
                if rand_u <= (1.0 / alpha)
                    betaq = (rand_u * alpha)^(1.0 / (eta_c + 1.0));
                else
                    betaq = (1.0 / (2.0 - rand_u * alpha))^(1.0 / (eta_c + 1.0));
                end
                c2(i) = 0.5 * ((y1 + y2) + betaq * (y2 - y1));
            else
                c1(i) = p1(i); c2(i) = p2(i);
            end
        else
            c1(i) = p1(i); c2(i) = p2(i);
        end
        c1(i) = min(ub(i), max(lb(i), c1(i)));
        c2(i) = min(ub(i), max(lb(i), c2(i)));
    end
end

% Polynomial Mutation
function child = polynomial_mutation(parent, lb, ub, p_mut, eta_m)
    n = length(parent);
    child = parent;
    for i = 1:n
        if rand() <= p_mut
            y = parent(i);
            delta1 = (y - lb(i)) / (ub(i) - lb(i));
            delta2 = (ub(i) - y) / (ub(i) - lb(i));
            rand_u = rand();
            mut_pow = 1.0 / (eta_m + 1.0);
            if rand_u <= 0.5
                xy = 1.0 - delta1;
                val = 2.0 * rand_u + (1.0 - 2.0 * rand_u) * (xy^(eta_m + 1.0));
                deltaq = val^mut_pow - 1.0;
            else
                xy = 1.0 - delta2;
                val = 2.0 * (1.0 - rand_u) + 2.0 * (rand_u - 0.5) * (xy^(eta_m + 1.0));
                deltaq = 1.0 - val^mut_pow;
            end
            child(i) = y + deltaq * (ub(i) - lb(i));
            child(i) = min(ub(i), max(lb(i), child(i)));
        end
    end
end
