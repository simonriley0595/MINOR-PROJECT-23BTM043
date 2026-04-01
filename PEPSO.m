function [best_path, best_fitness, conv_curve] = ...
        PEPSO(n, P_start, P_end, DEM, dem_info, obstacles, p)
%PEPSO  Pitbull-Enhanced Particle Swarm Optimization (Algorithm 1)
%
%  Implements:
%   P1 — Opposition-Based Pack Initialisation  (Eq. 11)
%   P2 — Sinusoidal Adaptive Inertia            (Eq. 12)
%   P3 — Lévy Flight Escape                    (Eq. 13-15)
%   P4 — Elite Memory Archive                  (Eq. 16-17)
%  Velocity update:                            (Eq. 10)
%
%  Inputs:
%   n        – number of waypoints
%   P_start  – [x,y,z] start point
%   P_end    – [x,y,z] end point
%   DEM      – elevation map matrix
%   dem_info – struct with Nx, Ny, resolution
%   obstacles– struct array of cylindrical obstacles
%   p        – algorithm parameter struct
%
%  Outputs:
%   best_path    – (n+2) x 3 matrix of 3-D waypoints
%   best_fitness – scalar cost
%   conv_curve   – K x 1 convergence history

D = 3 * n;   % search dimension in spherical space

% ---------------------------------------------------------
% P1 — Opposition-Based Pack Initialisation (§IV-A, Eq.11)
% ---------------------------------------------------------
Omega_lo = repmat([p.rho_min, p.psi_min, p.phi_min], 1, n);
Omega_hi = repmat([p.rho_max, p.psi_max, p.phi_max], 1, n);

% Generate N candidate particles + N opposites → keep better
N2 = 2 * p.N;
Omega_cand = Omega_lo + rand(N2, D) .* (Omega_hi - Omega_lo);
Omega_opp  = Omega_lo + Omega_hi - Omega_cand;  % Eq. 11

cost_cand = zeros(N2, 1);
for i = 1:N2
    path_i = spherical_to_cartesian(Omega_cand(i,:), n, P_start, P_end);
    cost_cand(i) = cost_function(path_i, DEM, dem_info, obstacles, p);
end

% Sort and keep best N
[~, idx] = sort(cost_cand);
Omega = Omega_cand(idx(1:p.N), :);

% Initialise velocities, personal bests
V  = zeros(p.N, D);
Qi = Omega;                     % personal best positions
Fi = cost_cand(idx(1:p.N));     % personal best fitness

[Fg, g_idx] = min(Fi);
Qg = Qi(g_idx, :);             % global best position

% Elite archive A — stores top-kappa solutions
Archive      = Qg;             % start with global best
Archive_fit  = Fg;

conv_curve = zeros(p.K, 1);

% Stagnation counters
stag_particle = zeros(p.N, 1);  % per-particle
stag_global   = 0;              % global

% ---------------------------------------------------------
% Main Loop
% ---------------------------------------------------------
for k = 1:p.K

    % P2 — Sinusoidal Adaptive Inertia (Eq. 12)
    w = p.wmax - (p.wmax - p.wmin) * sin(pi/2 * k/p.K)^2;

    for i = 1:p.N
        % Sample elite archive attractor
        if size(Archive, 1) >= 1
            ae_idx = randi(size(Archive, 1));
            Ae = Archive(ae_idx, :);
        else
            Ae = Qg;
        end

        r1 = rand(1, D);
        r2 = rand(1, D);
        r3 = rand(1, D);

        % Velocity update — Eq. 10
        V(i,:) = w * V(i,:) ...
               + p.eta1 * r1 .* (Qi(i,:) - Omega(i,:)) ...
               + p.eta2 * r2 .* (Qg      - Omega(i,:)) ...
               + p.eta3 * r3 .* (Ae      - Omega(i,:));

        % Position update
        Omega(i,:) = Omega(i,:) + V(i,:);

        % Enforce kinematic bounds
        Omega(i,:) = max(Omega(i,:), Omega_lo);
        Omega(i,:) = min(Omega(i,:), Omega_hi);

        % Evaluate cost
        path_i = spherical_to_cartesian(Omega(i,:), n, P_start, P_end);
        fi = cost_function(path_i, DEM, dem_info, obstacles, p);

        % Update personal best
        if fi < Fi(i)
            Fi(i) = fi;
            Qi(i,:) = Omega(i,:);
            stag_particle(i) = 0;
        else
            stag_particle(i) = stag_particle(i) + 1;
        end

        % P3 — Lévy Flight Escape (§IV-C, Eq.13-15)
        if stag_particle(i) > p.tau
            levy_step = levy_flight(p.lambda, D);
            Delta_levy = p.alpha_lf * levy_step .* (Qg - Omega(i,:));
            Omega(i,:) = Omega(i,:) + Delta_levy;
            Omega(i,:) = max(Omega(i,:), Omega_lo);
            Omega(i,:) = min(Omega(i,:), Omega_hi);
            stag_particle(i) = 0;  % reset after escape
        end
    end

    % Update global best
    [Fg_new, g_idx] = min(Fi);
    if Fg_new < Fg
        Fg = Fg_new;
        Qg = Qi(g_idx, :);
        stag_global = 0;
    else
        stag_global = stag_global + 1;
    end

    % P4 — Update Elite Archive (§IV-D, Eq.16)
    Archive     = [Archive; Qg];
    Archive_fit = [Archive_fit; Fg];
    [Archive_fit, sort_idx] = sort(Archive_fit);
    Archive = Archive(sort_idx, :);
    if size(Archive, 1) > p.kappa
        Archive     = Archive(1:p.kappa, :);
        Archive_fit = Archive_fit(1:p.kappa);
    end

    % P4 — Global stagnation: reinitialise worst 20% toward archive
    if stag_global > p.tau_g
        [~, worst_idx] = sort(Fi, 'descend');
        n_reinit = max(1, floor(0.2 * p.N));
        for ii = 1:n_reinit
            idx_w = worst_idx(ii);
            ae_idx = randi(size(Archive,1));
            Omega(idx_w,:) = Archive(ae_idx,:) + ...
                             p.sigma_reinit * randn(1, D);        % Eq. 17
            Omega(idx_w,:) = max(Omega(idx_w,:), Omega_lo);
            Omega(idx_w,:) = min(Omega(idx_w,:), Omega_hi);
        end
        stag_global = 0;
    end

    conv_curve(k) = Fg;
end

% Convert best solution to 3-D path
best_path    = spherical_to_cartesian(Qg, n, P_start, P_end);
best_fitness = Fg;
end
