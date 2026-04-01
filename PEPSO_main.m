%% =========================================================
%  PEPSO — Pitbull-Enhanced Particle Swarm Optimization
%  for Safety-Enhanced 3D UAV Path Planning
%
%  Reference: Jangid R., "PEPSO: Pitbull-Enhanced Particle
%  Swarm Optimization with Lévy Flight Escape and Elite
%  Memory Archive for Safety-Enhanced 3D UAV Path Planning"
%
%  Author implementation — Nirma University, Ahmedabad
%  =========================================================

clear; clc; close all;

%% ---- 1. SCENARIO SETUP ----------------------------------
% Select scenario (1–8). 
% For demonstration a synthetic DEM + obstacles is generated.
scenario = 3;          % Try 1–8
n_waypoints = 12;      % 12 or 22  (paper §V-A)

fprintf('=== PEPSO UAV Path Planning ===\n');
fprintf('Scenario : %d\n', scenario);
fprintf('Waypoints: %d  (search dim = %d)\n', n_waypoints, 3*n_waypoints);

% Load or generate DEM
[DEM, dem_info] = generate_DEM(scenario);

% Define start / end 3-D points  [x, y, z]
P_start = [5,  5,  20];
P_end   = [dem_info.Nx-5, dem_info.Ny-5, 20];

% Generate cylindrical obstacles for the scenario
obstacles = generate_obstacles(scenario, dem_info);

%% ---- 2. ALGORITHM PARAMETERS ---------------------------
params.N        = 500;    % swarm size
params.K        = 200;    % max iterations
params.wmax     = 0.9;    % inertia upper bound
params.wmin     = 0.4;    % inertia lower bound
params.eta1     = 1.5;    % personal best weight
params.eta2     = 1.5;    % global best weight
params.eta3     = 0.5;    % archive attractor weight
params.tau      = 15;     % particle stagnation threshold
params.tau_g    = 25;     % global stagnation threshold
params.kappa    = 10;     % elite archive size
params.alpha_lf = 0.01;   % Lévy step scale
params.lambda   = 1.5;    % Lévy tail exponent
params.sigma_reinit = 0.1;% Gaussian reinit spread

% Spherical vector bounds
params.rho_min = 1;  params.rho_max = 15;   % speed / segment length
params.psi_min = -pi/4; params.psi_max = pi/4;  % elevation angle
params.phi_min = -pi/3; params.phi_max = pi/3;  % azimuth angle

% Cost weights (equal weighting, §V-B)
params.b = [1, 1, 1, 1];

% Altitude feasibility range
params.hmin = 10;
params.hmax = 80;

%% ---- 3. RUN PEPSO ---------------------------------------
n_runs = 1;   % set to 30 for full statistical testing (§V-D)
results = zeros(n_runs, 1);

for run = 1:n_runs
    rng(run);  % reproducibility
    [best_path, best_fitness, conv_curve] = ...
        PEPSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
    results(run) = best_fitness;
    fprintf('Run %2d | Best fitness: %.4f\n', run, best_fitness);
end

fprintf('\n--- Summary ---\n');
fprintf('Mean  : %.4f\n', mean(results));
fprintf('Std   : %.4f\n', std(results));
fprintf('Best  : %.4f\n', min(results));

%% ---- 4. VISUALISATION -----------------------------------
visualise_results(best_path, DEM, dem_info, obstacles, conv_curve, P_start, P_end);
