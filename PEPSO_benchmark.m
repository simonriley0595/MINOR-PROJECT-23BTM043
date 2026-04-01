%% =========================================================
%  PEPSO_benchmark.m
%  Comparative Study: 11 algorithms × 8 scenarios × 30 runs
%  Reproduces Tables II, III, IV from the paper
%  =========================================================

clear; clc;

%% Setup
n_scenarios = 8;
n_runs      = 30;
n_waypoints = 12;   % change to 22 for Table III

algorithm_names = {'PEPSO','SPSO','ClassicPSO','thetaPSO', ...
                   'QPSO','GWO','iGWO','GJO','DE','ABC','GA'};
n_alg = length(algorithm_names);

results_mean = zeros(n_scenarios, n_alg);
results_std  = zeros(n_scenarios, n_alg);
all_runs     = zeros(n_scenarios, n_alg, n_runs);

% Shared params
params = default_params();
params.K = 200; params.N = 500;

for s = 1:n_scenarios
    fprintf('\n=== Scenario %d ===\n', s);
    [DEM, dem_info] = generate_DEM(s);
    obstacles = generate_obstacles(s, dem_info);
    P_start = [5, 5, 20];
    P_end   = [dem_info.Nx-5, dem_info.Ny-5, 20];

    for r = 1:n_runs
        rng(r + s*100);

        %-- PEPSO (Algorithm 1)
        [~, f] = PEPSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,1,r) = f;

        %-- SPSO (opposition init + spherical encoding, no archive/Lévy)
        [~, f] = SPSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,2,r) = f;

        %-- Classic PSO (Cartesian encoding)
        [~, f] = classic_PSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,3,r) = f;

        %-- theta-PSO  (angle encoded)
        [~, f] = theta_PSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,4,r) = f;

        %-- QPSO
        [~, f] = QPSO(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,5,r) = f;

        %-- GWO
        [~, f] = GWO_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,6,r) = f;

        %-- iGWO (with opposition init)
        [~, f] = iGWO_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,7,r) = f;

        %-- GJO
        [~, f] = GJO_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,8,r) = f;

        %-- DE
        [~, f] = DE_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,9,r) = f;

        %-- ABC
        [~, f] = ABC_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,10,r) = f;

        %-- GA
        [~, f] = GA_path(n_waypoints, P_start, P_end, DEM, dem_info, obstacles, params);
        all_runs(s,11,r) = f;

        fprintf('  Scen %d  Run %2d  PEPSO=%.1f\n', s, r, all_runs(s,1,r));
    end

    for a = 1:n_alg
        results_mean(s,a) = mean(squeeze(all_runs(s,a,:)));
        results_std(s,a)  = std(squeeze(all_runs(s,a,:)));
    end
end

%% Wilcoxon Signed-Rank Test (§V-D)
fprintf('\n=== Wilcoxon Test vs PEPSO (alpha=0.05) ===\n');
alpha_stat = 0.05;
sig_matrix = cell(n_scenarios, n_alg);
for s = 1:n_scenarios
    pepso_runs = squeeze(all_runs(s,1,:));
    for a = 2:n_alg
        comp_runs = squeeze(all_runs(s,a,:));
        if var(pepso_runs - comp_runs) < 1e-10
            sig_matrix{s,a} = 'N';
        else
            [p_val, ~] = signrank(pepso_runs, comp_runs, 'alpha', alpha_stat);
            if p_val < alpha_stat
                if mean(pepso_runs) < mean(comp_runs)
                    sig_matrix{s,a} = 'D+';  % PEPSO better
                else
                    sig_matrix{s,a} = 'D-';  % competitor better
                end
            else
                sig_matrix{s,a} = 'N';
            end
        end
    end
    sig_matrix{s,1} = '—';
end

%% Print Table II style
fprintf('\n%-6s', 'Scen');
for a = 1:n_alg
    fprintf('%-18s', algorithm_names{a});
end
fprintf('\n');
for s = 1:n_scenarios
    fprintf('S%-5d', s);
    for a = 1:n_alg
        tag = sig_matrix{s,a};
        if isempty(tag), tag='—'; end
        fprintf('%-9.0f(%-3s)   ', results_mean(s,a), tag);
    end
    fprintf('\n');
end

%% Friedman Ranking (§VI-D, Table IV)
fprintf('\n=== Friedman Ranking ===\n');
[p_f, tbl, stats] = friedman(results_mean, 1, 'off');
[~, rank_order] = sort(stats.meanranks);
fprintf('%-5s %-15s  Friedman Score\n','Rank','Algorithm');
for r = 1:n_alg
    fprintf('%-5d %-15s  %.2f\n', r, algorithm_names{rank_order(r)}, ...
            stats.meanranks(rank_order(r)));
end

%% Save results
save('PEPSO_benchmark_results.mat', ...
     'results_mean','results_std','all_runs','sig_matrix','algorithm_names');
fprintf('\nResults saved to PEPSO_benchmark_results.mat\n');

% =========================================================
%  Helper: default parameter struct
% =========================================================
function p = default_params()
p.N=500; p.K=200; p.wmax=0.9; p.wmin=0.4;
p.eta1=1.5; p.eta2=1.5; p.eta3=0.5;
p.tau=15; p.tau_g=25; p.kappa=10;
p.alpha_lf=0.01; p.lambda=1.5; p.sigma_reinit=0.1;
p.rho_min=1; p.rho_max=15;
p.psi_min=-pi/4; p.psi_max=pi/4;
p.phi_min=-pi/3; p.phi_max=pi/3;
p.b=[1,1,1,1]; p.hmin=10; p.hmax=80;
end
