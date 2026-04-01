%% =========================================================
%  PEPSO_ablation.m
%  Ablation Study — Table VI of the paper
%  Variants tested on Scenario 3, n=12, 30 runs
%  =========================================================

clear; clc;

fprintf('=== PEPSO Ablation Study (Scenario 3, n=12) ===\n\n');

n_runs      = 30;
n_waypoints = 12;
scenario    = 3;

[DEM, dem_info] = generate_DEM(scenario);
obstacles = generate_obstacles(scenario, dem_info);
P_start = [5, 5, 20];
P_end   = [dem_info.Nx-5, dem_info.Ny-5, 20];

params = default_params_ablation();

variants = {'Full PEPSO','w/o P4 (no archive)','w/o P3 (no Lévy)', ...
            'w/o P2 (fixed w)','w/o P1 (random init)','SPSO baseline'};
n_v = length(variants);
run_data = zeros(n_v, n_runs);

for r = 1:n_runs
    rng(r);

    % Full PEPSO
    [~,f] = PEPSO(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,params);
    run_data(1,r)=f;

    % Without P4 (no elite archive)
    p_no_archive = params; p_no_archive.kappa=0; p_no_archive.tau_g=1e9;
    [~,f] = PEPSO_ablation(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,p_no_archive,false,true,true,true);
    run_data(2,r)=f;

    % Without P3 (no Lévy)
    [~,f] = PEPSO_ablation(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,params,true,false,true,true);
    run_data(3,r)=f;

    % Without P2 (fixed inertia = 0.7)
    [~,f] = PEPSO_ablation(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,params,true,true,false,true);
    run_data(4,r)=f;

    % Without P1 (random init, no opposition)
    [~,f] = PEPSO_ablation(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,params,true,true,true,false);
    run_data(5,r)=f;

    % SPSO baseline
    [~,f] = SPSO(n_waypoints,P_start,P_end,DEM,dem_info,obstacles,params);
    run_data(6,r)=f;

    fprintf('Run %2d | PEPSO=%.0f | no-P4=%.0f | no-P3=%.0f | no-P2=%.0f | no-P1=%.0f | SPSO=%.0f\n',...
        r, run_data(1,r),run_data(2,r),run_data(3,r),run_data(4,r),run_data(5,r),run_data(6,r));
end

%% Print Table VI
full_mean = mean(run_data(1,:));
fprintf('\n%-28s  Mean     %%vs Full PEPSO\n','Variant');
fprintf('%s\n', repmat('-',1,55));
for v = 1:n_v
    m = mean(run_data(v,:));
    pct = (m - full_mean)/full_mean * 100;
    if v==1
        fprintf('%-28s  %-8.0f  —\n', variants{v}, m);
    else
        fprintf('%-28s  %-8.0f  +%.1f%%\n', variants{v}, m, pct);
    end
end

% ---- Helper: ablatable PEPSO ----------------------------------------
function [best_path, best_fitness] = PEPSO_ablation(n,P_start,P_end,DEM,dem_info,obstacles,p,...
        use_archive, use_levy, use_sinusoidal, use_opposition)

D = 3*n;
Omega_lo = repmat([p.rho_min,p.psi_min,p.phi_min],1,n);
Omega_hi = repmat([p.rho_max,p.psi_max,p.phi_max],1,n);

% Initialisation
if use_opposition
    N2=2*p.N;
    Oc=Omega_lo+rand(N2,D).*(Omega_hi-Omega_lo);
    Oo=Omega_lo+Omega_hi-Oc;
    Fi_all=zeros(N2,1);
    for i=1:N2
        Fi_all(i)=cost_function(spherical_to_cartesian(Oc(i,:),n,P_start,P_end),DEM,dem_info,obstacles,p);
    end
    [~,s]=sort(Fi_all); Omega=Oc(s(1:p.N),:); Fi=Fi_all(s(1:p.N));
else
    Omega=Omega_lo+rand(p.N,D).*(Omega_hi-Omega_lo);
    Fi=zeros(p.N,1);
    for i=1:p.N
        Fi(i)=cost_function(spherical_to_cartesian(Omega(i,:),n,P_start,P_end),DEM,dem_info,obstacles,p);
    end
end

V=zeros(p.N,D); Qi=Omega;
[Fg,g]=min(Fi); Qg=Qi(g,:);
Archive=Qg; Ar_fit=Fg;
stag_p=zeros(p.N,1); stag_g=0;

for k=1:p.K
    if use_sinusoidal
        w=p.wmax-(p.wmax-p.wmin)*sin(pi/2*k/p.K)^2;
    else
        w=0.7;  % fixed inertia
    end

    for i=1:p.N
        if use_archive && size(Archive,1)>=1
            ae=Archive(randi(size(Archive,1)),:);
        else
            ae=Qg;
        end
        r1=rand(1,D);r2=rand(1,D);r3=rand(1,D);
        V(i,:)=w*V(i,:)+p.eta1*r1.*(Qi(i,:)-Omega(i,:))+p.eta2*r2.*(Qg-Omega(i,:));
        if use_archive
            V(i,:)=V(i,:)+p.eta3*r3.*(ae-Omega(i,:));
        end
        Omega(i,:)=max(min(Omega(i,:)+V(i,:),Omega_hi),Omega_lo);
        fi=cost_function(spherical_to_cartesian(Omega(i,:),n,P_start,P_end),DEM,dem_info,obstacles,p);
        if fi<Fi(i),Fi(i)=fi;Qi(i,:)=Omega(i,:);stag_p(i)=0;
        else,stag_p(i)=stag_p(i)+1;end
        if use_levy && stag_p(i)>p.tau
            lv=p.alpha_lf*levy_flight(p.lambda,D).*(Qg-Omega(i,:));
            Omega(i,:)=max(min(Omega(i,:)+lv,Omega_hi),Omega_lo);stag_p(i)=0;
        end
    end
    [Fg_new,g]=min(Fi);
    if Fg_new<Fg,Fg=Fg_new;Qg=Qi(g,:);stag_g=0;else,stag_g=stag_g+1;end
    if use_archive
        Archive=[Archive;Qg];Ar_fit=[Ar_fit;Fg];
        [Ar_fit,si]=sort(Ar_fit);Archive=Archive(si,:);
        if size(Archive,1)>p.kappa,Archive=Archive(1:p.kappa,:);Ar_fit=Ar_fit(1:p.kappa);end
        if stag_g>p.tau_g
            [~,wi]=sort(Fi,'descend');
            for ii=1:max(1,floor(0.2*p.N))
                ae=Archive(randi(size(Archive,1)),:);
                Omega(wi(ii),:)=max(min(ae+p.sigma_reinit*randn(1,D),Omega_hi),Omega_lo);
            end
            stag_g=0;
        end
    end
end
best_path=spherical_to_cartesian(Qg,n,P_start,P_end);
best_fitness=Fg;
end

function p = default_params_ablation()
p.N=500;p.K=200;p.wmax=0.9;p.wmin=0.4;
p.eta1=1.5;p.eta2=1.5;p.eta3=0.5;
p.tau=15;p.tau_g=25;p.kappa=10;
p.alpha_lf=0.01;p.lambda=1.5;p.sigma_reinit=0.1;
p.rho_min=1;p.rho_max=15;
p.psi_min=-pi/4;p.psi_max=pi/4;
p.phi_min=-pi/3;p.phi_max=pi/3;
p.b=[1,1,1,1];p.hmin=10;p.hmax=80;
end
