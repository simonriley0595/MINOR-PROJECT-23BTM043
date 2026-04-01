%% =========================================================
%  comparison_algorithms.m
%  All 10 comparison algorithms for the PEPSO benchmark.
%  Each function returns [best_path, best_fitness].
%  Spherical encoding is applied to SPSO only (§V-C).
%  All others use Cartesian waypoint encoding.
%  =========================================================

% ---- SPSO (SPSO baseline — spherical encoding, no archive/Lévy) ----------
function [best_path, best_fitness] = SPSO(n, P_start, P_end, DEM, dem_info, obstacles, p)
D = 3*n;
Omega_lo = repmat([p.rho_min, p.psi_min, p.phi_min],1,n);
Omega_hi = repmat([p.rho_max, p.psi_max, p.phi_max],1,n);

% Standard random init
Omega = Omega_lo + rand(p.N,D).*(Omega_hi-Omega_lo);
V     = zeros(p.N,D);
Fi    = arrayfun(@(i) cost_function( ...
          spherical_to_cartesian(Omega(i,:),n,P_start,P_end), ...
          DEM,dem_info,obstacles,p), 1:p.N)';
Qi = Omega;
[Fg,g] = min(Fi); Qg = Qi(g,:);

for k = 1:p.K
    w = p.wmax - (p.wmax-p.wmin)*k/p.K;  % linear decay (SPSO default)
    for i = 1:p.N
        r1=rand(1,D); r2=rand(1,D);
        V(i,:) = w*V(i,:) + p.eta1*r1.*(Qi(i,:)-Omega(i,:)) ...
                           + p.eta2*r2.*(Qg-Omega(i,:));
        Omega(i,:) = max(min(Omega(i,:)+V(i,:),Omega_hi),Omega_lo);
        fi = cost_function(spherical_to_cartesian(Omega(i,:),n,P_start,P_end), ...
                           DEM,dem_info,obstacles,p);
        if fi < Fi(i), Fi(i)=fi; Qi(i,:)=Omega(i,:); end
    end
    [Fg_new,g] = min(Fi);
    if Fg_new < Fg, Fg=Fg_new; Qg=Qi(g,:); end
end
best_path    = spherical_to_cartesian(Qg,n,P_start,P_end);
best_fitness = Fg;
end

% ---- Classic PSO (Cartesian) -----------------------------------------
function [best_path, best_fitness] = classic_PSO(n, P_start, P_end, DEM, dem_info, obstacles, p)
[X,V,Fi,Qi,Fg,Qg,lo,hi] = init_cartesian(n,P_start,P_end,DEM,dem_info,obstacles,p);
D = size(X,2);
for k = 1:p.K
    w = p.wmax - (p.wmax-p.wmin)*k/p.K;
    for i = 1:p.N
        r1=rand(1,D); r2=rand(1,D);
        V(i,:)=w*V(i,:)+p.eta1*r1.*(Qi(i,:)-X(i,:))+p.eta2*r2.*(Qg-X(i,:));
        X(i,:)=max(min(X(i,:)+V(i,:),hi),lo);
        fi=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; Qi(i,:)=X(i,:); end
    end
    [Fg_new,g]=min(Fi); if Fg_new<Fg, Fg=Fg_new; Qg=Qi(g,:); end
end
best_path=recover_cartesian_path(Qg,n,P_start,P_end); best_fitness=Fg;
end

% ---- theta-PSO (angle-encoded) ---------------------------------------
function [best_path, best_fitness] = theta_PSO(n, P_start, P_end, DEM, dem_info, obstacles, p)
% Encode only angles (psi, phi) per segment; rho fixed
D = 2*n;
lo = repmat([p.psi_min, p.phi_min],1,n);
hi = repmat([p.psi_max, p.phi_max],1,n);
rho_fixed = (p.rho_max+p.rho_min)/2 * ones(1,n);

Theta = lo + rand(p.N,D).*(hi-lo);
V     = zeros(p.N,D);
Fi    = zeros(p.N,1);
for i = 1:p.N
    Omega_i = interleave_rho(Theta(i,:),rho_fixed,n);
    path_i  = spherical_to_cartesian(Omega_i,n,P_start,P_end);
    Fi(i)   = cost_function(path_i,DEM,dem_info,obstacles,p);
end
Qi = Theta; [Fg,g]=min(Fi); Qg=Qi(g,:);

for k = 1:p.K
    w = p.wmax-(p.wmax-p.wmin)*k/p.K;
    for i = 1:p.N
        r1=rand(1,D); r2=rand(1,D);
        V(i,:)=w*V(i,:)+p.eta1*r1.*(Qi(i,:)-Theta(i,:))+p.eta2*r2.*(Qg-Theta(i,:));
        Theta(i,:)=max(min(Theta(i,:)+V(i,:),hi),lo);
        Omega_i=interleave_rho(Theta(i,:),rho_fixed,n);
        fi=cost_function(spherical_to_cartesian(Omega_i,n,P_start,P_end),DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; Qi(i,:)=Theta(i,:); end
    end
    [Fg_new,g]=min(Fi); if Fg_new<Fg, Fg=Fg_new; Qg=Qi(g,:); end
end
Omega_best=interleave_rho(Qg,rho_fixed,n);
best_path=spherical_to_cartesian(Omega_best,n,P_start,P_end); best_fitness=Fg;
end

% ---- QPSO (Quantum-behaved PSO) --------------------------------------
function [best_path, best_fitness] = QPSO(n, P_start, P_end, DEM, dem_info, obstacles, p)
D = 3*n;
Omega_lo=repmat([p.rho_min,p.psi_min,p.phi_min],1,n);
Omega_hi=repmat([p.rho_max,p.psi_max,p.phi_max],1,n);
X=Omega_lo+rand(p.N,D).*(Omega_hi-Omega_lo);
Fi=zeros(p.N,1);
for i=1:p.N
    Fi(i)=cost_function(spherical_to_cartesian(X(i,:),n,P_start,P_end),DEM,dem_info,obstacles,p);
end
Qi=X; [Fg,g]=min(Fi); Qg=Qi(g,:);

beta=1.0;
for k=1:p.K
    beta = 1.0 - 0.5*k/p.K;  % contraction-expansion coefficient
    mbest = mean(Qi,1);       % mean best position
    for i=1:p.N
        phi_q=rand(1,D);
        p_q=phi_q.*Qi(i,:)+(1-phi_q).*Qg;
        u=rand(1,D);
        L=abs(p_q-X(i,:));
        X(i,:)=p_q + beta.*L.*(-log(u)) .* (2*(rand(1,D)>0.5)-1);
        X(i,:)=max(min(X(i,:),Omega_hi),Omega_lo);
        fi=cost_function(spherical_to_cartesian(X(i,:),n,P_start,P_end),DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; Qi(i,:)=X(i,:); end
    end
    [Fg_new,g]=min(Fi); if Fg_new<Fg, Fg=Fg_new; Qg=Qi(g,:); end
end
best_path=spherical_to_cartesian(Qg,n,P_start,P_end); best_fitness=Fg;
end

% ---- GWO (Grey Wolf Optimizer) ----------------------------------------
function [best_path, best_fitness] = GWO_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
[X,~,Fi,~,~,~,lo,hi] = init_cartesian(n,P_start,P_end,DEM,dem_info,obstacles,p);
D=size(X,2);
[~,idx]=sort(Fi); X_alpha=X(idx(1),:); X_beta=X(idx(2),:); X_delta=X(idx(3),:);
F_alpha=Fi(idx(1)); F_beta=Fi(idx(2)); F_delta=Fi(idx(3));

for k=1:p.K
    a=2-2*k/p.K;
    for i=1:p.N
        r1=rand(1,D); r2=rand(1,D);
        A1=2*a.*r1-a; C1=2*r2; D1=abs(C1.*X_alpha-X(i,:));
        X1=X_alpha-A1.*D1;
        r1=rand(1,D); r2=rand(1,D);
        A2=2*a.*r1-a; C2=2*r2; D2=abs(C2.*X_beta-X(i,:));
        X2=X_beta-A2.*D2;
        r1=rand(1,D); r2=rand(1,D);
        A3=2*a.*r1-a; C3=2*r2; D3=abs(C3.*X_delta-X(i,:));
        X3=X_delta-A3.*D3;
        X(i,:)=max(min((X1+X2+X3)/3,hi),lo);
        fi=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; end
        if fi<F_alpha, F_delta=F_beta; X_delta=X_beta; F_beta=F_alpha; X_beta=X_alpha; F_alpha=fi; X_alpha=X(i,:);
        elseif fi<F_beta, F_delta=F_beta; X_delta=X_beta; F_beta=fi; X_beta=X(i,:);
        elseif fi<F_delta, F_delta=fi; X_delta=X(i,:); end
    end
end
best_path=recover_cartesian_path(X_alpha,n,P_start,P_end); best_fitness=F_alpha;
end

% ---- iGWO (opposition-based init + sinusoidal a) ----------------------
function [best_path, best_fitness] = iGWO_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
D=3*n; lo_c=zeros(1,D); hi_c=ones(1,D)*100;
% Opposition-based init
X_r=lo_c+rand(p.N,D).*(hi_c-lo_c);
X_o=lo_c+hi_c-X_r;
X_all=[X_r;X_o];
Fi_all=zeros(2*p.N,1);
for i=1:2*p.N
    Fi_all(i)=eval_cartesian(X_all(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
end
[~,s_idx]=sort(Fi_all); X=X_all(s_idx(1:p.N),:); Fi=Fi_all(s_idx(1:p.N));
[~,idx]=sort(Fi); X_alpha=X(idx(1),:); X_beta=X(idx(2),:); X_delta=X(idx(3),:);
F_alpha=Fi(idx(1)); F_beta=Fi(idx(2)); F_delta=Fi(idx(3));

for k=1:p.K
    a=2*(1-sin(pi/2*k/p.K));  % sinusoidal decrease
    for i=1:p.N
        r1=rand(1,D); r2=rand(1,D);
        A1=2*a.*r1-a; C1=2*r2; D1=abs(C1.*X_alpha-X(i,:)); X1=X_alpha-A1.*D1;
        r1=rand(1,D); r2=rand(1,D);
        A2=2*a.*r1-a; C2=2*r2; D2=abs(C2.*X_beta-X(i,:));  X2=X_beta-A2.*D2;
        r1=rand(1,D); r2=rand(1,D);
        A3=2*a.*r1-a; C3=2*r2; D3=abs(C3.*X_delta-X(i,:)); X3=X_delta-A3.*D3;
        X(i,:)=max(min((X1+X2+X3)/3,hi_c),lo_c);
        fi=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; end
        if fi<F_alpha, F_delta=F_beta;X_delta=X_beta;F_beta=F_alpha;X_beta=X_alpha;F_alpha=fi;X_alpha=X(i,:);
        elseif fi<F_beta, F_delta=F_beta;X_delta=X_beta;F_beta=fi;X_beta=X(i,:);
        elseif fi<F_delta, F_delta=fi;X_delta=X(i,:); end
    end
end
best_path=recover_cartesian_path(X_alpha,n,P_start,P_end); best_fitness=F_alpha;
end

% ---- GJO (Golden Jackal Optimization) ---------------------------------
function [best_path, best_fitness] = GJO_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
[X,~,Fi,~,~,~,lo,hi]=init_cartesian(n,P_start,P_end,DEM,dem_info,obstacles,p);
D=size(X,2);
[~,idx]=sort(Fi); male=X(idx(1),:); female=X(idx(2),:);
Fm=Fi(idx(1)); Ff=Fi(idx(2));

for k=1:p.K
    E1=1.5*(1-k/p.K);
    for i=1:p.N
        E0=2*rand-1;
        E=E1*E0;
        t=rand;
        rl=0.05*levy_flight(1.5,D);
        if abs(E)>=1
            r_j=rand; X1=(male)-(abs(male-r_j.*X(i,:)))*E;
            r_j=rand; X2=(female)-(abs(female-r_j.*X(i,:)))*E;
        else
            D1=abs(male-X(i,:)); X1=male-E.*D1+rl.*(male-X(i,:));
            D2=abs(female-X(i,:)); X2=female-E.*D2+rl.*(female-X(i,:));
        end
        X(i,:)=max(min(t*(X1+X2)/2+(1-t)*X(i,:),hi),lo);
        fi=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fi<Fi(i), Fi(i)=fi; end
        if fi<Fm, Ff=Fm;female=male;Fm=fi;male=X(i,:);
        elseif fi<Ff, Ff=fi;female=X(i,:); end
    end
end
best_path=recover_cartesian_path(male,n,P_start,P_end); best_fitness=Fm;
end

% ---- DE (Differential Evolution) -------------------------------------
function [best_path, best_fitness] = DE_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
D=3*n; lo_c=zeros(1,D); hi_c=ones(1,D)*100;
F_de=0.8; CR=0.9;
X=lo_c+rand(p.N,D).*(hi_c-lo_c);
Fi=zeros(p.N,1);
for i=1:p.N, Fi(i)=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p); end
[Fg,g]=min(Fi); Qg=X(g,:);

for k=1:p.K
    for i=1:p.N
        idxs=randperm(p.N,3); a_=idxs(1);b_=idxs(2);c_=idxs(3);
        V_de=X(a_,:)+F_de*(X(b_,:)-X(c_,:));
        V_de=max(min(V_de,hi_c),lo_c);
        mask=rand(1,D)<CR; mask(randi(D))=true;
        U=X(i,:); U(mask)=V_de(mask);
        fu=eval_cartesian(U,n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fu<Fi(i), X(i,:)=U; Fi(i)=fu; end
        if fu<Fg, Fg=fu; Qg=U; end
    end
end
best_path=recover_cartesian_path(Qg,n,P_start,P_end); best_fitness=Fg;
end

% ---- ABC (Artificial Bee Colony) -------------------------------------
function [best_path, best_fitness] = ABC_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
D=3*n; lo_c=zeros(1,D); hi_c=ones(1,D)*100;
SN=floor(p.N/2); limit_abc=SN*D;
X=lo_c+rand(SN,D).*(hi_c-lo_c);
Fi=zeros(SN,1);
for i=1:SN, Fi(i)=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p); end
trial=zeros(SN,1); [Fg,g]=min(Fi); Qg=X(g,:);

for k=1:p.K
    % Employed bees
    for i=1:SN
        j=randi(D); k_=i; while k_==i, k_=randi(SN); end
        phi=2*rand-1;
        V=X(i,:); V(j)=X(i,j)+phi*(X(i,j)-X(k_,j));
        V=max(min(V,hi_c),lo_c);
        fv=eval_cartesian(V,n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fv<Fi(i), X(i,:)=V; Fi(i)=fv; trial(i)=0;
        else, trial(i)=trial(i)+1; end
        if fv<Fg, Fg=fv; Qg=V; end
    end
    % Onlooker bees
    fit_abc=1./(1+Fi); prob=fit_abc/sum(fit_abc);
    for b=1:SN
        i=randsample(SN,1,true,prob);
        j=randi(D); k_=i; while k_==i, k_=randi(SN); end
        phi=2*rand-1;
        V=X(i,:); V(j)=X(i,j)+phi*(X(i,j)-X(k_,j));
        V=max(min(V,hi_c),lo_c);
        fv=eval_cartesian(V,n,P_start,P_end,DEM,dem_info,obstacles,p);
        if fv<Fi(i), X(i,:)=V; Fi(i)=fv; trial(i)=0; else trial(i)=trial(i)+1; end
        if fv<Fg, Fg=fv; Qg=V; end
    end
    % Scout bees
    [~,s_idx]=max(trial);
    if trial(s_idx)>limit_abc
        X(s_idx,:)=lo_c+rand(1,D).*(hi_c-lo_c);
        Fi(s_idx)=eval_cartesian(X(s_idx,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        trial(s_idx)=0;
    end
end
best_path=recover_cartesian_path(Qg,n,P_start,P_end); best_fitness=Fg;
end

% ---- GA (Genetic Algorithm) ------------------------------------------
function [best_path, best_fitness] = GA_path(n, P_start, P_end, DEM, dem_info, obstacles, p)
D=3*n; lo_c=zeros(1,D); hi_c=ones(1,D)*100;
pop=lo_c+rand(p.N,D).*(hi_c-lo_c);
Fi=zeros(p.N,1);
for i=1:p.N, Fi(i)=eval_cartesian(pop(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p); end
[Fg,g]=min(Fi); Qg=pop(g,:);
Pc=0.9; Pm=0.1;

for k=1:p.K
    % Tournament selection
    new_pop=zeros(p.N,D);
    for i=1:p.N
        i1=randi(p.N); i2=randi(p.N);
        if Fi(i1)<Fi(i2), new_pop(i,:)=pop(i1,:); else new_pop(i,:)=pop(i2,:); end
    end
    % Crossover
    for i=1:2:p.N-1
        if rand<Pc
            pt=randi(D-1);
            tmp=new_pop(i,pt+1:end); new_pop(i,pt+1:end)=new_pop(i+1,pt+1:end); new_pop(i+1,pt+1:end)=tmp;
        end
    end
    % Mutation
    mask=rand(p.N,D)<Pm;
    new_pop(mask)=lo_c(ones(sum(mask(:)),1))+ rand(sum(mask(:)),1).*(hi_c(ones(sum(mask(:)),1))-lo_c(ones(sum(mask(:)),1)));
    new_pop=max(min(new_pop,hi_c),lo_c);
    pop=new_pop;
    for i=1:p.N
        Fi(i)=eval_cartesian(pop(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p);
        if Fi(i)<Fg, Fg=Fi(i); Qg=pop(i,:); end
    end
end
best_path=recover_cartesian_path(Qg,n,P_start,P_end); best_fitness=Fg;
end

%% ---- Internal helpers -----------------------------------------------

function [X,V,Fi,Qi,Fg,Qg,lo,hi] = init_cartesian(n,P_start,P_end,DEM,dem_info,obstacles,p)
D=3*n; lo=zeros(1,D); hi=ones(1,D)*100;
X=lo+rand(p.N,D).*(hi-lo); V=zeros(p.N,D);
Fi=zeros(p.N,1);
for i=1:p.N, Fi(i)=eval_cartesian(X(i,:),n,P_start,P_end,DEM,dem_info,obstacles,p); end
Qi=X; [Fg,g]=min(Fi); Qg=Qi(g,:);
end

function f = eval_cartesian(x_flat,n,P_start,P_end,DEM,dem_info,obstacles,p)
path=recover_cartesian_path(x_flat,n,P_start,P_end);
f=cost_function(path,DEM,dem_info,obstacles,p);
end

function path = recover_cartesian_path(x_flat,n,P_start,P_end)
pts=reshape(x_flat,n,3);
path=[P_start; pts; P_end];
end

function Omega = interleave_rho(Theta,rho_fixed,n)
% Interleave rho with (psi,phi) pairs → [rho,psi,phi, rho,psi,phi, ...]
Omega=zeros(1,3*n);
Theta_r=reshape(Theta,2,n)';
for j=1:n
    Omega((j-1)*3+1)=rho_fixed(j);
    Omega((j-1)*3+2)=Theta_r(j,1);
    Omega((j-1)*3+3)=Theta_r(j,2);
end
end
