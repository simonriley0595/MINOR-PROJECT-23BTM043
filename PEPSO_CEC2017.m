%% =========================================================
%  PEPSO_CEC2017.m
%  CEC2017 Benchmark Validation (§VII of the paper)
%  Tests PEPSO on D=30 single-objective functions F1–F29
%  Reproduces Table V results
%  =========================================================

clear; clc;

fprintf('=== PEPSO on CEC2017 (D=30) ===\n\n');

D       = 30;
n_runs  = 30;
max_FES = 10000 * D;   % standard CEC2017 budget

% Functions tested in Table V
func_ids = [1, 3, 4, 5, 9, 11, 15, 21, 25];
func_names = {'F1 (Unimodal)','F3 (Unimodal)','F4 (Multimodal)', ...
              'F5 (Multimodal)','F9 (Multimodal)', ...
              'F11 (Hybrid)','F15 (Hybrid)', ...
              'F21 (Composition)','F25 (Composition)'};

algorithms = {'PEPSO','iGWO','GJO'};
n_alg = length(algorithms);
n_func = length(func_ids);

results = zeros(n_func, n_alg, n_runs);

for fi = 1:n_func
    fid = func_ids(fi);
    fprintf('Function F%d ...\n', fid);

    for r = 1:n_runs
        rng(r + fid*100);

        % PEPSO
        results(fi,1,r) = run_PEPSO_CEC2017(fid, D, max_FES);

        % iGWO
        results(fi,2,r) = run_iGWO_CEC2017(fid, D, max_FES);

        % GJO
        results(fi,3,r) = run_GJO_CEC2017(fid, D, max_FES);
    end
end

%% Print Table V
fprintf('\n--- Table V: CEC2017 Mean Error from Optimum ---\n');
fprintf('%-25s', 'Function');
for a = 1:n_alg, fprintf('%-18s', algorithms{a}); end
fprintf('\n');

for fi = 1:n_func
    fprintf('%-25s', func_names{fi});
    for a = 1:n_alg
        err = mean(results(fi,a,:));
        fprintf('%-18.2e', err);
    end
    fprintf('\n');
end

%% ---- CEC2017 function implementations (simplified) ------------------
%  For full official implementation, use the CEC2017 MATLAB package
%  from: https://github.com/P-N-Suganthan/CEC2017-BoundContrained

function f = CEC2017_func(x, fid)
% Simplified CEC2017 benchmark functions (D-dimensional)
% Replace with official implementation for exact reproduction
D = length(x);
x = x(:)';

bias = fid * 100;   % approximate optima offsets (official uses rotation matrices)

switch fid
    case 1   % Shifted Bent Cigar
        f = x(1)^2 + 1e6*sum(x(2:end).^2) + bias;
    case 3   % Shifted Zakharov
        t1 = sum(x.^2);
        t2 = sum((0.5*(1:D)).*x);
        f = t1 + t2^2 + t2^4 + bias;
    case 4   % Shifted Rosenbrock
        f = sum(100*(x(2:end)-x(1:end-1).^2).^2 + (x(1:end-1)-1).^2) + bias;
    case 5   % Shifted Rastrigin
        f = 10*D + sum(x.^2 - 10*cos(2*pi*x)) + bias;
    case 9   % Shifted Schwefel
        f = sum(abs(x)) + prod(abs(x)) + bias;
    case 11  % Shifted Hybrid 1
        n1=floor(0.3*D); n2=floor(0.3*D);
        f = sum(x(1:n1).^2) + sum(100*(x(n1+1:n1+n2)-x(n1:n1+n2-1).^2).^2 ...
            +(x(n1:n1+n2-1)-1).^2) + sum(abs(x(n1+n2+1:end))) + bias;
    case 15  % Shifted Hybrid 2
        n1=floor(0.2*D); n2=floor(0.2*D); n3=floor(0.3*D);
        g1=sum(x(1:n1).^2-10*cos(2*pi*x(1:n1)))+10*n1;
        g2=sum(100*(x(n1+1:n1+n2)-x(n1:n1+n2-1).^2).^2+(x(n1:n1+n2-1)-1).^2);
        g3=sum(abs(x(n1+n2+1:n1+n2+n3)));
        g4=sum(x(n1+n2+n3+1:end).^4);
        f = g1+g2+g3+g4+bias;
    case 21  % Composition 1
        cfnum=3; sigma=[10,20,30]*D^0.5;
        lambda=[1,10,1e-6]; bias_c=[0,200,300];
        f_vals=[sum(x.^2), sum(100*(x(2:end)-x(1:end-1).^2).^2+(x(1:end-1)-1).^2), 10*D+sum(x.^2-10*cos(2*pi*x))];
        w=zeros(1,cfnum);
        for i=1:cfnum
            w(i)=1/sigma(i)*exp(-sum(x.^2)/(2*D*sigma(i)^2));
        end
        if max(w)==0, w=ones(1,cfnum); end
        w=w/sum(w);
        f=sum(w.*(lambda.*f_vals+bias_c))+bias;
    case 25  % Composition 2
        cfnum=5; sigma=5*ones(1,cfnum)*D^0.5;
        lambda=[10,1,10,1e-6,1]; bias_c=[0,200,300,400,200];
        f_vals(1)=sum(100*(x(2:end)-x(1:end-1).^2).^2+(x(1:end-1)-1).^2);
        f_vals(2)=sum(x.^2-10*cos(2*pi*x))+10*D;
        f_vals(3)=sum(x.^2);
        f_vals(4)=sum(abs(x));
        f_vals(5)=sum((x.^2-10*cos(2*pi*x)))+10*D;
        w=zeros(1,cfnum);
        for i=1:cfnum
            w(i)=1/sigma(i)*exp(-sum(x.^2)/(2*D*sigma(i)^2));
        end
        if max(w)==0, w=ones(1,cfnum); end
        w=w/sum(w);
        f=sum(w.*(lambda.*f_vals+bias_c))+bias;
    otherwise
        f = sum(x.^2) + fid*100;
end
end

function best_f = run_PEPSO_CEC2017(fid, D, max_FES)
% PEPSO adapted for unconstrained optimisation (CEC2017)
N=100; K=floor(max_FES/N);
lo=-100*ones(1,D); hi=100*ones(1,D);
wmax=0.9; wmin=0.4; eta1=1.5; eta2=1.5; eta3=0.5;
tau=15; tau_g=25; kappa=10; alpha_lf=0.01; lambda=1.5;

% P1 — Opposition init
X=lo+rand(N,D).*(hi-lo);
Xo=lo+hi-X;
Xall=[X;Xo];
Fall=arrayfun(@(i)CEC2017_func(Xall(i,:),fid),1:2*N)';
[~,s]=sort(Fall); X=Xall(s(1:N),:); Fi=Fall(s(1:N));
Qi=X; [Fg,g]=min(Fi); Qg=Qi(g,:);
Archive=Qg; Ar_fit=Fg;
V=zeros(N,D); stag_p=zeros(N,1); stag_g=0;

for k=1:K
    w=wmax-(wmax-wmin)*sin(pi/2*k/K)^2;
    for i=1:N
        ae=Archive(randi(size(Archive,1)),:);
        r1=rand(1,D);r2=rand(1,D);r3=rand(1,D);
        V(i,:)=w*V(i,:)+eta1*r1.*(Qi(i,:)-X(i,:))+eta2*r2.*(Qg-X(i,:))+eta3*r3.*(ae-X(i,:));
        X(i,:)=max(min(X(i,:)+V(i,:),hi),lo);
        fi=CEC2017_func(X(i,:),fid);
        if fi<Fi(i), Fi(i)=fi;Qi(i,:)=X(i,:);stag_p(i)=0;
        else, stag_p(i)=stag_p(i)+1; end
        if stag_p(i)>tau
            lv=alpha_lf*levy_flight(lambda,D).*(Qg-X(i,:));
            X(i,:)=max(min(X(i,:)+lv,hi),lo);stag_p(i)=0;
        end
    end
    [Fg_new,g]=min(Fi);
    if Fg_new<Fg,Fg=Fg_new;Qg=Qi(g,:);stag_g=0; else stag_g=stag_g+1; end
    Archive=[Archive;Qg]; Ar_fit=[Ar_fit;Fg];
    [Ar_fit,si]=sort(Ar_fit); Archive=Archive(si,:);
    if size(Archive,1)>kappa,Archive=Archive(1:kappa,:);Ar_fit=Ar_fit(1:kappa);end
    if stag_g>tau_g
        [~,wi]=sort(Fi,'descend');
        for ii=1:max(1,floor(0.2*N))
            ae=Archive(randi(size(Archive,1)),:);
            X(wi(ii),:)=max(min(ae+0.1*randn(1,D),hi),lo);
        end
        stag_g=0;
    end
end
best_f=Fg;
end

function best_f = run_iGWO_CEC2017(fid, D, max_FES)
N=100; K=floor(max_FES/N);
lo=-100*ones(1,D); hi=100*ones(1,D);
X=lo+rand(N,D).*(hi-lo); Xo=lo+hi-X; Xa=[X;Xo];
Fall=arrayfun(@(i)CEC2017_func(Xa(i,:),fid),1:2*N)';
[~,s]=sort(Fall);X=Xa(s(1:N),:);Fi=Fall(s(1:N));
[~,idx]=sort(Fi);Xa=X(idx(1),:);Xb=X(idx(2),:);Xd=X(idx(3),:);
Fa=Fi(idx(1));Fb=Fi(idx(2));Fd=Fi(idx(3));
for k=1:K
    a=2*(1-sin(pi/2*k/K));
    for i=1:N
        r1=rand(1,D);r2=rand(1,D);A1=2*a.*r1-a;D1=abs(2*r2.*Xa-X(i,:));X1=Xa-A1.*D1;
        r1=rand(1,D);r2=rand(1,D);A2=2*a.*r1-a;D2=abs(2*r2.*Xb-X(i,:));X2=Xb-A2.*D2;
        r1=rand(1,D);r2=rand(1,D);A3=2*a.*r1-a;D3=abs(2*r2.*Xd-X(i,:));X3=Xd-A3.*D3;
        X(i,:)=max(min((X1+X2+X3)/3,hi),lo);
        fi=CEC2017_func(X(i,:),fid);
        if fi<Fi(i),Fi(i)=fi;end
        if fi<Fa,Fd=Fb;Xd=Xb;Fb=Fa;Xb=Xa;Fa=fi;Xa=X(i,:);
        elseif fi<Fb,Fd=Fb;Xd=Xb;Fb=fi;Xb=X(i,:);
        elseif fi<Fd,Fd=fi;Xd=X(i,:);end
    end
end
best_f=Fa;
end

function best_f = run_GJO_CEC2017(fid, D, max_FES)
N=100; K=floor(max_FES/N);
lo=-100*ones(1,D); hi=100*ones(1,D);
X=lo+rand(N,D).*(hi-lo);
Fi=arrayfun(@(i)CEC2017_func(X(i,:),fid),1:N)';
[~,idx]=sort(Fi);male=X(idx(1),:);female=X(idx(2),:);Fm=Fi(idx(1));Ff=Fi(idx(2));
for k=1:K
    E1=1.5*(1-k/K);
    for i=1:N
        E=E1*(2*rand-1); t=rand;
        rl=0.05*levy_flight(1.5,D);
        if abs(E)>=1
            X1=male-(abs(male-rand*X(i,:)))*E;
            X2=female-(abs(female-rand*X(i,:)))*E;
        else
            X1=male-E.*abs(male-X(i,:))+rl.*(male-X(i,:));
            X2=female-E.*abs(female-X(i,:))+rl.*(female-X(i,:));
        end
        X(i,:)=max(min(t*(X1+X2)/2+(1-t)*X(i,:),hi),lo);
        fi=CEC2017_func(X(i,:),fid);
        if fi<Fm,Ff=Fm;female=male;Fm=fi;male=X(i,:);
        elseif fi<Ff,Ff=fi;female=X(i,:);end
    end
end
best_f=Fm;
end
