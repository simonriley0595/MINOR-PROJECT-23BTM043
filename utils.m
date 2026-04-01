function L = levy_flight(lambda, D)
%LEVY_FLIGHT  Sample a D-dimensional Lévy step via Mantegna algorithm
%  (Equations 14–15 of the paper)
%
%  lambda  : tail exponent (paper uses 1.5)
%  D       : dimensionality
%  L       : 1 x D Lévy sample

% Eq. 15 — sigma_u
num   = gamma(1 + lambda) * sin(pi * lambda / 2);
denom = gamma((1 + lambda)/2) * lambda * 2^((lambda-1)/2);
sigma_u = (num / denom)^(1/lambda);

% Eq. 14 — Mantegna's algorithm
u = sigma_u * randn(1, D);
v = randn(1, D);

L = u ./ (abs(v).^(1/lambda));
end

% =========================================================

function [DEM, info] = generate_DEM(scenario)
%GENERATE_DEM  Synthetic DEM for the 8 benchmark scenarios
%  In a real study, load the Christmas Island LiDAR data here.
%  Here we generate a plausible synthetic terrain that matches
%  the scenario's described complexity.

Nx = 100; Ny = 100;
info.Nx = Nx; info.Ny = Ny; info.res = 1;

[X, Y] = meshgrid(1:Nx, 1:Ny);

switch scenario
    case {1, 2}  % Flat terrain
        DEM = 5 + 2*sin(X/20) + 2*cos(Y/20);

    case {3, 4}  % Flat with medium obstacles
        DEM = 5 + 3*sin(X/15) + 3*cos(Y/15);

    case {5, 6}  % Hilly terrain
        DEM = 10 + 8*sin(X/12).*cos(Y/12) + ...
              5*sin(X/8 + Y/6);

    case {7, 8}  % Hilly high complexity
        DEM = 10 + 15*sin(X/10).*cos(Y/10) + ...
              8*sin(X/6).*sin(Y/7) + ...
              5*cos(X/4 + Y/5);
    otherwise
        DEM = zeros(Ny, Nx);
end

DEM = max(DEM, 0);   % no negative elevation
end

% =========================================================

function obstacles = generate_obstacles(scenario, dem_info)
%GENERATE_OBSTACLES  Return cylindrical obstacle structs
%  Each obstacle: x, y, R (radius), H (height), S, D (safety/danger dist)

S_dist = 3;   % safety buffer
D_dist = 8;   % danger zone

Nx = dem_info.Nx; Ny = dem_info.Ny;

switch scenario
    case {1, 2}   % 3 obstacles
        raw = [25,25,5,40; 50,50,6,45; 75,75,5,40];
    case {3, 4}   % 5 obstacles
        raw = [20,20,5,40; 40,60,6,45; 60,30,5,40; 70,70,7,50; 50,80,5,40];
    case {5, 6}   % 4 obstacles, hilly
        raw = [20,20,6,50; 50,40,7,55; 70,60,6,50; 40,75,5,45];
    case {7, 8}   % 6 obstacles, hilly high complexity
        raw = [15,15,7,55; 35,55,8,60; 55,25,7,55; ...
               65,65,8,60; 80,40,6,50; 25,80,7,55];
    otherwise
        raw = [];
end

obstacles = struct('x',{}, 'y',{}, 'R',{}, 'H',{}, 'S',{}, 'D',{});
for k = 1:size(raw,1)
    obstacles(k).x = raw(k,1);
    obstacles(k).y = raw(k,2);
    obstacles(k).R = raw(k,3);
    obstacles(k).H = raw(k,4);
    obstacles(k).S = S_dist;
    obstacles(k).D = D_dist;
end
end

% =========================================================

function visualise_results(path, DEM, dem_info, obstacles, conv_curve, P_start, P_end)
%VISUALISE_RESULTS  3-D terrain + path + convergence curve

figure('Name','PEPSO UAV Path Planning','Position',[100 100 1200 500]);

%--- Left panel: 3-D path ---------------------------------
subplot(1,2,1); hold on; grid on; axis equal;
title('PEPSO Optimal UAV Path','FontSize',13,'FontWeight','bold');
xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');

% Surface plot
[Xg, Yg] = meshgrid(1:dem_info.Nx, 1:dem_info.Ny);
surf(Xg, Yg, DEM, 'EdgeColor','none','FaceAlpha',0.6);
colormap(gca, 'terrain'); colorbar;

% Cylindrical obstacles
theta_c = linspace(0, 2*pi, 30);
for k = 1:length(obstacles)
    obs = obstacles(k);
    xc = obs.x + obs.R * cos(theta_c);
    yc = obs.y + obs.R * sin(theta_c);
    for zz = linspace(0, obs.H, 10)
        plot3(xc, yc, zz*ones(size(xc)), 'r-', 'LineWidth',1);
    end
    % Cylinder fill
    [Xc,Yc,Zc] = cylinder(obs.R, 30);
    surf(Xc + obs.x, Yc + obs.y, Zc * obs.H, ...
         'FaceColor',[1 0.3 0.3],'FaceAlpha',0.4,'EdgeColor','none');
end

% UAV path
plot3(path(:,1), path(:,2), path(:,3), ...
      'b-o','LineWidth',2.5,'MarkerSize',6,'MarkerFaceColor','b');
plot3(P_start(1), P_start(2), P_start(3), ...
      'g^','MarkerSize',12,'MarkerFaceColor','g','DisplayName','Start');
plot3(P_end(1),   P_end(2),   P_end(3), ...
      'rs','MarkerSize',12,'MarkerFaceColor','r','DisplayName','End');
legend('Path','Start','End','Location','best');
view(45,30);

%--- Right panel: convergence curve -----------------------
subplot(1,2,2); hold on; grid on;
title('Convergence Curve — Scenario','FontSize',13,'FontWeight','bold');
xlabel('Iteration'); ylabel('Best Fitness');
plot(conv_curve,'b-','LineWidth',2);
xlim([1, length(conv_curve)]);
ylim([min(conv_curve)*0.95, conv_curve(1)*1.02]);
legend('PEPSO','Location','northeast');

sgtitle('PEPSO — Pitbull-Enhanced Particle Swarm Optimization', ...
        'FontSize',14,'FontWeight','bold');
end
