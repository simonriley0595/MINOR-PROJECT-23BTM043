function path = spherical_to_cartesian(Omega, n, P_start, P_end)
%SPHERICAL_TO_CARTESIAN  Recover 3-D waypoints from spherical encoding
%  Equations 7–9 of the paper.
%
%  Omega   : 1 x 3n  [rho1,psi1,phi1, rho2,psi2,phi2, ...]
%  n       : number of intermediate waypoints
%  P_start : [xs ys zs]
%  P_end   : [xe ye ze]
%
%  path    : (n+2) x 3  — includes start and end

path = zeros(n+2, 3);
path(1,:) = P_start;

Omega_r = reshape(Omega, 3, n)';   % n x 3  [rho, psi, phi]

for j = 1:n
    rho = Omega_r(j,1);
    psi = Omega_r(j,2);
    phi = Omega_r(j,3);

    % Eqs. 7–9
    path(j+1, 1) = path(j, 1) + rho * sin(psi) * cos(phi);
    path(j+1, 2) = path(j, 2) + rho * sin(psi) * sin(phi);
    path(j+1, 3) = path(j, 3) + rho * cos(psi);
end

path(end,:) = P_end;
end

% =========================================================

function F = cost_function(path, DEM, dem_info, obstacles, p)
%COST_FUNCTION  Multi-term composite cost (Eq. 2)
%  F = b1*F1 + b2*F2 + b3*F3 + b4*F4

b = p.b;   % [b1 b2 b3 b4]
n_pts = size(path, 1);

% ---- F1: Path Length (Eq. 3) ----------------------------
F1 = 0;
for j = 1:n_pts-1
    F1 = F1 + norm(path(j+1,:) - path(j,:));
end

% ---- F2: Obstacle / Threat Cost (Eq. 4) -----------------
F2 = 0;
for j = 1:n_pts
    for k = 1:length(obstacles)
        obs = obstacles(k);
        dx  = path(j,1) - obs.x;
        dy  = path(j,2) - obs.y;
        dk  = sqrt(dx^2 + dy^2);   % horizontal distance to cylinder axis

        S = obs.S;   % safety distance
        D_obs = obs.D; % danger distance
        Rk = obs.R;  % cylinder radius

        outer = S + D_obs + Rk;

        if dk <= Rk   % collision
            F2 = F2 + 1e6;
        elseif dk <= outer
            F2 = F2 + (outer - dk);
        end
        % else: safe zone, no penalty
    end
end

% ---- F3: Altitude Cost (Eq. 5) --------------------------
F3 = 0;
hopt = (p.hmax + p.hmin) / 2;
for j = 1:n_pts
    zi = path(j, 3);
    % Also check against DEM ground
    xi = max(1, min(dem_info.Nx, round(path(j,1))));
    yi = max(1, min(dem_info.Ny, round(path(j,2))));
    z_ground = DEM(yi, xi);

    if zi < p.hmin || zi > p.hmax || zi < z_ground + 5
        F3 = F3 + 1e6;
    else
        F3 = F3 + abs(zi - hopt);
    end
end

% ---- F4: Smoothness Cost (Eq. 6) ------------------------
F4 = 0;
a1 = 0.5; a2 = 0.5;
for j = 2:n_pts-1
    v1 = path(j,:)   - path(j-1,:);
    v2 = path(j+1,:) - path(j,:);

    % Turning angle in horizontal plane
    phi_j = atan2(v2(2), v2(1)) - atan2(v1(2), v1(1));
    phi_j = abs(wrapToPi(phi_j));

    % Climb angle change
    psi_j   = atan2(v1(3), norm(v1(1:2)));
    psi_j1  = atan2(v2(3), norm(v2(1:2)));
    delta_psi = abs(psi_j1 - psi_j);

    F4 = F4 + a1 * phi_j + a2 * delta_psi;
end

% ---- Combined cost (Eq. 2) ------------------------------
F = b(1)*F1 + b(2)*F2 + b(3)*F3 + b(4)*F4;
end
