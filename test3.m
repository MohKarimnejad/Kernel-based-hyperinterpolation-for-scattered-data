clear; clc; close all

%% =========================================================================
%  TEST 3 — FRANKE FUNCTION ON AN L-SHAPED DOMAIN  (dim = 2)
%
%  Omega = [0,1]^2 \ (1/2,1]^2  (non-tensor domain, |Omega| = 3/4).
%  No standard cubature is used: the kernel AND the polynomial methods build
%  their positive cubature rule with the same Algorithm 2 (Backus-Gilbert on
%  a nested Halton sequence in Omega, reduced exactness on (V + 1) x 1).
%  The comparison between kernel and polynomial spaces is therefore made
%  with the same cubature construction and the same type of nodes.
%
%  Methods:
%     (A) Kernel interpolation at X                 (n function values)
%     (B) Kernel least squares, unweighted, at Z    (M function values)
%     (C) Kernel Hyper Relaxed, formula (7)         (M function values)
%     (D) Polynomial Hyper Relaxed, formula (7)     (M_p function values),
%         tensor Legendre basis of total degree q, n_p = (q+1)(q+2)/2
%
%  Hyper Relaxed: formula (7) with an L2(Omega)-orthonormal basis v = T*C,
%  C'*G*C = I, from the eigendecomposition of the QMC Gram matrix G on the
%  L-shape (eigenvalues <= tau_G * lambda_max discarded, m = dimension
%  kept). The same treatment is used for kernels and polynomials: the
%  Legendre basis is orthonormal on the box, not on Omega.
%  Moments and G are computed by QMC on the first L Halton points in Omega.
%  Interpolation: Cholesky. Unweighted LS: economy QR.
%  Figures: RMSE vs number of function evaluations, Lebesgue constant.
%  Fixed shape parameter ep for all n and all kernels.
%  Figure for the largest n: centres X and cubature nodes Z (reduced
%  exactness) for each kernel. Note that X and Z are both taken from the
%  same nested Halton sequence in Omega, so X is contained in Z.
%  Output: figures, CSV tables and .mat file in test3_results/.
% =========================================================================
addpath('functions')

%% -------------------------------------------------------------------------
%  PARAMETERS
% -------------------------------------------------------------------------
dim  = 2;
Dom  = domain_Lshape();

rbf_names = ["LMatern", "QMatern"];
tau_vec   = [5/2, 7/2];          % d = 2: tau = nu + d/2

ep = 4;                          % fixed shape parameter (Reviewer 2, point 9)
tau_G = 1e-12;                   % relative eigenvalue truncation of G

n_ctrsVec = [80, 105, 140, 180, 240, 300, 380, 460, 560, 680, 800, 1000, 1200];
q_vec     = [11, 13, 16, 19, 22, 26, 30, 34, 38, 43, 47];   % n_p = 78 ... 1176
n_poly    = (q_vec + 1) .* (q_vec + 2) / 2;

L_qmc = 1e5;                     % QMC points for the moments
N_box = 4e5;                     % Halton points in the bounding box

fig_tag = 'test3';
out_dir = 'test3_results';       % figures, CSV tables and .mat file
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% -------------------------------------------------------------------------
%  Nested Halton sequence in Omega, test and Lebesgue grids
% -------------------------------------------------------------------------
H     = halton_domain(Dom, N_box);      % nodes, centres and QMC points
Xq    = H(1:L_qmc, :);
nodes = @(N) H(1:N, :);

f = @(x) franke(x(:,1), x(:,2));

[G1, G2] = meshgrid(linspace(0, 1, 200));
X_test   = [G1(:), G2(:)];  X_test = X_test(Dom.inside(X_test), :);
f_test   = f(X_test);

[G1, G2] = meshgrid(linspace(0, 1, 60));
X_leb    = [G1(:), G2(:)];  X_leb = X_leb(Dom.inside(X_leb), :);

%% -------------------------------------------------------------------------
%  STORAGE
% -------------------------------------------------------------------------
nk = numel(rbf_names);
nn = numel(n_ctrsVec);
nq = numel(q_vec);

rms_interp = zeros(nk, nn);  rms_uls = zeros(nk, nn);  rms_red = zeros(nk, nn);
leb_interp = zeros(nk, nn);  leb_uls = zeros(nk, nn);  leb_red = zeros(nk, nn);
M_red = zeros(nk, nn);
m_rel = zeros(nk, nn);          % dimension of the L2-orthonormal basis
diag_red = cell(nk, nn);      % cubature diagnostics, kernel (Reviewer 2, point 7)
X_final = cell(1, nk);  Z_final = cell(1, nk);  w_final = cell(1, nk);   % largest n

rms_poly = zeros(1, nq); leb_poly = zeros(1, nq);
M_poly   = zeros(1, nq);  m_poly = zeros(1, nq);
diag_poly = cell(1, nq);     % cubature diagnostics, polynomial

%% =========================================================================
%  (D) POLYNOMIAL HYPER RELAXED, FORMULA (7)
% =========================================================================
fprintf('=== Polynomial hyperinterpolation on %s ===\n', Dom.name);
for qi = 1:nq
    q    = q_vec(qi);
    Pfun = @(X) legendre_basis_2d(X, q, Dom.box);

    % moments: the basis contains the constant, so drop the leading |Omega|
    [y, err_qmc, G] = moment_domain(Pfun, Xq, Dom.meas);
    y = y(2:end);

    opts       = cf_opts(err_qmc);
    opts.nodes = nodes;
    opts.gen   = @(X) Pfun(X)';
    opts.N_max = size(H, 1);

    [Z, w, info] = getCF(2 * n_poly(qi), Dom.meas, y, opts);

    VZ = Pfun(Z);
    [C_L2, m_poly(qi)] = l2_orthonormal_coeffs(G, tau_G);
    [a, leb_poly(qi)]  = hyper_relaxed(VZ, w, f(Z), C_L2, Pfun(X_leb));

    rms_poly(qi)  = rmse(Pfun(X_test) * a, f_test);
    M_poly(qi)    = numel(w);
    diag_poly{1, qi} = cf_diagnostics(info, VZ, w, G, Pfun(X_test));

    fprintf('  q = %2d  n_p = %4d  M = %5d  m = %4d  |  RMSE = %.3e  Leb = %.2f\n', ...
        q, n_poly(qi), M_poly(qi), m_poly(qi), rms_poly(qi), leb_poly(qi));
end

%% =========================================================================
%  KERNEL METHODS
% =========================================================================
for k = 1:nk
    rbf_name = rbf_names(k);
    rbf      = select_rbf(rbf_name);
    ker      = @(x, y) rbf(pdist2(x, y), ep);

    fprintf('\n=== Kernel: %s | ep = %.2f | tau = %.2f ===\n', rbf_name, ep, tau_vec(k));

    for idx = 1:nn
        n_ctrs = n_ctrsVec(idx);
        x_ctrs = H(1:n_ctrs, :);                 % Halton centres in Omega
        Kfun   = @(X) ker(X, x_ctrs);

        K_test = Kfun(X_test);
        K_leb  = Kfun(X_leb);

        % ---- reduced-exactness cubature (shared by (B) and (C)) ---------
        [y, err_qmc, G] = moment_domain(Kfun, Xq, Dom.meas);

        opts       = cf_opts(err_qmc);
        opts.nodes = nodes;
        opts.gen   = @(X) [ones(size(X,1), 1), Kfun(X)]';
        opts.N_max = size(H, 1);

        [Z, w, info] = getCF(2 * (n_ctrs + 1), Dom.meas, y, opts);

        VZ = Kfun(Z);  yZ = f(Z);
        if idx == nn
            X_final{k} = x_ctrs;  Z_final{k} = Z;  w_final{k} = w;
        end
        M_red(k, idx)    = numel(w);
        diag_red{k, idx} = cf_diagnostics(info, VZ, w, G, K_test);

        % ---- (A) interpolation at X -------------------------------------
        K_XX = ker(x_ctrs, x_ctrs);
        [L_X, flag_X] = chol(K_XX, 'lower');
        if flag_X ~= 0
            warning('K(X,X) not SPD at n = %d', n_ctrs);
            a_i = K_XX \ f(x_ctrs);   Phi_leb = (K_XX \ K_leb')';
        else
            a_i = L_X' \ (L_X \ f(x_ctrs));   Phi_leb = (L_X' \ (L_X \ K_leb'))';
        end
        rms_interp(k, idx)  = rmse(K_test * a_i, f_test);
        leb_interp(k, idx)  = max(sum(abs(Phi_leb), 2));

        % ---- (B) unweighted least squares at Z --------------------------
        W_u = eye(numel(w));
        a_u = LS_stable_solver(W_u, VZ, yZ);
        rms_uls(k, idx)  = rmse(K_test * a_u, f_test);
        leb_uls(k, idx)  = leb_const(K_leb, VZ, W_u);

        % ---- (C) Hyper Relaxed, formula (7) -----------------------------
        [C_L2, m_rel(k, idx)]     = l2_orthonormal_coeffs(G, tau_G);
        [a_r, leb_red(k, idx)]    = hyper_relaxed(VZ, w, yZ, C_L2, K_leb);
        rms_red(k, idx)  = rmse(K_test * a_r, f_test);

        fprintf('  n = %4d  M = %5d  m = %4d  |  RMSE: int %.2e  LS %.2e  relax %.2e  |  Leb relax %.2f\n', ...
            n_ctrs, M_red(k, idx), m_rel(k, idx), rms_interp(k, idx), rms_uls(k, idx), ...
            rms_red(k, idx), leb_red(k, idx));
    end
end

%% =========================================================================
%  PLOTTING
% =========================================================================
fig_id = 1;
C.interp = [0.47 0.67 0.19];  C.uls = [0.00 0.45 0.74];
C.red    = [0.93 0.69 0.13];  C.poly = [0.49 0.18 0.56];  C.ref = [0 0 0];

for k = 1:nk
    ttl = sprintf('%s kernel - %s domain', rbf_names(k), Dom.name);

    % ---- RMSE vs number of function evaluations (R2, point 10)
    figure(fig_id); clf; set(gcf, 'Color', 'w'); hold on;
    plot_series(n_ctrsVec,    rms_interp(k,:), '-^',  C.interp);
    plot_series(M_red(k,:),   rms_uls(k,:),    '-o',  C.uls);
    plot_series(M_red(k,:),   rms_red(k,:),    '-.d', C.red);
    plot_series(M_poly,       rms_poly,        '--s', C.poly);
    set(gca, 'XScale', 'log', 'YScale', 'log'); pub_axes(gca);
    xlabel('number of function evaluations', 'FontSize', 13, 'FontWeight', 'bold');
    ylabel('RMSE', 'FontSize', 13, 'FontWeight', 'bold');
    pub_legend(legend('Kernel interpolation (n)', 'Kernel LS (M)', ...
        'Kernel Hyper Relaxed (M)', 'Poly Hyper Relaxed (M_p)', 'Location', 'southwest'));
    title(['f_3 - RMSE vs function evaluations - ' ttl], 'FontSize', 12, 'FontWeight', 'bold');
    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;

    % ---- Lebesgue constant vs dimension ------------------------
    figure(fig_id); clf; set(gcf, 'Color', 'w'); hold on;
    plot_series(n_ctrsVec, leb_interp(k,:), '-^',  C.interp);
    plot_series(n_ctrsVec, leb_uls(k,:),    '-o',  C.uls);
    plot_series(n_ctrsVec, leb_red(k,:),    '-.d', C.red);
    plot_series(n_poly,    leb_poly,        '--s', C.poly);
    plot(n_ctrsVec, leb_interp(k,1) * (n_ctrsVec / n_ctrsVec(1)).^0.5, ...
        '-', 'Color', C.ref, 'LineWidth', 1.2);
    set(gca, 'XScale', 'log', 'YScale', 'log'); pub_axes(gca);
    xlabel('dimension n (kernel) / n_p (polynomial)', 'FontSize', 13, 'FontWeight', 'bold');
    ylabel('Lebesgue constant', 'FontSize', 13, 'FontWeight', 'bold');
    pub_legend(legend('Kernel interpolation', 'Kernel LS', 'Kernel Hyper Relaxed', ...
        'Poly Hyper Relaxed', 'Ref  n^{1/2}', 'Location', 'northwest'));
    title(['f_3 - Lebesgue constant - ' ttl], 'FontSize', 12, 'FontWeight', 'bold');
    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;

end

%% =========================================================================
%  CENTRES AND CUBATURE NODES FOR THE LARGEST n
% =========================================================================
Lx = [0 1 1 0.5 0.5 0 0];  Ly = [0 0 0.5 0.5 1 1 0];   % boundary of the L-shape
for k = 1:nk
    figure(fig_id); clf; set(gcf, 'Color', 'w'); hold on;
    plot(Lx, Ly, 'k-', 'LineWidth', 1.5);
    plot(Z_final{k}(:,1), Z_final{k}(:,2), '.', 'Color', C.uls, 'MarkerSize', 6);
    plot(X_final{k}(:,1), X_final{k}(:,2), 'o', 'Color', C.interp, ...
        'MarkerSize', 4, 'LineWidth', 1.0);
    axis equal; axis([0 1 0 1]); pub_axes(gca);
    xlabel('x_1', 'FontSize', 13, 'FontWeight', 'bold');
    ylabel('x_2', 'FontSize', 13, 'FontWeight', 'bold');
    pub_legend(legend('\partial\Omega', sprintf('cubature nodes Z  (M = %d)', size(Z_final{k},1)), ...
        sprintf('centres X  (n = %d)', size(X_final{k},1)), 'Location', 'northeast'));
    title(sprintf('Centres and cubature nodes (reduced exactness) - %s kernel', rbf_names(k)), ...
        'FontSize', 12, 'FontWeight', 'bold');
    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;
end

fprintf('\nDone. %d figures saved.\n', fig_id - 1);
print_cf_diagnostics(diag_red, rbf_names, n_ctrsVec, ...
    sprintf('kernel, reduced exactness, ep = %g', ep), ...
    fullfile(out_dir, 'cubature_diagnostics_kernel_red.csv'));
print_cf_diagnostics(diag_poly, "Poly", n_poly, ...
    'polynomial, reduced exactness (n = n_p)', ...
    fullfile(out_dir, 'cubature_diagnostics_poly_red.csv'));
T_m = array2table([n_ctrsVec(:), M_red', m_rel'], 'VariableNames', ...
    ['n', strcat('M_', cellstr(rbf_names)), strcat('m_', cellstr(rbf_names))]);
writetable(T_m, fullfile(out_dir, 'l2_basis_dimension_kernel.csv'));
T_mp = array2table([q_vec(:), n_poly(:), M_poly(:), m_poly(:)], 'VariableNames', ...
    {'q', 'n_p', 'M_p', 'm_p'});
writetable(T_mp, fullfile(out_dir, 'l2_basis_dimension_poly.csv'));
save(fullfile(out_dir, 'diagnostics_test3.mat'), 'diag_red', 'diag_poly', ...
    'n_ctrsVec', 'q_vec', 'n_poly', 'rbf_names', 'ep', 'tau_G', ...
    'M_red', 'm_rel', 'M_poly', 'm_poly');

%% =========================================================================
%  LOCAL FUNCTIONS
% =========================================================================
function plot_series(x, y, style, col)
    plot(x, y, style, 'Color', col, 'LineWidth', 1.8, 'MarkerSize', 6, ...
        'MarkerFaceColor', col);
end

function pub_axes(ax)
    set(ax, 'FontSize', 13, 'FontWeight', 'bold', 'LineWidth', 1.5, ...
        'TickLength', [0.015 0.025], 'TickDir', 'out', 'Box', 'on', ...
        'Color', 'w', 'XColor', 'k', 'YColor', 'k');
end

function pub_legend(lg)
    set(lg, 'Color', 'w', 'EdgeColor', 'k', 'TextColor', 'k', 'FontSize', 9.5, ...
        'FontWeight', 'normal', 'LineWidth', 1, 'Interpreter', 'tex');
end

function v = franke(x, y)
% Standard Franke function on [0,1]^2 (vectorized).
    v =  0.75 * exp( -((9*x - 2).^2 + (9*y - 2).^2) / 4 ) ...
       + 0.75 * exp( -((9*x + 1).^2) / 49 - (9*y + 1) / 10 ) ...
       + 0.50 * exp( -((9*x - 7).^2 + (9*y - 3).^2) / 4 ) ...
       - 0.20 * exp( -( 9*x - 4).^2 - (9*y - 7).^2 );
end
