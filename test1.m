clear; clc; close all

%% =========================================================================
%  TEST 1 — f_1(x) = sin(2 pi x) + 0.5 sin(4 pi x)   (dim = 1)
%
%  Methods: kernel interpolation at X, unweighted least squares, kernel
%  hyperinterpolation with full and with reduced exactness.
%  Reduced exactness: two operators on the same cubature rule (Z, W):
%     - weighted least-squares solution of eq. (11)   (Algorithm 1, QR)
%     - relaxed hyperinterpolant, eq. (7), with an L2(Omega)-orthonormal
%       basis v = T*C, C'*G*C = I, where G is the L2 Gram matrix of the
%       translates (computed by QMC in moment.m; eigenvalues of G below
%       tau_G * lambda_max discarded)
%  Fixed shape parameter ep for all n and all kernels.
%  Coefficients and Lebesgue constants of the least-squares type methods are
%  computed with the economy QR of sqrt(W)*VZ (Algorithm 1; LS_stable_solver.m,
%  leb_const.m). The interpolation Lebesgue constant is computed from the
%  cardinal functions (Cholesky of K(X,X)).
%  Output: figures, CSV tables and .mat file in test1_results/.
% =========================================================================

%% -------------------------------------------------------------------------
%  PARAMETERS
% -------------------------------------------------------------------------
dim               = 1;
data_distribution = "Halton";

rbf_names = ["BMatern","LMatern", "QMatern"];
tau_vec   = [1, 2, 3];  %1D

n_ctrsVec = [20, 30, 45, 60, 80, 105, 140, 180, 200];

% Shape parameter: fixed, the same for all n and all kernels
% (setting of Corollary 2; Reviewer 2, point 9)
ep = 4;

tau_G = 1e-12;   % relative eigenvalue truncation of G for the L2-orthonormal basis
fig_tag = 'test1';
out_dir = 'test1_results';   % figures, CSV tables and .mat file
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% ------------------------------------------------------------------------
%  Test function and evaluation grids
% ------------------------------------------------------------------------
f = @(x) sin(2*pi*x) + 0.5*sin(4*pi*x);

n_test = 300;
X_test = get_ctrs(n_test, "Uniform", dim);
f_test = f(X_test);

n_leb = 1000;
X_leb = linspace(0, 1, n_leb)';

% Nested Halton sequence on [0,1] for the cubature nodes (Algorithm 2)
H_nodes = haltonseq(1e5, dim);
nodes   = @(N) H_nodes(1:N, :);

%% -------------------------------------------------------------------------
%  STORAGE  —  2D: (kernel x n)
% -------------------------------------------------------------------------
nk = length(rbf_names);
nn = length(n_ctrsVec);

rms_interp     = zeros(nk, nn);
rms_uls        = zeros(nk, nn);
rms_hyper_full = zeros(nk, nn);
rms_hyper_red  = zeros(nk, nn);

cond_interp     = zeros(nk, nn);
cond_uls        = zeros(nk, nn);
cond_hyper_full = zeros(nk, nn);
cond_hyper_red  = zeros(nk, nn);

leb_interp     = zeros(nk, nn);
leb_uls        = zeros(nk, nn);
leb_hyper_full = zeros(nk, nn);
leb_hyper_red  = zeros(nk, nn);

rms_hyper_rel  = zeros(nk, nn);   % relaxed hyperinterpolant, eq. (7)
leb_hyper_rel  = zeros(nk, nn);
m_rel          = zeros(nk, nn);   % dimension of the L2-orthonormal basis

M_full_vec = zeros(nk, nn);
ep_used    = zeros(nk, nn);
diag_full = cell(nk, nn);   % cubature diagnostics (Reviewer 2, point 7)
diag_red  = cell(nk, nn);

%% -------------------------------------------------------------------------
%  MAIN LOOP
% -------------------------------------------------------------------------
for k = 1:nk

    rbf_name = rbf_names(k);
    rbf      = select_rbf(rbf_name);

    fprintf('\n=== Kernel: %s ===\n', rbf_name);

    for idx = 1:nn

        n_ctrs = n_ctrsVec(idx);
        x_ctrs = get_ctrs(n_ctrs, data_distribution, dim);

        ep_used(k, idx) = ep;

        ker = @(x, y) rbf(pdist2(x, y), ep);

        fprintf('  n = %3d  |  ep = %7.2f\n', n_ctrs, ep);

        % Shared cubature Z_full
        reduced_param = 0;
        [y, err_qmc, G] = moment(ker, x_ctrs, reduced_param);
        r_target = size(y, 1);
        N_init   = 10 * (n_ctrs + 1);
        meas     = 1;

        opts       = cf_opts(err_qmc);
        opts.nodes = nodes;
        opts.gen   = @(X) prod_basis(X, x_ctrs, ker, reduced_param);
        opts.N_max = size(H_nodes, 1);
        [Z_full, w_full, info] = getCF(N_init, meas, y, opts);

        M_full = length(w_full);
        M_full_vec(k, idx) = M_full;

        VZ_full  = ker(Z_full, x_ctrs);
        diag_full{k,idx} = cf_diagnostics(info, VZ_full, w_full, G, ker(X_test, x_ctrs));
        W_full   = diag(w_full);
        rhs_full = f(Z_full);

        K_leb_ctrs = ker(X_leb, x_ctrs);   % n_leb x n

        % ------------------------------------------------------------------
        %  (A) INTERPOLATION AT X  (Lebesgue unchanged — cardinal functions)
        % ------------------------------------------------------------------
        K_XX  = ker(x_ctrs, x_ctrs);
        f_X   = f(x_ctrs);

        [L_X, flag_X] = chol(K_XX, 'lower');
        if flag_X ~= 0
            warning('K(X,X) not SPD at n=%d, ep=%.2f — using backslash', n_ctrs, ep);
            a_interp    = K_XX \ f_X;
            Phi_leb_X   = (K_XX \ K_leb_ctrs')';
        else
            a_interp    = L_X' \ (L_X \ f_X);
            Phi_leb_X   = (L_X' \ (L_X \ K_leb_ctrs'))';
        end

        f_pred_interp        = ker(X_test, x_ctrs) * a_interp;
        rms_interp(k,idx)    = rmse(f_pred_interp, f_test);
        cond_interp(k,idx)   = cond(K_XX);
        leb_interp(k,idx)    = max(sum(abs(Phi_leb_X), 2));

        % ------------------------------------------------------------------
        %  (B) LEAST SQUARES  (unweighted, W = I)
        % ------------------------------------------------------------------
        W_uls  = eye(M_full);
        a_uls  = LS_stable_solver(W_uls, VZ_full, rhs_full);

        f_pred_uls      = ker(X_test, x_ctrs) * a_uls;
        rms_uls(k,idx)  = rmse(f_pred_uls, f_test);
        cond_uls(k,idx) = cond(VZ_full);
        leb_uls(k,idx) = leb_const(K_leb_ctrs, VZ_full, W_uls);

        % ------------------------------------------------------------------
        %  (C) HYPERINTERPOLATION — FULL EXACTNESS
        % ------------------------------------------------------------------
        a_full = LS_stable_solver(W_full, VZ_full, rhs_full);

        f_pred_hf             = ker(X_test, x_ctrs) * a_full;
        rms_hyper_full(k,idx) = rmse(f_pred_hf, f_test);
        cond_hyper_full(k,idx)= cond(sqrt(W_full) * VZ_full);
        leb_hyper_full(k,idx) = leb_const(K_leb_ctrs, VZ_full, W_full);

        % ------------------------------------------------------------------
        %  (D) HYPERINTERPOLATION — REDUCED EXACTNESS
        % ------------------------------------------------------------------
        reduced_param = 1;
        [y_red, err_qmc, G] = moment(ker, x_ctrs, reduced_param);
        r_red    = size(y_red, 1);
        N_init_r = 2 * (n_ctrs + 1);

        opts       = cf_opts(err_qmc);
        opts.nodes = nodes;
        opts.gen   = @(X) prod_basis(X, x_ctrs, ker, reduced_param);
        opts.N_max = size(H_nodes, 1);
        [Z_red, w_red, info] = getCF(N_init_r, meas, y_red, opts);

        VZ_red  = ker(Z_red, x_ctrs);
        diag_red{k,idx} = cf_diagnostics(info, VZ_red, w_red, G, ker(X_test, x_ctrs));
        W_red   = diag(w_red);
        rhs_red = f(Z_red);

        a_red = LS_stable_solver(W_red, VZ_red, rhs_red);

        f_pred_hr            = ker(X_test, x_ctrs) * a_red;
        rms_hyper_red(k,idx) = rmse(f_pred_hr, f_test);
        cond_hyper_red(k,idx)= cond(sqrt(W_red) * VZ_red);
        leb_hyper_red(k,idx) = leb_const(K_leb_ctrs, VZ_red, W_red);

        % ------------------------------------------------------------------
        %  (E) RELAXED HYPERINTERPOLANT, eq. (7) — same rule (Z_red, w_red)
        %      L2-orthonormal basis v = T*C from the QMC Gram matrix G
        % ------------------------------------------------------------------
        [C_L2, m_rel(k,idx)] = l2_orthonormal_coeffs(G, tau_G);
        [a_rel, leb_hyper_rel(k,idx)] = hyper_relaxed(VZ_red, w_red, rhs_red, ...
            C_L2, K_leb_ctrs);

        rms_hyper_rel(k,idx) = rmse(ker(X_test, x_ctrs) * a_rel, f_test);

        fprintf('    M_full = %d  |  M_red = %d  |  m (L2 basis) = %d\n', ...
            M_full, length(w_red), m_rel(k,idx));

    end % n loop
end % kernel loop

%% =========================================================================
%  PLOTTING
% =========================================================================
fig_id    = 1;
achor_idx = 2;

col_interp = [0.47 0.67 0.19];
col_uls    = [0.00 0.45 0.74];
col_full   = [0.85 0.33 0.10];
col_red    = [0.93 0.69 0.13];
col_rel    = [0.64 0.08 0.18];
col_ref1   = [0.00 0.00 0.00];

    function pub_axes(ax)
        set(ax, 'FontSize',13,'FontWeight','bold','LineWidth',1.5, ...
            'TickLength',[0.015 0.025],'TickDir','out','Box','on', ...
            'Color','w','XColor','k','YColor','k', ...
            'GridAlpha',0.25,'MinorGridAlpha',0.12);
        set(get(ax,'Parent'),'Color','w');
    end
    function pub_legend(lg)
        set(lg,'Color','w','EdgeColor','k','TextColor','k', 'FontSize',9.5, ...
            'FontWeight','normal','LineWidth',1,'Interpreter','tex');
    end

% =========================================================================
%  BLOCK I — CONDITION NUMBER vs n
% =========================================================================
for k = 1:nk
    figure(fig_id); clf; set(gcf,'Color','w'); hold on;
    plot(n_ctrsVec, cond_interp(k,:), '-^',  'Color',col_interp,'LineWidth', ...
        1.8,'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(n_ctrsVec, cond_uls(k,:), '-o',  'Color',col_uls,   'LineWidth', ...
        1.8,'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(n_ctrsVec, cond_hyper_full(k,:), '--s', 'Color',col_full,  'LineWidth', ...
        1.8,'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(n_ctrsVec, cond_hyper_red(k,:), '-.d', 'Color',col_red,   'LineWidth', ...
        1.8,'MarkerSize',6,'MarkerFaceColor',col_red);
    set(gca, 'YScale', 'log'); pub_axes(gca);

    xlabel('n','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('Condition Number (log scale)','FontSize',14,'FontWeight', ...
        'bold','Color','k');

    lg = legend('Interpolation','Least Squares','Hyper Full','Hyper Reduced', ...
        'Location','northwest');
    pub_legend(lg);

    title(sprintf('f_1 - Condition Number - %s kernel - %s points', rbf_names(k), ...
        data_distribution),'FontSize',12,'FontWeight','bold','Color','k');
    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;
end

% =========================================================================
%  BLOCK II — RMSE log-log + empirical slopes
% =========================================================================
for k = 1:nk
    tau = tau_vec(k);
    slope_theory = -(tau - 0.5);   % Eq.(25), d=1

    figure(fig_id); clf; set(gcf,'Color','w'); hold on;

    rmse_i  = rms_interp(k,:);
    rmse_u  = rms_uls(k,:);
    rmse_hf = rms_hyper_full(k,:);
    rmse_hr = rms_hyper_red(k,:);
    rmse_hx = rms_hyper_rel(k,:);

    plot(n_ctrsVec, rmse_i,  '-^',  'Color',col_interp,'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(n_ctrsVec, rmse_u,  '-o',  'Color',col_uls,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(n_ctrsVec, rmse_hf, '--s', 'Color',col_full,  'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(n_ctrsVec, rmse_hr, '-.d', 'Color',col_red,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_red);
    plot(n_ctrsVec, rmse_hx, ':p',  'Color',col_rel,   'LineWidth',1.8, ...
        'MarkerSize',7,'MarkerFaceColor',col_rel);

    log_n_asym = log(n_ctrsVec(achor_idx:end)');
    slope_i    = fit_slope(log_n_asym, log(rmse_i(achor_idx:end)'));
    slope_u    = fit_slope(log_n_asym, log(rmse_u(achor_idx:end)'));
    slope_hf   = fit_slope(log_n_asym, log(rmse_hf(achor_idx:end)'));
    slope_hr   = fit_slope(log_n_asym, log(rmse_hr(achor_idx:end)'));
    slope_hx   = fit_slope(log_n_asym, log(rmse_hx(achor_idx:end)'));

    n_anchor  = n_ctrsVec(achor_idx);
    n_ref_vec = logspace(log10(n_anchor), log10(n_ctrsVec(end)), 60);
    ref_line  = rmse_hf(achor_idx) * (n_ref_vec / n_anchor).^slope_theory;
    plot(n_ref_vec, ref_line, '-', 'Color',col_ref1, 'LineWidth',1.2);

    set(gca, 'XScale','log', 'YScale','log'); pub_axes(gca);
    xlabel('n (log scale)','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('RMSE (log scale)','FontSize',14,'FontWeight','bold','Color','k');

    leg1 = sprintf('Interpolation  O(n^{%.2f})', slope_i);
    leg2 = sprintf('Least Squares  O(n^{%.2f})', slope_u);
    leg3 = sprintf('Hyper Full     O(n^{%.2f})', slope_hf);
    leg4 = sprintf('Hyper Reduced, LS (11)  O(n^{%.2f})', slope_hr);
    leg6 = sprintf('Hyper Reduced, (7)      O(n^{%.2f})', slope_hx);
    leg5 = sprintf('Ref  O(n^{%.2f})',           slope_theory);
    lg   = legend(leg1,leg2,leg3,leg4,leg6,leg5,'Location','northeast');
    pub_legend(lg);
    title(sprintf('f_1 - RMSE - %s kernel - %s points', rbf_names(k), data_distribution), ...
        'FontSize',12,'FontWeight','bold','Color','k');

    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;
end

% =========================================================================
%  BLOCK III — LEBESGUE CONSTANT log-log
% =========================================================================
for k = 1:nk
    figure(fig_id); clf; set(gcf,'Color','w'); hold on;

    leb_i  = leb_interp(k,:);
    leb_u  = leb_uls(k,:);
    leb_hf = leb_hyper_full(k,:);
    leb_hr = leb_hyper_red(k,:);
    leb_hx = leb_hyper_rel(k,:);

    plot(n_ctrsVec, leb_i,  '-^',  'Color',col_interp,'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(n_ctrsVec, leb_u,  '-o',  'Color',col_uls,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(n_ctrsVec, leb_hf, '--s', 'Color',col_full,  'LineWidth',1.8,...
        'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(n_ctrsVec, leb_hr, '-.d', 'Color',col_red,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_red);
    plot(n_ctrsVec, leb_hx, ':p',  'Color',col_rel,   'LineWidth',1.8, ...
        'MarkerSize',7,'MarkerFaceColor',col_rel);

    ref_leb = leb_i(1) * (n_ctrsVec / n_ctrsVec(1)).^0.5;
    plot(n_ctrsVec, ref_leb, '-', 'Color',col_ref1, 'LineWidth',1.2);

    log_n_asym = log(n_ctrsVec(achor_idx:end)');
    slope_li   = fit_slope(log_n_asym, log(leb_i(achor_idx:end)'));
    slope_lu   = fit_slope(log_n_asym, log(leb_u(achor_idx:end)'));
    slope_lhf  = fit_slope(log_n_asym, log(leb_hf(achor_idx:end)'));
    slope_lhr  = fit_slope(log_n_asym, log(leb_hr(achor_idx:end)'));
    slope_lhx  = fit_slope(log_n_asym, log(leb_hx(achor_idx:end)'));

    set(gca, 'XScale','log', 'YScale','log'); pub_axes(gca);
    xlabel('n (log scale)','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('Lebesgue constant (log scale)','FontSize',14,'FontWeight','bold','Color','k');

    leg1 = sprintf('Interpolation  O(n^{%.2f})', slope_li);
    leg2 = sprintf('Least Squares  O(n^{%.2f})', slope_lu);
    leg3 = sprintf('Hyper Full     O(n^{%.2f})', slope_lhf);
    leg4 = sprintf('Hyper Reduced, LS (11)  O(n^{%.2f})', slope_lhr);
    leg6 = sprintf('Hyper Reduced, (7)      O(n^{%.2f})', slope_lhx);
    leg5 = sprintf('Ref  O(n^{%.2f})',           0.5);
    lg   = legend(leg1,leg2,leg3,leg4,leg6,leg5,'Location','northwest');
    pub_legend(lg);

    title(sprintf('f_1 - Lebesgue Constant - %s kernel - %s points', rbf_names(k), ...
        data_distribution),'FontSize',12,'FontWeight','bold','Color','k');


    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;
end

fprintf('\nDone. %d figures saved.\n', fig_id - 1);
print_cf_diagnostics(diag_full, rbf_names, n_ctrsVec, sprintf('full exactness, ep = %g', ep), ...
    fullfile(out_dir, 'cubature_diagnostics_full.csv'));
print_cf_diagnostics(diag_red, rbf_names, n_ctrsVec, sprintf('reduced exactness, ep = %g', ep), ...
    fullfile(out_dir, 'cubature_diagnostics_red.csv'));
save(fullfile(out_dir, sprintf('diagnostics_%s.mat', fig_tag)), 'diag_full', 'diag_red', 'ep_used', 'n_ctrsVec', 'rbf_names');


fprintf('\n--- Cubature size M_full vs n ---\n');
fprintf('%-6s', 'n');
for k = 1:nk, fprintf('  %-16s', sprintf('M_full(%s)', rbf_names(k))); end
fprintf('\n');
for idx = 1:nn
    fprintf('%-6d', n_ctrsVec(idx));
    for k = 1:nk, fprintf('  %-16d', M_full_vec(k,idx)); end
    fprintf('\n');
end

% CSV of the table above
T_M = array2table([n_ctrsVec(:), M_full_vec'], 'VariableNames', ...
    [{'n'}, cellstr("M_full_" + rbf_names)]);
writetable(T_M, fullfile(out_dir, 'cubature_size_M_full.csv'));

% Dimension m of the L2-orthonormal basis used by the relaxed hyperinterpolant (7)
fprintf('\n--- Dimension m of the L2-orthonormal basis (tau_G = %g) vs n ---\n', tau_G);
fprintf('%-6s', 'n');
for k = 1:nk, fprintf('  %-12s', sprintf('m(%s)', rbf_names(k))); end
fprintf('\n');
for idx = 1:nn
    fprintf('%-6d', n_ctrsVec(idx));
    for k = 1:nk, fprintf('  %-12d', m_rel(k,idx)); end
    fprintf('\n');
end
T_m = array2table([n_ctrsVec(:), m_rel'], 'VariableNames', ...
    [{'n'}, cellstr("m_" + rbf_names)]);
writetable(T_m, fullfile(out_dir, 'l2_basis_dimension.csv'));
