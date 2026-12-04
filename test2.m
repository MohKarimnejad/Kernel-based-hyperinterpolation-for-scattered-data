clear; clc; close all

%% =========================================================================
%  TEST 2 — f_2(x) = |x - 0.3|^2.5   (dim = 1)
%
%  f_2 is only C^2 at x = 0.3: f_2 in H^s([0,1]) for s < 3 only. It lies in
%  the native space of LMatern (H^2) but NOT of QMatern (H^3), for which
%  Corollary 2 does not apply (the reference slope is shown for comparison).
%
%  Methods:
%     (A) kernel interpolation at X
%     (B) hyperinterpolation with full exactness on (Z_full, W_full)
%         (equal to the weighted least-squares solution of (11), Lemma 2)
%     (C) unweighted least squares on the reduced-exactness nodes Z_red
%     (D) relaxed hyperinterpolant, eq. (7), on (Z_red, W_red), with an
%         L2(Omega)-orthonormal basis v = T*C, C'*G*C = I, where G is the
%         L2 Gram matrix of the translates; eigenvalues of G <= tau_G *
%         lambda_max are discarded (tau_G = 0: only non-positive eigenvalues,
%         from rounding)
%  All integrals are computed NUMERICALLY by QMC (moment.m, first 1e5 Halton
%  points of [0,1]): the moments of both cubature rules, the Gram matrix G
%  used for (7), and the G used for the MZ constant eta are the same QMC
%  quantities (the setting when no closed form is available, as in 2D).
%  The exactness tolerance of Algorithm 2 is max(1e-10, 10 * QMC error).
%  Figures: RMSE vs n, RMSE vs number of function evaluations
%  (n for interpolation, M_red for (C) and (D), M_full for (B)), Lebesgue.
%  Fixed shape parameter ep for all n and all kernels.
%  Coefficients and Lebesgue constants of the least-squares type methods are
%  computed with the economy QR of sqrt(W)*VZ (Algorithm 1; LS_stable_solver.m,
%  leb_const.m). The interpolation Lebesgue constant is computed from the
%  cardinal functions (Cholesky of K(X,X)).
%  Output: figures, CSV tables and .mat file in test2_results/.
% =========================================================================

%% -------------------------------------------------------------------------
%  PARAMETERS
% -------------------------------------------------------------------------
dim               = 1;
data_distribution = "Halton";

rbf_names = ["LMatern", "QMatern"];
tau_vec   = [2, 3];  %1D

n_ctrsVec = [20, 30, 45, 60, 80, 105, 140, 180, 200];

% Shape parameter: fixed, the same for all n and all kernels
% (setting of Corollary 2; Reviewer 2, point 9)
ep = 4;

tau_G = 1e-12;   % relative eigenvalue truncation of the QMC Gram matrix G
fig_tag = 'test2';
out_dir = 'test2_results';   % figures, CSV tables and .mat file
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% ------------------------------------------------------------------------
%  Test function and evaluation grids
% ------------------------------------------------------------------------
f = @(x) abs(x - 0.3).^2.5;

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


leb_interp     = zeros(nk, nn);
leb_uls        = zeros(nk, nn);
leb_hyper_full = zeros(nk, nn);

rms_hyper_rel  = zeros(nk, nn);   % relaxed hyperinterpolant, eq. (7)
leb_hyper_rel  = zeros(nk, nn);
m_rel          = zeros(nk, nn);   % dimension of the L2-orthonormal basis

M_full_vec = zeros(nk, nn);
M_red_vec  = zeros(nk, nn);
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

        meas       = 1;
        K_leb_ctrs = ker(X_leb, x_ctrs);    % n_leb x n
        K_test     = ker(X_test, x_ctrs);   % n_test x n

        % ------------------------------------------------------------------
        %  (A) INTERPOLATION AT X  (Lebesgue constant from cardinal functions)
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

        rms_interp(k,idx)    = rmse(K_test * a_interp, f_test);
        leb_interp(k,idx)    = max(sum(abs(Phi_leb_X), 2));

        % ------------------------------------------------------------------
        %  (B) HYPERINTERPOLATION — FULL EXACTNESS on (Z_full, W_full)
        %      Under full exactness (7) coincides with the weighted
        %      least-squares solution of (11) (Lemma 2), computed by
        %      Algorithm 1.
        % ------------------------------------------------------------------
        reduced_param = 0;
        [y, err_mom, G] = moment(ker, x_ctrs, reduced_param);
        N_init = 10 * (n_ctrs + 1);

        opts       = cf_opts(err_mom);
        opts.nodes = nodes;
        opts.gen   = @(X) prod_basis(X, x_ctrs, ker, reduced_param);
        opts.N_max = size(H_nodes, 1);
        [Z_full, w_full, info] = getCF(N_init, meas, y, opts);

        M_full = length(w_full);
        M_full_vec(k, idx) = M_full;

        VZ_full  = ker(Z_full, x_ctrs);
        diag_full{k,idx} = cf_diagnostics(info, VZ_full, w_full, G, K_test);
        W_full   = diag(w_full);
        rhs_full = f(Z_full);

        a_full = LS_stable_solver(W_full, VZ_full, rhs_full);

        rms_hyper_full(k,idx) = rmse(K_test * a_full, f_test);
        leb_hyper_full(k,idx) = leb_const(K_leb_ctrs, VZ_full, W_full);

        % ------------------------------------------------------------------
        %  Cubature rule with REDUCED EXACTNESS (Z_red, W_red),
        %  shared by (C) and (D)
        % ------------------------------------------------------------------
        reduced_param = 1;
        [y_red, err_mom, G] = moment(ker, x_ctrs, reduced_param);
        N_init_r = 2 * (n_ctrs + 1);

        opts       = cf_opts(err_mom);
        opts.nodes = nodes;
        opts.gen   = @(X) prod_basis(X, x_ctrs, ker, reduced_param);
        opts.N_max = size(H_nodes, 1);
        [Z_red, w_red, info] = getCF(N_init_r, meas, y_red, opts);

        M_red   = length(w_red);
        M_red_vec(k, idx) = M_red;
        VZ_red  = ker(Z_red, x_ctrs);
        diag_red{k,idx} = cf_diagnostics(info, VZ_red, w_red, G, K_test);
        rhs_red = f(Z_red);

        % ------------------------------------------------------------------
        %  (C) LEAST SQUARES, unweighted, on the nodes Z_red
        % ------------------------------------------------------------------
        W_uls = eye(M_red);
        a_uls = LS_stable_solver(W_uls, VZ_red, rhs_red);

        rms_uls(k,idx)  = rmse(K_test * a_uls, f_test);
        leb_uls(k,idx)  = leb_const(K_leb_ctrs, VZ_red, W_uls);

        % ------------------------------------------------------------------
        %  (D) RELAXED HYPERINTERPOLANT, eq. (7), on (Z_red, W_red)
        %      L2-orthonormal basis v = T*C from the exact Gram matrix G
        % ------------------------------------------------------------------
        [C_L2, m_rel(k,idx)] = l2_orthonormal_coeffs(G, tau_G);
        [a_rel, leb_hyper_rel(k,idx)] = hyper_relaxed(VZ_red, w_red, rhs_red, ...
            C_L2, K_leb_ctrs);

        rms_hyper_rel(k,idx) = rmse(K_test * a_rel, f_test);

        fprintf('    M_full = %d  |  M_red = %d  |  m (L2 basis) = %d\n', ...
            M_full, M_red, m_rel(k,idx));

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
%  BLOCK I — RMSE log-log + empirical slopes
% =========================================================================
for k = 1:nk
    tau = tau_vec(k);
    slope_theory = -(tau - 0.5);   % Eq.(25), d=1

    figure(fig_id); clf; set(gcf,'Color','w'); hold on;

    rmse_i  = rms_interp(k,:);
    rmse_u  = rms_uls(k,:);
    rmse_hf = rms_hyper_full(k,:);
    rmse_hx = rms_hyper_rel(k,:);

    plot(n_ctrsVec, rmse_i,  '-^',  'Color',col_interp,'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(n_ctrsVec, rmse_u,  '-o',  'Color',col_uls,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(n_ctrsVec, rmse_hf, '--s', 'Color',col_full,  'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(n_ctrsVec, rmse_hx, ':p',  'Color',col_rel,   'LineWidth',1.8, ...
        'MarkerSize',7,'MarkerFaceColor',col_rel);

    log_n_asym = log(n_ctrsVec(achor_idx:end)');
    slope_i    = fit_slope(log_n_asym, log(rmse_i(achor_idx:end)'));
    slope_u    = fit_slope(log_n_asym, log(rmse_u(achor_idx:end)'));
    slope_hf   = fit_slope(log_n_asym, log(rmse_hf(achor_idx:end)'));
    slope_hx   = fit_slope(log_n_asym, log(rmse_hx(achor_idx:end)'));

    n_anchor  = n_ctrsVec(achor_idx);
    n_ref_vec = logspace(log10(n_anchor), log10(n_ctrsVec(end)), 60);
    ref_line  = rmse_hf(achor_idx) * (n_ref_vec / n_anchor).^slope_theory;
    plot(n_ref_vec, ref_line, '-', 'Color',col_ref1, 'LineWidth',1.2);

    set(gca, 'XScale','log', 'YScale','log'); pub_axes(gca);
    xlabel('n (log scale)','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('RMSE (log scale)','FontSize',14,'FontWeight','bold','Color','k');

    leg1 = sprintf('Interpolation  O(n^{%.2f})', slope_i);
    leg2 = sprintf('Least Squares (Z_{red})  O(n^{%.2f})', slope_u);
    leg3 = sprintf('Hyper Full     O(n^{%.2f})', slope_hf);
    leg6 = sprintf('Hyper Relaxed  O(n^{%.2f})', slope_hx);
    leg5 = sprintf('Ref  O(n^{%.2f})',           slope_theory);
    lg   = legend(leg1,leg2,leg3,leg6,leg5,'Location','northeast');
    pub_legend(lg);
    title(sprintf('f_2 - RMSE - %s kernel - %s points', rbf_names(k), data_distribution), ...
        'FontSize',12,'FontWeight','bold','Color','k');

    savefig_png(fig_id, fig_tag, out_dir); fig_id = fig_id + 1;
end

% =========================================================================
%  BLOCK II — RMSE vs NUMBER OF FUNCTION EVALUATIONS (R1 point 7, R2 point 10)
% =========================================================================
for k = 1:nk
    figure(fig_id); clf; set(gcf,'Color','w'); hold on;

    plot(n_ctrsVec,        rms_interp(k,:),     '-^',  'Color',col_interp,'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(M_red_vec(k,:),   rms_uls(k,:),        '-o',  'Color',col_uls,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(M_full_vec(k,:),  rms_hyper_full(k,:), '--s', 'Color',col_full,  'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(M_red_vec(k,:),   rms_hyper_rel(k,:),  ':p',  'Color',col_rel,   'LineWidth',1.8, ...
        'MarkerSize',7,'MarkerFaceColor',col_rel);

    set(gca, 'XScale','log', 'YScale','log'); pub_axes(gca);
    xlabel('number of function evaluations (log scale)','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('RMSE (log scale)','FontSize',14,'FontWeight','bold','Color','k');

    lg = legend('Interpolation (n)', 'Least Squares (M_{red})', 'Hyper Full (M_{full})', ...
        'Hyper Relaxed (M_{red})', 'Location','northeast');
    pub_legend(lg);
    title(sprintf('f_2 - RMSE vs function evaluations - %s kernel - %s points', ...
        rbf_names(k), data_distribution), 'FontSize',12,'FontWeight','bold','Color','k');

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
    leb_hx = leb_hyper_rel(k,:);

    plot(n_ctrsVec, leb_i,  '-^',  'Color',col_interp,'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_interp);
    plot(n_ctrsVec, leb_u,  '-o',  'Color',col_uls,   'LineWidth',1.8, ...
        'MarkerSize',6,'MarkerFaceColor',col_uls);
    plot(n_ctrsVec, leb_hf, '--s', 'Color',col_full,  'LineWidth',1.8,...
        'MarkerSize',6,'MarkerFaceColor',col_full);
    plot(n_ctrsVec, leb_hx, ':p',  'Color',col_rel,   'LineWidth',1.8, ...
        'MarkerSize',7,'MarkerFaceColor',col_rel);

    ref_leb = leb_i(1) * (n_ctrsVec / n_ctrsVec(1)).^0.5;
    plot(n_ctrsVec, ref_leb, '-', 'Color',col_ref1, 'LineWidth',1.2);


    set(gca, 'XScale','log', 'YScale','log'); pub_axes(gca);
    xlabel('n (log scale)','FontSize',14,'FontWeight','bold','Color','k');
    ylabel('Lebesgue constant (log scale)','FontSize',14,'FontWeight','bold','Color','k');

    lg   = legend('Interpolation', 'Least Squares (Z_{red})', 'Hyper Full', ...
        'Hyper Relaxed', 'Ref  n^{1/2}', 'Location','northwest');
    pub_legend(lg);

    title(sprintf('f_2 - Lebesgue Constant - %s kernel - %s points', rbf_names(k), ...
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
fprintf('\n--- Dimension m of the L2-orthonormal basis (QMC G, tau_G = %g) vs n ---\n', tau_G);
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
