clear; clc; close all

%% =========================================================================
%  L2 GRAM MATRIX G vs SHAPE PARAMETER  (dim = 1, Omega = [0,1])
%
%  For n Halton centres X in [0,1] and the Matern kernels of select_rbf.m,
%  the exact L2 Gram matrix of the translates
%
%      G_ij = int_0^1 K(t, x_i) K(t, x_j) dt      (closed form, gram_closed_1d.m)
%
%  is computed for several shape parameters ep. Reported for each kernel/ep:
%     cond_G     : 2-norm condition number of G, cond(G)
%     m_tau      : number of eigenvalues of G above tau_G * lambda_max
%     m_pos      : number of positive eigenvalues of G (the setting tau_G = 0
%                  of Test 1)
%  m is the dimension of the L2-orthonormal basis used by the relaxed
%  hyperinterpolant (7) (see l2_orthonormal_coeffs.m).
%  Output: table in the Command Window and G_spectrum_results/G_spectrum_vs_ep.csv
% =========================================================================
addpath('functions')

%% -------------------------------------------------------------------------
%  PARAMETERS
% -------------------------------------------------------------------------
rbf_names = ["BMatern", "LMatern", "QMatern"];
ep_list   = [2, 4, 8, 16, 32];
n         = 200;                % number of centres (largest n of Test 1)
tau_G     = 1e-14;              % relative eigenvalue threshold for m_tau

out_dir = 'G_spectrum_results';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

x_ctrs = haltonseq(n, 1);       % same centres as Test 1 for this n

%% -------------------------------------------------------------------------
%  COMPUTATION
% -------------------------------------------------------------------------
nk = numel(rbf_names);
ne = numel(ep_list);
rows = {};

fprintf('L2 Gram matrix of the translates, n = %d Halton centres on [0,1]\n', n);
fprintf('%-9s %6s | %12s | %10s %10s\n', 'kernel', 'ep', 'cond(G)', ...
    sprintf('m(%g)', tau_G), 'm(>0)');

for k = 1:nk
    for e = 1:ne
        ep  = ep_list(e);
        G   = gram_closed_1d(rbf_names(k), ep, x_ctrs);
        G   = (G + G') / 2;
        lam = sort(eig(G), 'descend');

        cond_G = cond(G);
        m_tau  = sum(lam > tau_G * lam(1));
        m_pos  = sum(lam > 0);

        fprintf('%-9s %6g | %12.2e | %10d %10d\n', rbf_names(k), ep, cond_G, m_tau, m_pos);
        rows(end+1, :) = {char(rbf_names(k)), ep, n, cond_G, m_tau, m_pos}; %#ok<AGROW>
    end
end

T = cell2table(rows, 'VariableNames', {'kernel', 'ep', 'n', 'cond_G', 'm_tau', 'm_pos'});
writetable(T, fullfile(out_dir, 'G_spectrum_vs_ep.csv'));
fprintf('\nSaved: %s (tau_G = %g)\n', fullfile(out_dir, 'G_spectrum_vs_ep.csv'), tau_G);
