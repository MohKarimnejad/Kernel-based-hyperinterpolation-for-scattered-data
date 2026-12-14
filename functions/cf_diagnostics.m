function D = cf_diagnostics(info, VZ, w, G, K_test, tau_G)
% Diagnostics requested by Reviewer 2 (point 7) for one cubature rule.
%
% Inputs
%   info    : info struct returned by getCF.m
%   VZ      : M x n kernel translates at the cubature nodes
%   w       : M x 1 cubature weights
%   G       : n x n L2 Gram matrix of the kernel translates (moment.m)
%   K_test  : n_test x n kernel translates on the error grid
%   tau_G   : relative eigenvalue truncation of G (default 1e-12); must be
%             the same value used for the hyperinterpolant, so that eta
%             refers to the space actually spanned by its basis
%
% Output struct D
%   M          number of nodes (= function evaluations)
%   residual   ||A W - b||_inf / ||b||_inf       (cubature residual rho)
%   eps_b      estimated relative error of the moments b (0 if exact)
%   w_min      min weight   (no weight is modified)
%   w_max      max weight
%   rank_A     numerical rank of the generator matrix A
%   rank_VZ    numerical rank of sqrt(W) VZ (singular values > 1e-12*max;
%              computed by SVD, as a diagnostic only)
%   repro      reproduction error on V_n:  ||K_test (a - c)||_2 / ||K_test c||_2
%              for f = sum_j c_j K(., x_j), c random (fixed seed)
%   eta        MZ constant, eq. (23):  max |lambda - 1| over the eigenvalues
%              of the discrete Gram matrix V_Z' W V_Z relative to G, computed
%              in an L2-orthonormal basis of the numerically resolved part of
%              V_n (eigenvalues of G <= tau_G*max are discarded, exactly as
%              in l2_orthonormal_coeffs.m)
%   n_eta      dimension of that resolved subspace

    if nargin < 6 || isempty(tau_G), tau_G = 1e-12; end
    svd_tol = 1e-12;

    n = size(VZ, 2);
    W = diag(w);

    % numerical rank of sqrt(W) VZ
    s = svd(sqrt(W) * VZ);
    rank_VZ = sum(s > svd_tol * s(1));

    % reproduction of V_n
    rng_state = rng;  rng(1);
    c = randn(n, 1);
    rng(rng_state);
    a  = LS_stable_solver(W, VZ, VZ * c);
    repro = norm(K_test * (a - c)) / norm(K_test * c);

    % MZ constant
    [T, n_eta] = l2_orthonormal_coeffs(G, tau_G);   % same basis as the hyperinterpolant
    Gw = VZ' * W * VZ;
    Mz = T' * Gw * T;
    Mz = (Mz + Mz') / 2;
    eta = max(abs(eig(Mz) - 1));

    eps_b = 0;
    if isfield(info, 'eps_b'), eps_b = info.eps_b; end

    D = struct('M', numel(w), 'residual', info.residual, 'eps_b', eps_b, ...
               'w_min', min(w), 'w_max', max(w), 'rank_A', info.rank, ...
               'rank_VZ', rank_VZ, 'repro', repro, 'eta', eta, ...
               'n_eta', n_eta, 'converged', info.converged);
end
