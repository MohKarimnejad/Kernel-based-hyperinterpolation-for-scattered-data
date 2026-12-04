function [C, m] = l2_orthonormal_coeffs(G, tau)
% Coefficients of an L2(Omega)-orthonormal basis of N_K(X) in terms of the
% kernel translates T(x) = (K(x,x_1), ..., K(x,x_n)):
%
%     v(x) = T(x) * C,     C' * G * C = I,
%
% where G is the L2 Gram matrix of the translates,
% G_ij = int_Omega K(x,x_i) K(x,x_j) dx.
%
% C is obtained from the eigendecomposition G = U * Lambda * U':
% C = U_m * Lambda_m^{-1/2}, keeping only the eigenvalues
% lambda_i > tau * lambda_max (the numerically resolved part of N_K(X)).
%
% Inputs:  G (n x n, symmetric), tau (relative truncation, default 1e-12)
% Outputs: C (n x m), m = number of retained directions (m <= n)

    if nargin < 2 || isempty(tau), tau = 1e-12; end
    G = (G + G') / 2;
    [U, S] = eig(G);
    lam  = diag(S);
    keep = lam > tau * max(lam);
    C = U(:, keep) ./ sqrt(lam(keep))';
    m = sum(keep);
end
