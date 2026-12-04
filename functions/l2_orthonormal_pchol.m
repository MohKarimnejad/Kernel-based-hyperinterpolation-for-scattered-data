function [C, m, piv] = l2_orthonormal_pchol(G, tol)
% L2(Omega)-orthonormal basis of (a subspace of) N_K(X) by PIVOTED Cholesky
% of the L2 Gram matrix G of the translates, G_ij = int K(x,x_i) K(x,x_j) dx
% (an "L2 Newton basis").
%
% At step k the centre with the largest remaining pivot (the diagonal of
% the Schur complement) is selected; the factorization stops when the
% largest remaining pivot is <= tol * (largest diagonal entry of G).
% With S = selected centres (in pivot order) and G(S,S) = L_S * L_S',
%
%     v(x) = T_S(x) * L_S^{-T},   so that   C' * G * C = I_m,
%
% where C is n x m with nonzero rows only at the selected centres.
% The basis spans span{K(., x_j) : j in S}, m = |S| <= n.
%
% Inputs:  G (n x n, symmetric), tol (relative pivot tolerance,
%          default n * eps)
% Outputs: C (n x m), m, piv (indices of the selected centres, in order)

    n = size(G, 1);
    if nargin < 2 || isempty(tol), tol = n * eps; end
    G  = (G + G') / 2;

    d   = diag(G);
    d0  = max(d);
    L   = zeros(n, n);
    piv = zeros(1, n);
    m   = 0;
    for k = 1:n
        [dk, j] = max(d);
        if dk <= tol * d0, break; end
        m = k;
        piv(k) = j;
        l = (G(:, j) - L(:, 1:k-1) * L(j, 1:k-1)') / sqrt(dk);
        L(:, k) = l;
        d = d - l.^2;
        d(piv(1:k)) = 0;
    end
    piv = piv(1:m);

    LS = L(piv, 1:m);                 % lower triangular (pivot order)
    C  = zeros(n, m);
    C(piv, :) = LS' \ eye(m);         % C_S = L_S^{-T}
end
