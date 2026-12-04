function [C, m, orth_err] = l2_orthonormal_sampled(ker, x, nG, tau, G_ref)
% L2([0,1])-orthonormal basis of N_K(X) WITHOUT forming the Gram matrix G.
%
% G is represented through a quadrature rule (t_l, d_l) as
%
%     G = Psi' * D * Psi,   Psi_lj = K(t_l, x_j),  D = diag(d_l),
%
% using a composite Gauss-Legendre rule with breakpoints at 0, the centres
% and 1 (nG points per subinterval). Between consecutive centres the
% integrands K(.,x_i)K(.,x_j) are smooth, so this rule reproduces the
% exact G to about machine precision.
%
% From the thin SVD  D^{1/2} Psi = U S V'  we take
%
%     C = V_m * S_m^{-1},   so that   C' * G * C = I_m,
%
% keeping the singular values s_i > tau * s_1. Since kappa(D^{1/2} Psi) =
% sqrt(kappa(G)), the conditioning of G is not squared: almost all of
% N_K(X) is retained (m close to n), unlike an eigendecomposition of G.
%
% Inputs
%   ker   : kernel handle, ker(A, B) -> matrix of K(a_i, b_j)
%   x     : n x 1 centres in [0,1]
%   nG    : Gauss points per subinterval (default 30)
%   tau   : relative singular-value truncation (default 0: keep s_i > 0)
%   G_ref : (optional) exact Gram matrix, to report the orthonormality error
%
% Outputs
%   C        : n x m coefficients, v(x) = T(x) * C
%   m        : number of retained directions
%   orth_err : ||C' * G_ref * C - I||_2  (NaN if G_ref is not given)

    if nargin < 3 || isempty(nG),  nG  = 30; end
    if nargin < 4 || isempty(tau), tau = 0;  end

    % Gauss-Legendre nodes/weights on [-1,1] (Golub-Welsch)
    b  = (1:nG-1) ./ sqrt(4*(1:nG-1).^2 - 1);
    [V, Lam] = eig(diag(b, 1) + diag(b, -1));
    gx = diag(Lam);
    gw = 2 * V(1, :)'.^2;

    % composite rule with breakpoints at the centres
    br = unique([0; x(:); 1]);
    t  = zeros(nG * (numel(br) - 1), 1);
    d  = zeros(size(t));
    for s = 1:numel(br) - 1
        l = br(s);  r = br(s+1);
        idx = (s-1)*nG + (1:nG);
        t(idx) = (r - l)/2 * gx + (r + l)/2;
        d(idx) = (r - l)/2 * gw;
    end

    A = sqrt(d) .* ker(t, x(:));           % D^{1/2} Psi
    [~, S, Vs] = svd(A, 'econ');
    s    = diag(S);
    keep = s > tau * s(1);
    C    = Vs(:, keep) ./ s(keep)';
    m    = sum(keep);

    orth_err = NaN;
    if nargin >= 5 && ~isempty(G_ref)
        orth_err = norm(C' * G_ref * C - eye(m));
    end
end
