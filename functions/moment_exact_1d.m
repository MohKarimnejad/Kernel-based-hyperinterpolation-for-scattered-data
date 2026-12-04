function [y, err, G] = moment_exact_1d(rbf_name, ep, x_ctrs, reduced_param)
% Exact moments on Omega = [0,1] for the generators of prod_basis.m, and the
% exact L2 Gram matrix of the kernel translates (Matern kernels of
% select_rbf.m). Same outputs and ordering as moment.m, without QMC.
%
%   reduced_param == 1 :  y = [1; int K(.,x_1); ...; int K(.,x_n)]
%   reduced_param == 0 :  y = [1; int K(.,x_i), i=1..n; G_ij, i<=j]
%                         (products ordered as in prod_index.m)
%
% Single-kernel integrals: on [0,x_i] and [x_i,1], |t - x_i| is linear, so
% the integrand is P(t) exp(c t + d), integrated in closed form.
% The products K(.,x_i) K(.,x_j) are the entries of G (gram_closed_1d.m).
%
% Outputs
%   y   : moment vector
%   err : 0 (no quadrature error; kept for the interface of moment.m)
%   G   : n x n exact Gram matrix, G_ij = int_0^1 K(t,x_i) K(t,x_j) dt

    switch char(rbf_name)
        case 'BMatern', q = 1;
        case 'LMatern', q = [1 1];          % s + 1
        case 'QMatern', q = [1 3 3];        % s^2 + 3 s + 3
        otherwise
            error('moment_exact_1d: kernel %s not supported', char(rbf_name));
    end

    x  = x_ctrs(:);
    n  = numel(x);
    m1 = zeros(n, 1);
    for i = 1:n
        a = x(i);
        % t in [0,a]: ep*|t-a| = -ep*t + ep*a ;  t in [a,1]: ep*t - ep*a
        m1(i) = int_poly_exp(compose(q, -ep,  ep*a),  ep, -ep*a, 0, a) ...
              + int_poly_exp(compose(q,  ep, -ep*a), -ep,  ep*a, a, 1);
    end

    G = gram_closed_1d(rbf_name, ep, x);

    if reduced_param == 1
        y = [1; m1];
    else
        [I, J] = prod_index(n);
        y = [1; m1; G(sub2ind([n, n], I, J))'];
    end
    err = 0;
end

function v = int_poly_exp(P, c, d, l, r)
% int_l^r P(t) exp(c t + d) dt in closed form.
    v = 0;
    if r <= l, return; end
    if c == 0
        Pi = polyint(P);
        v  = exp(d) * (polyval(Pi, r) - polyval(Pi, l));
    else
        S  = zeros(1, numel(P));
        Pk = P;  sgn = 1;
        for k = 0:numel(P) - 1
            S(end-numel(Pk)+1:end) = S(end-numel(Pk)+1:end) + sgn * Pk / c^(k+1);
            Pk  = polyder(Pk);
            sgn = -sgn;
        end
        v = exp(c*r + d) * polyval(S, r) - exp(c*l + d) * polyval(S, l);
    end
end

function p = compose(q, alpha, beta)
% Coefficients (highest degree first) of t -> q(alpha*t + beta).
    p = q(1);
    for k = 2:numel(q)
        p = conv(p, [alpha beta]);
        p(end) = p(end) + q(k);
    end
end
