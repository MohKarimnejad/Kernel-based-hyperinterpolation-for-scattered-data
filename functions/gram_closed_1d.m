function G = gram_closed_1d(rbf_name, ep, x)
% Exact L2 Gram matrix of the kernel translates on Omega = [0,1],
%
%     G_ij = int_0^1 K(t, x_i) K(t, x_j) dt,
%
% for the Matern kernels of select_rbf.m, phi(r) = q(ep*r) exp(-ep*r) with
%     BMatern: q(s) = 1,   LMatern: q(s) = 1 + s,   QMatern: q(s) = 3 + 3s + s^2.
%
% For a = min(x_i,x_j) <= b = max(x_i,x_j), |t - a| and |t - b| are linear on
% each of [0,a], [a,b], [b,1], so on each piece the integrand is
% P(t) exp(c t + d) with P a polynomial; it is integrated in closed form:
%     c = 0 :  int P(t) dt (polyint),
%     c ~= 0:  int P(t) e^{ct+d} dt = e^{ct+d} sum_k (-1)^k P^(k)(t) / c^(k+1).
%
% Inputs:  rbf_name ("BMatern" | "LMatern" | "QMatern"), ep > 0,
%          x (n x 1) centres in [0,1]
% Output:  G (n x n), symmetric

    switch char(rbf_name)
        case 'BMatern', q = 1;
        case 'LMatern', q = [1 1];          % s + 1
        case 'QMatern', q = [1 3 3];        % s^2 + 3 s + 3
        otherwise
            error('gram_closed_1d: kernel %s not supported', char(rbf_name));
    end

    x = x(:);
    n = numel(x);
    G = zeros(n);
    for i = 1:n
        for j = i:n
            a = min(x(i), x(j));
            b = max(x(i), x(j));
            v = piece(q, ep, a, b, 0, a, -1, -1) ...   % t in [0,a]: t<a, t<b
              + piece(q, ep, a, b, a, b,  1, -1) ...   % t in [a,b]: t>a, t<b
              + piece(q, ep, a, b, b, 1,  1,  1);      % t in [b,1]: t>a, t>b
            G(i,j) = v;
            G(j,i) = v;
        end
    end
end

function v = piece(q, ep, a, b, l, r, sa, sb)
% int_l^r phi(|t-a|) phi(|t-b|) dt, with |t-a| = sa*(t-a), |t-b| = sb*(t-b).
    v = 0;
    if r <= l, return; end
    % ep*|t-a| = alpha_a t + beta_a, ep*|t-b| = alpha_b t + beta_b
    alpha_a = ep*sa;  beta_a = -ep*sa*a;
    alpha_b = ep*sb;  beta_b = -ep*sb*b;
    P = conv(compose(q, alpha_a, beta_a), compose(q, alpha_b, beta_b));
    c = -(alpha_a + alpha_b);
    d = -(beta_a + beta_b);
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
