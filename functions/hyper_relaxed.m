function [a, leb] = hyper_relaxed(VZ, w, y, C, K_leb)
% Relaxed hyperinterpolant, eq. (7):
%
%     L f = sum_j <f, v_j>_{l2,w} v_j,     v = T * C  (L2-orthonormal),
%
% i.e. in the translate basis the coefficients are
%
%     a = C * C' * VZ' * W * y      ( = G^{-1} VZ' W y on the retained part).
%
% No least-squares problem is solved: this is formula (7), not eq. (11).
%
% Inputs
%   VZ    : M x n  kernel translates at the cubature nodes
%   w     : M x 1  cubature weights
%   y     : M x 1  f at the cubature nodes
%   C     : n x m  with C'*G*C = I (e.g. from l2_orthonormal_pchol.m)
%   K_leb : (optional) n_leb x n kernel translates on the Lebesgue grid
%
% Outputs
%   a     : n x 1 coefficients in the translate basis
%   leb   : Lebesgue constant (18), max_x sum_k w_k |K_n(x, z_k)|,
%           with K_n(x,y) = T(x) C C' T(y)'  (only if K_leb is given)

    VC = VZ * C;                     % M x m : values of v_j at the nodes
    a  = C * (VC' * (w .* y));       % coefficients <f, v_j>_w mapped back

    leb = [];
    if nargin >= 5 && ~isempty(K_leb)
        H   = (K_leb * C) * (VC' .* w');   % n_leb x M, H(x,k) = w_k K_n(x,z_k)
        leb = max(sum(abs(H), 2));
    end
end
