function test_bridge()
%TEST_BRIDGE Check both model depths, regression and temporary-state cleanup.
rng(731);
X = {randn(36, 5), randn(44, 5), randn(29, 5)};
y = cellfun(@(x) sign(x(:,1) - x(:,2)), X, 'UniformOutput', false);
original = pwd;
previous = getenv('HTEMTL_MAT_DIR');
a = fit_htemtl(X, y);
assert(isequal(size(a.W), [5, 3]) && numel(a.Z) == 1);
assert(all(isfinite(a.W(:))) && norm(a.W - a.W1, 'fro') < 1e-9);
b = fit_htemtl(X, y, struct('depth', 2, 'max_iter', 30));
assert(numel(b.L) == 2 && numel(b.Z) == 2);
assert(norm(b.W - b.W1*b.Z{1} - b.L{1}*b.W1, 'fro') < 1e-9);
c = fit_htemtl(X, y, struct('regression', true, 'hidden', false));
assert(isfinite(c.objective) && norm(c.L{1}, 'fro') == 0);
U = {randn(11, 110), randn(7, 110), randn(15, 110)};
v = cellfun(@(x) sign(x(:,1) - x(:,2)), U, 'UniformOutput', false);
for wide = [false, true]
    m = fit_htemtl(U, v, struct('depth', 2, 'max_iter', 6, ...
                   'compact', true, 'wide', wide));
    assert(m.compact && ~isfield(m, 'L') && ~isfield(m, 'Z'));
    w = (m.W1*m.Z_left{1})*m.Z_right{1}' + ...
         m.L_left{1}*(m.L_right{1}'*m.W1);
    assert(norm(w - m.W, 'fro') < 1e-9);
end
r = fit_htemtl(U, v, struct('wide', true, 'regression', true, 'hidden', false));
assert(r.compact && isempty(r.L_left{1}) && isequal(size(r.W), [110, 3]));
shared = X{1};
labels = shared(:,1:3) > 0;
options = struct('compact', true, 'depth', 2, 'max_iter', 8);
batched = fit_htemtl(shared, labels, options);
separate = fit_htemtl({shared,shared,shared}, num2cell(labels,1), options);
assert(norm(batched.W - separate.W, 'fro') < 1e-6);
reg = fit_htemtl(shared, shared(:,2:3), struct('regression', true));
assert(isequal(size(reg.W), [5, 2]) && isfinite(reg.objective));
xx = U{1};
yy = xx(:,1:3) > 0;
options.gtol = 0;
reference = fit_htemtl(xx, yy, options);
options.wide = true;
reduced = fit_htemtl(xx, yy, options);
assert(reduced.compact && norm(reference.W - reduced.W, 'fro') < 1e-6);
assert(strcmp(pwd, original) && strcmp(getenv('HTEMTL_MAT_DIR'), previous));
disp('HTEMTL bridge checks passed.');
% Weighted one-direction regression also returns coefficients in raw units.
school = fit_htemtl(X, y, struct('power', .5), 'school');
assert(school.compact && numel(school.L_left) == 2);
assert(isequal(size(school.slopes), [5,3]) && numel(school.intercepts) == 3);
assert(all(isfinite(X{1} * school.slopes(:,1) + school.intercepts(1))));
sample = {randn(50,9),randn(50,9),randn(50,9)};
labels = cellfun(@(a) a(:,3) > 0, sample, 'UniformOutput', false);
transfer = fit_htemtl(sample, labels, struct('max_iter', 2), 'bilateral');
assert(transfer.compact && all(diff(transfer.history) < 0));
assert(transfer.lower_bound <= transfer.proposed_cost + 1e-9);
w = (transfer.W1*transfer.Z_left{1})*transfer.Z_right{1}' ...
    + transfer.L_left{1}*(transfer.L_right{1}'*transfer.W1);
assert(norm(w-transfer.W,'fro') < 1e-9);
assert(strcmp(pwd, original) && strcmp(getenv('HTEMTL_MAT_DIR'), previous));
disp('School and bilateral bridge checks passed.');
opts = struct('accelerated', true, 'iterations', 12, 'refresh', true);
fast = fit_htemtl(sample, labels, opts, 'bilateral');
assert(fast.map_iterations <= 12 && fast.lower_bound <= fast.proposed_cost + 1e-9);
assert(all(diff(fast.history) < 0));
for eta = [0 1]
    m = fit_htemtl(X, y, struct('power',.5, 'eta',eta), 'consensus');
    pred = X{1}*m.slopes(:,1) + m.intercepts(1);
    assert(all(isfinite(pred)) && size(m.W,2) == 3);
    w = (m.W1*m.Z_left{1})*m.Z_right{1}' + m.L_left{1}*(m.L_right{1}'*m.W1);
    assert(norm(m.W - w,'fro') < 1e-9);
end
assert(strcmp(pwd, original) && strcmp(getenv('HTEMTL_MAT_DIR'), previous));
disp('Polar transfer and consensus regression passed.');
end
