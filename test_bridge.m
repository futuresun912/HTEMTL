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
assert(strcmp(pwd, original) && strcmp(getenv('HTEMTL_MAT_DIR'), previous));
disp('HTEMTL bridge checks passed.');
end
