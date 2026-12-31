function model = fit_htemtl(X, y, options, method)
%FIT_HTEMTL Fit the Python solver from MATLAB or GNU Octave via MAT files.
%   MODEL = FIT_HTEMTL(X, Y, OPTIONS) takes cell arrays of task designs
%   (examples by features) and label vectors, plus an optional scalar struct.
%   For aligned tasks pass one numeric n-by-d X and n-by-T Y instead.
%   Matrix inputs accept gtol for L-BFGS. Use 0 to rely on relative loss.
%   Fields: lam, gamma, beta, hidden, depth, phi, max_iter, regression.
%   The default depth is one. Set depth to two or more for pHTEMTL.
%   MODEL.W is the d-by-T prediction matrix. MODEL.Z and MODEL.L are cells.
%   With compact=true use Z_left{i} * Z_right{i}' and similarly for L.
%   With wide=true use more features than rows of a shared X, or more
%   features than total rows in cell inputs. Implies compact.
%   Requires Python with NumPy and SciPy on PATH.
%   Optional method 'bilateral' takes balanced Gaussian classification
%   task cells. 'school' fits weighted rank-one regression on task cells.
%   Both return compact depth-two maps and accept lam, gamma, beta,
%   hidden and max_iter. For bilateral, max_iter counts base updates.
%   School option power in [0,1] defaults to .5. Score raw inputs via
%   Xnew * model.slopes(:,j) + model.intercepts(j) for school j.
%   'consensus' uses the same regression inputs and outputs with optional
%   eta >= 0 (default 1). eta=0 keeps the weighted rank-one objective.
%   'bilateral' accepts accelerated (polar start), refresh (update the
%   task covariance) and iterations (map steps, default 24). Both flags
%   default to false. model.map_iterations reports completed map steps.
if nargin < 3
    options = struct();
end
if nargin < 4
    method = 'default';
end
if ~ischar(method) || ~isrow(method) || ~any(strcmp(method, {'default','bilateral','school','consensus'}))
    error('fit_htemtl:method', 'Expected default, bilateral, school or consensus.');
end
cells = iscell(X) && iscell(y) && numel(X) == numel(y);
shared = isnumeric(X) && (isnumeric(y) || islogical(y)) && ...
         ismatrix(X) && ismatrix(y) && size(X,1) == size(y,1) && ...
         isreal(X) && isreal(y) && ~issparse(X) && ~issparse(y);
if isempty(X) || isempty(y) || ~(cells || shared)
    error('fit_htemtl:data', 'Use task cells or aligned dense X and Y matrices.');
end
if ~isstruct(options) || ~isscalar(options)
    error('fit_htemtl:options', 'Expected a scalar options struct.');
end
allowed = {'lam','gamma','beta','hidden','depth','phi','max_iter','regression','wide','compact','gtol'};
if ~strcmp(method,'default')
    if ~cells
        error('fit_htemtl:data', 'The selected method requires task cells.');
    end
    allowed = {'lam','gamma','beta','hidden','max_iter'};
    if strcmp(method,'bilateral')
        allowed = [allowed, {'accelerated','iterations','refresh'}];
    else
        allowed{end+1} = 'power';
        if strcmp(method,'consensus')
            allowed{end+1} = 'eta';
        end
    end
end
keys = fieldnames(options);
for i = 1:numel(keys)
    k = keys{i};
    v = options.(k);
    if ~ismember(k, allowed) || ~(isnumeric(v) || islogical(v)) || ...
            ~isscalar(v) || ~isreal(v) || issparse(v) || ~isfinite(v)
        error('fit_htemtl:options', 'Unexpected option or value for %s.', k);
    end
end
if isfield(options, 'iterations') && (options.iterations < 0 || fix(options.iterations) ~= options.iterations)
    error('fit_htemtl:iterations', 'Expected nonnegative integer map steps.');
end
if isfield(options, 'eta') && options.eta < 0
    error('fit_htemtl:eta', 'Expected a nonnegative consensus penalty.');
end
if isfield(options, 'gtol') && (~shared || options.gtol < 0)
    error('fit_htemtl:gtol', 'Use a nonnegative gtol with matrix inputs only.');
end
folder = tempname;
[ok, msg] = mkdir(folder);
if ~ok
    error('fit_htemtl:tempdir', '%s', msg);
end
original = pwd;
previous = getenv('HTEMTL_MAT_DIR');
cleanup = onCleanup(@() restore_state(original, previous, folder));
save(fullfile(folder,'input.mat'), 'X', 'y', 'options', 'method', '-v7');
% No data-dependent paths or option values enter the command string.
setenv('HTEMTL_MAT_DIR', folder);
cd(fileparts(fileparts(mfilename('fullpath'))));
if ispc
    [status, output] = system('python -m experiments.mat_bridge 2>&1');
else
    [status, output] = system('python3 -m experiments.mat_bridge 2>&1');
end
if status ~= 0
    error('fit_htemtl:python', 'Python fit failed. %s', output);
end
model = load(fullfile(folder,'output.mat'));
end

function restore_state(original, previous, folder)
cd(original);
setenv('HTEMTL_MAT_DIR', previous);
for name = {'input.mat', 'output.mat'}
    f = fullfile(folder, name{1});
    if exist(f, 'file')
        delete(f);
    end
end
rmdir(folder);
end
