function model = fit_htemtl(X, y, options)
%FIT_HTEMTL Fit the Python solver from MATLAB or GNU Octave via MAT files.
%   MODEL = FIT_HTEMTL(X, Y, OPTIONS) takes cell arrays of task designs
%   (examples by features) and label vectors, plus an optional scalar struct.
%   Fields: lam, gamma, beta, hidden, depth, phi, max_iter, regression.
%   The default depth is one. Set depth to two or more for pHTEMTL.
%   MODEL.W is the d-by-T prediction matrix. MODEL.Z and MODEL.L are cells.
%   With compact=true use Z_left{i} * Z_right{i}' and similarly for L.
%   Use wide=true for more features than total samples. Implies compact.
%   Requires Python with NumPy and SciPy on PATH.
if nargin < 3
    options = struct();
end
if ~iscell(X) || ~iscell(y) || isempty(X) || numel(X) ~= numel(y)
    error('fit_htemtl:data', 'X and y must have one cell per task.');
end
if ~isstruct(options) || ~isscalar(options)
    error('fit_htemtl:options', 'Expected a scalar options struct.');
end
allowed = {'lam','gamma','beta','hidden','depth','phi','max_iter','regression','wide','compact'};
keys = fieldnames(options);
for i = 1:numel(keys)
    k = keys{i};
    v = options.(k);
    if ~ismember(k, allowed) || ~(isnumeric(v) || islogical(v)) || ...
            ~isscalar(v) || ~isreal(v) || ~isfinite(v)
        error('fit_htemtl:options', 'Unexpected option or value for %s.', k);
    end
end
folder = tempname;
[ok, msg] = mkdir(folder);
if ~ok
    error('fit_htemtl:tempdir', '%s', msg);
end
original = pwd;
previous = getenv('HTEMTL_MAT_DIR');
cleanup = onCleanup(@() restore_state(original, previous, folder));
save(fullfile(folder,'input.mat'), 'X', 'y', 'options', '-v7');
% No data-dependent paths or option values enter the command string.
setenv('HTEMTL_MAT_DIR', folder);
cd(fileparts(mfilename('fullpath')));
if ispc
    [status, output] = system('python mat_bridge.py 2>&1');
else
    [status, output] = system('python3 mat_bridge.py 2>&1');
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
