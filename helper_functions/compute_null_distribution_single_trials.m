function [stats] = compute_null_distribution_single_trials(y, pred, dim, corr_metric, circ_shift, fs_audio)
%--------------------------------------------------------------------------
% Till Habersetzer, 29.08.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   DESCRIPTION:
%   This function generates an exhaustive null distribution of model
%   performance scores by systematically correlating all mismatched pairs of
%   true (`y`) and predicted (`pred`) trials. This provides a robust,
%   complete permutation-based baseline for statistical significance.
%
%   The function computes all N*(N-1) possible mismatched pairings, where N
%   is the number of trials. The optional circular time-shift of the `pred` 
%   signal can be applied to create a stricter null baseline that also 
%   controls for temporal contingency.
%
%   SYNTAX:
%   stats = compute_null_distribution_single_trials(y, pred, dim, corr_metric, circ_shift)
%   stats = compute_null_distribution_single_trials(y, pred, dim, corr_metric, circ_shift, fs_audio)
%
%   DEPENDENCIES:
%   - Requires an evaluation function (e.g., `mTRFevaluate`).
%
%   INPUTS:
%   y           (cell array):  1xN cell array of the true signal for each trial.
%   pred        (cell array):  1xN cell array of the model-predicted signal.
%   dim         (integer):     Dimension for correlation (e.g., 1=columns, 2=rows).
%   corr_metric (char/string): Correlation type ('Pearson' or 'Spearman').
%   circ_shift  (logical):     If true, applies a random circular time-shift to
%                              the predicted trial in each pairing.
%   fs_audio    (integer, optional): Sampling rate in Hz. If provided, ensures the
%                              random shift is at least 1s.
%
%   OUTPUTS:
%   stats       (struct):      A structure containing the null distribution results.
%     .r            (vector):  A 1-by-(N*(N-1)) vector of all correlation scores.
%     .err          (vector):  A 1-by-(N*(N-1)) vector of all error scores.
%     .r_mean       (scalar):  The mean of the correlation distribution.
%     .r_std        (scalar):  The standard deviation of the distribution.
%     .r_prctile    (vector):  Key percentiles [2.5, 25, 50, 75, 97.5].
%     .n_perms_used (scalar):  The total number of pairs computed (N*(N-1)).
%
%--------------------------------------------------------------------------

%% Input Validation and Preparation
%--------------------------------------------------------------------------
% Handle the single optional argument
if nargin < 6
    fs_audio = []; 
end

% Ensure all cell entries and the cell arrays themselves are 1xN row vectors
y    = cellfun(@(x) x(:).', y, 'UniformOutput', false);
pred = cellfun(@(x) x(:).', pred, 'UniformOutput', false);
y    = y(:).';
pred = pred(:).';

% Get the total number of trials available
n_trials = length(y);
if n_trials ~= length(pred)
    error('The number of trials in y and pred must be the same!');
end

% Initialization
%---------------
n_perms = n_trials * (n_trials - 1);

% Pre-allocate the final n_trials x (n_trials-1) result matrices
r   = zeros(1, n_perms);
err = zeros(1, n_perms);

% Pre-calculate all trial lengths 
lengths_y    = cellfun(@length, y);
lengths_pred = cellfun(@length, pred);

% Define the interval for progress updates (every 10%)
update_step = max(1, floor(n_perms / 10));

%% Compute Null Distribution Matrix
%--------------------------------------------------------------------------

fprintf('Computing null distribution for %d mismatched pairs...\n', n_perms);

% Compute all combinations
%-------------------------
[X, Y]    = ndgrid(1:n_trials, 1:n_trials);
all_pairs = [X(:), Y(:)];
all_pairs = all_pairs(all_pairs(:,1) ~= all_pairs(:,2), :);
n_pairs   = size(all_pairs, 1);

if n_pairs~=n_perms
    error('Unexpected number of derangements!')
end

% Compute Correlations
for p_idx = 1:n_perms

    % First, determine the lengths of each segment to pre-allocate memory.
    y_idx    = all_pairs(p_idx, 1);
    pred_idx = all_pairs(p_idx, 2);
        
    % Look up pre-calculated lengths 
    length_y    = lengths_y(y_idx);
    length_pred = lengths_pred(pred_idx);
    len         = min(length_y, length_pred);

    % Determine the amount of circular shift
    %---------------------------------------
    pred_trial = pred{pred_idx};
    if circ_shift && len > 1
        % If fs_audio is provided, ensure shift is at least 1 second
        if ~isempty(fs_audio) && len > fs_audio
            idx_shift = randi([fs_audio, len-1]);
        else
            % If no fs_audio or signal is too short, shift by any random amount
            idx_shift = randi(len-1);
        end
        % Apply the circular shift
        pred_trial = circshift(pred_trial, idx_shift, 2);
    end

    % Perform the correlation computation
    %----------------------------------------------------------------------
    [r(p_idx), err(p_idx)] = mTRFevaluate(y{y_idx}(1:len), pred_trial(1:len), 'dim', dim, 'corr', corr_metric);

    % Update progress indicator
    %----------------------------------------------------------------------
    % Check if the current iteration is an update point or the very last one.
    if mod(p_idx, update_step) == 0 || p_idx == n_perms
        fprintf('\nProcessed %d / %d deranged permutations.', p_idx, n_perms);
    end

end % Loop over permutations
fprintf('\nPermutation analysis complete.\n');

% Package results into the output struct
%--------------------------------------------------------------------------
% Compute and store summary statistics for this subset size 

stats              = struct();
stats.r            = r;
stats.err          = err;
stats.r_mean       = mean(r);
stats.r_std        = std(r);
stats.r_prctile    = prctile(r, [2.5, 25, 50, 75, 97.5]);
stats.n_perms_used = n_perms;

end