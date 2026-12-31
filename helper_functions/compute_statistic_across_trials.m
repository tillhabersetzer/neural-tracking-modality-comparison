function [stats] = compute_statistic_across_trials(y, pred, n_perms, dim, corr_metric, subset_sizes_to_test, draw_with_replacement, circ_shift, fs_audio)
%--------------------------------------------------------------------------
% Till Habersetzer, 17.09.2025 (Revision: 16.01.2026)
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   Evaluates how a correlation metric between matched datasets (`y`, `pred`)
%   changes as data from more trials are combined. The function iterates
%   through a user-specified vector of subset sizes (k).
%
%   For each k, it generates a distribution of correlations by repeatedly
%   sampling random combinations of trials. It also calculates a baseline
%   correlation using a non-random, sequential subset of trials (1:k). The
%   function uses a hybrid strategy for generating random combinations,
%   automatically choosing the most efficient method based on the problem size.
%
%   If `circ_shift` is enabled, the function applies a random circular shift 
%   to the `pred` data for each trial before concatenation. This is 
%   commonly used to generate a "chance level" distribution by breaking 
%   the temporal relationship between stimulus and response. 
%
%   DEPENDENCIES:
%   - Requires an evaluation function (e.g., `mTRFevaluate`).
%
%   INPUTS:
%   y           (cell array):  1xN cell array of ground truth data.
%   pred        (cell array):  1xN cell array of predicted data.
%   n_perms     (integer):     Number of random combinations for each subset size.
%   dim         (integer):     Dimension parameter for the evaluation function.
%   corr_metric (string):      Name of the correlation metric (e.g., 'Pearson').
%
%   OPTIONAL INPUTS:
%   subset_sizes_to_test (vector): A vector of integers specifying which subset
%                              sizes to test (e.g., [1, 5, 10, 20, 40]).
%                              If not provided, defaults to testing all sizes: 1:N.
%
%   draw_with_replacement (logical): A flag to control the sampling strategy for trials
%                              *within* each subset.
%                              - `false` (Default): Trials within each generated
%                                subset are unique (sampling without replacement, e.g., `[1, 5, 9]`).
%                              - `true`: Trials within each subset are drawn with
%                                replacement and may contain duplicates (bootstrapping, e.g., `[1, 5, 1]`).
%
%                              Note: This primarily affects how individual combinations are
%                              formed. The method of drawing the combinations themselves
%                              (unique vs. potentially repeated) is determined automatically
%                              for computational efficiency.
%
%   circ_shift  (logical):     If true, applies random circular shifts to pred 
%                              segments to estimate chance levels (default: false).
%   fs_audio    (integer):     Sampling frequency. If provided, the circular 
%                              shift is at least 1 second (default: []).
%
%   OUTPUTS:
%   stats       (struct):      A structure containing the analysis results.
%     .r            (matrix):  Raw correlations [num_subset_sizes x n_perms].
%     .r_mean       (vector):  Mean correlation for each subset size.
%     .r_std        (vector):  Standard deviation for each subset size.
%     .r_prctile    (matrix):  Key percentiles [2.5, 25, 50, 75, 97.5] for each subset size.
%     .r_orig       (vector):  Correlation from a non-permuted, sequential subset of trials (i.e., trials 1:`subset_size`).
%     .n_trials     (vector):  The vector of subset sizes that were tested.
%     .n_perms_used (vector):  Actual number of combinations run for each subset size.
%--------------------------------------------------------------------------

%--------------------------------------------------------------------------
% Hardcoded Parameters (for debugging or specific script execution)
%--------------------------------------------------------------------------
% y                     = epochs_audio;
% pred                  = pred_audio;
% n_perms               = 1000;
% dim                   = settings.decoding.decoder.dim;
% corr_metric           = settings.decoding.decoder.corr_metric;
% subset_sizes_to_test  = [1, 2, 5, 10, 20, 40];
% draw_with_replacement = false;

% Fix parameters for code
sampling_ratio_threshold    = 0.05;
enumerate_feasibility_limit = 200000; % Practical limit for generating all combinations

% Input Validation and Preparation
%--------------------------------------------------------------------------
% Ensure all cell entries are 1xN row vectors for consistent indexing
pred = cellfun(@(x) x(:).', pred, 'UniformOutput', false);
y    = cellfun(@(x) x(:).', y,    'UniformOutput', false);
% This ensures the cell array is a 1xN row, not an Nx1 column.
pred = pred(:).';
y    = y(:).';

% Get the total number of trials available
n_trials_total = length(y);
if n_trials_total ~= length(pred)
    error('The number of trials in y and pred must be the same!');
end

% Handle Optional Inputs
if nargin < 9
    fs_audio = []; 
end

if nargin < 8
    circ_shift = false;
end

if nargin < 7 || isempty(draw_with_replacement)
    draw_with_replacement = false; % Default to the hybrid strategy
end

if nargin < 6 || isempty(subset_sizes_to_test)
    % Default behavior: test every subset size from 1 to N.
    subset_sizes_to_test = 1:n_trials_total;
end

% Pre-calculate all trial lengths 
pred_lengths = cellfun(@length, pred);

% Define the subset sizes to test 
%--------------------------------------------------------------------------
% Ensure it's a unique, sorted row vector for clean processing.
subset_sizes_to_test = unique(subset_sizes_to_test(:).'); 

% Check if values are valid integers within the possible range.
if ~all(mod(subset_sizes_to_test, 1) == 0) || any(subset_sizes_to_test < 1) || any(subset_sizes_to_test > n_trials_total)
    error('`subset_sizes_to_test` must contain integers between 1 and the total number of trials (%d).', n_trials_total);
end

num_points_to_test = length(subset_sizes_to_test);
fprintf('Starting analysis for %d total trials, testing %d specified subset sizes.\n', n_trials_total, num_points_to_test);
update_step = max(1, floor(num_points_to_test / 10));

% Initialize Data Structures
%--------------------------------------------------------------------------
r            = nan(num_points_to_test, n_perms);
r_std        = nan(num_points_to_test,1);
r_mean       = nan(num_points_to_test,1);
r_prctile    = nan(num_points_to_test,5); % 2.5, 25, 50 (median), 75, 97.5 percentile
n_perms_used = nan(num_points_to_test,1);
r_orig       = nan(num_points_to_test,1);

% Main Loop: Iterate over the number of trials to combine
%--------------------------------------------------------------------------
% subset_size is the number of trials we are combining in this iteration (e.g., combine 3 trials).
loop_idx = 0; 

for subset_size = subset_sizes_to_test
    loop_idx = loop_idx + 1;
    
    % Determine whether to use all combinations or to sample
    %-------------------------------------------------------
    % Determine combination generation strategy based on 5% threshold

    % Calculate the number of all possible unique combinations
    % Temporarily disable the precision warning for the fast pre-check
    warning('off', 'MATLAB:nchoosek:LargeCoefficient');
    total_combinations = nchoosek(n_trials_total, subset_size);
    warning('on', 'MATLAB:nchoosek:LargeCoefficient'); % Turn it back on

    % Condition to switch to the more precise "enumerate and subsample" method
    use_enumerate_and_subsample = (n_perms > sampling_ratio_threshold * total_combinations) && ...
                                  (total_combinations <= enumerate_feasibility_limit);

    % Strategy 1: Total combinations are manageable and n_perms is a large fraction.
    % Generate ALL unique combinations, then draw a random, unique subset.
    %-------------------------------------------------------------------------------
    if use_enumerate_and_subsample

        % Optional: Draw with replacement to increase number of comibations
        % to n_perms
        if draw_with_replacement 
            n_comb_to_run = n_perms;
            combinations  = randi(n_trials_total, [n_comb_to_run, subset_size]); % Generate array

        % Only consider unique combinations
        else
            all_combinations = nchoosek(1:n_trials_total, subset_size);
            n_comb_to_run    = min(n_perms, total_combinations);
            subset_indices   = randperm(total_combinations, n_comb_to_run);
            combinations     = all_combinations(subset_indices, :);
        end

    % Strategy 2: n_perms is a small fraction OR total combinations is too large.
    % Fall back to fast random sampling (with potential for duplicates).
    %----------------------------------------------------------------------------
    else
        n_comb_to_run = n_perms;

        if draw_with_replacement
            combinations = randi(n_trials_total, [n_comb_to_run, subset_size]);
        else
            combinations  = zeros(n_comb_to_run, subset_size);
            for i = 1:n_comb_to_run         
                combinations(i, :) = randperm(n_trials_total, subset_size);
            end
        end

    end

    n_perms_used(loop_idx) = n_comb_to_run;
    
    % Loop over each combination and compute the correlation 
    %-------------------------------------------------------
    r_temp = nan(1, n_comb_to_run);

    for c_idx = 1:n_comb_to_run

        % Get the indices for the current combination of trials
        trial_indices = combinations(c_idx, :);

        % Assemble concatenated data for this combination 
        %------------------------------------------------
        if circ_shift
            % Slower path: Must loop to apply circshift to each segment
            pred_segments = cell(1, subset_size);
    
            for trial_idx_in_subset = 1:subset_size

                selection_idx = trial_indices(trial_idx_in_subset);
                pred_trial    = pred{selection_idx};
                len           = pred_lengths(selection_idx);
                
                if len > 1
                    if ~isempty(fs_audio) && len > fs_audio
                        idx_shift = randi([fs_audio, len - 1]);
                    else
                        idx_shift = randi(len - 1);
                    end
                    pred_segments{trial_idx_in_subset} = circshift(pred_trial, idx_shift, 2);
                else
                    pred_segments{trial_idx_in_subset} = pred_trial;
                end
            end
            pred_concat = [pred_segments{:}];
        else
            % Fast path: No circular shift, so concatenate directly
            pred_concat = [pred{trial_indices}];
        end

        % 'y' data is always concatenated directly using the same indices
        y_concat = [y{trial_indices}];

        % Perform the correlation computation
        %------------------------------------
        r_temp(c_idx) = mTRFevaluate(y_concat, pred_concat, 'dim', dim, 'corr', corr_metric);

    end % Loop over combinations

    % Compute and store summary statistics for this subset size 
    %----------------------------------------------------------
    r(loop_idx, 1:n_comb_to_run) = r_temp;
    r_mean(loop_idx)             = mean(r_temp, 'omitnan');
    r_std(loop_idx)              = std(r_temp, 'omitnan');
    r_prctile(loop_idx, :)       = prctile(r_temp, [2.5, 25, 50, 75, 97.5]);

    % Append original data
    %---------------------
    y_concat    = [y{1:subset_size}];
    pred_concat = [pred{1:subset_size}];
    
    [r_orig(loop_idx), ~] = mTRFevaluate(y_concat, pred_concat,'dim',dim,'corr',corr_metric);

    % Check if the current iteration is an update point or the very last one.
    if mod(loop_idx, update_step) == 0 || loop_idx == num_points_to_test
        fprintf('Processed %d permutations for subset size %d (%d/%d).\n', n_comb_to_run, subset_size, loop_idx, num_points_to_test);
    end

end % End loop over subset sizes

% Package Results into the Output Struct
%--------------------------------------------------------------------------
stats              = struct();
stats.r_orig       = r_orig;
stats.r            = r;
stats.r_mean       = r_mean;
stats.r_std        = r_std;
stats.r_prctile    = r_prctile;
stats.n_trials     = subset_sizes_to_test';
stats.n_perms_used = n_perms_used;

fprintf('Analysis complete.\n');

end % End of function