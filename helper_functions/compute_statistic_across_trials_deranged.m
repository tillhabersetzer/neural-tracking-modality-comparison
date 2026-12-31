function [stats] = compute_statistic_across_trials_deranged(y, pred, n_perms, dim, corr_metric, circ_shift, fs_audio, subset_sizes_to_test)
%--------------------------------------------------------------------------
% Till Habersetzer, 06.09.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
% 
%   DESCRIPTION:
%   Generates a null distribution for a correlation metric by creating
%   intentionally mismatched ("deranged") pairings between two datasets,
%   `y` (ground truth) and `pred` (predictions). This is used to
%   establish a chance-level baseline for model performance.
%
%   The function iterates through a user-specified vector of subset sizes (k).
%   For each k, it performs `n_perms` permutations by creating "deranged pairings":
%     1. A random k-subset of trials is drawn from `y`.
%     2. A different random k-subset of trials is drawn from `pred`.
%     3. The two subsets are paired up such that no trial is matched with
%        its original counterpart (i.e., there are no "fixed points").
%
%   An optional circular time shift can be applied to the `pred` data in
%   each pairing to further decorrelate the signals.
%
%   NOTES:
%   - The function uses a highly efficient enumeration method for the k=1 case.
%   - For k>1, it uses fast random sampling with a "shuffle-on-collision"
%     method that is much faster than pure rejection sampling.
%   - The local helper function `calculate_deranged_combinations` requires
%     the Symbolic Math Toolbox for high-precision counting.
%
%   DEPENDENCIES:
%   - MATLAB's Symbolic Math Toolbox.
%   - An evaluation function like `mTRFevaluate` to compute the correlation.
%
%   INPUTS:
%   y           (cell array):  1xN cell array of ground truth data.
%   pred        (cell array):  1xN cell array of predicted data.
%   n_perms     (integer):     Number of random permutations for each subset size.
%   dim         (integer):     Dimension parameter for the evaluation function.
%   corr_metric (string):      Correlation metric (e.g., 'Pearson').
%   circ_shift  (logical):     If true, applies a random circular shift to `pred`.
%
%   OPTIONAL INPUTS:
%   fs_audio    (integer):     Sampling frequency. If provided, ensures circular
%                              shift is at least 1 second.
%   subset_sizes_to_test (vector): A vector of integers specifying which subset
%                              sizes to test (e.g., [1, 5, 10, 20, 40]).
%                              If not provided, defaults to testing all sizes: 1:N.
%
%   OUTPUTS:
%   stats       (struct):      A structure containing the null distribution results.
%     .r            (matrix):  Raw correlation values [num_subset_sizes x n_perms].
%     .r_mean       (vector):  Mean correlation for each subset size.
%     .r_std        (vector):  Standard deviation for each subset size.
%     .r_prctile    (matrix):  Percentiles [2.5, 25, 50, 75, 97.5] for each subset size.
%     .n_trials     (vector):  The vector of subset sizes that were tested.
%     .n_perms_used (vector):  Actual number of permutations run for each subset size.
%
%--------------------------------------------------------------------------

%--------------------------------------------------------------------------
% Hardcoded Parameters (for debugging or specific script execution)
%--------------------------------------------------------------------------
% y                    = epochs_audio;
% pred                 = pred_audio;
% n_perms              = 1000;
% dim                  = settings.decoding.decoder.dim;
% corr_metric          = settings.decoding.decoder.corr_metric;
% circ_shift           = true;
% fs_audio             = 64;
% subset_sizes_to_test = [1, 2, 5, 10, 20, 40];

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

% Handle optional arguments
%--------------------------------------------------------------------------
if nargin < 7
    fs_audio = []; 
end
if nargin < 8 || isempty(subset_sizes_to_test)
    % Default behavior: test every subset size from 1 to N.
    subset_sizes_to_test = 1:n_trials_total;
end

% Pre-calculate all trial lengths 
all_lengths_y    = cellfun(@length, y);
all_lengths_pred = cellfun(@length, pred);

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

% Main Loop: Iterate over the number of trials to combine 
%--------------------------------------------------------------------------
loop_idx = 0;

for subset_size = subset_sizes_to_test
    loop_idx = loop_idx + 1;

    % SPECIAL CASE (k=1): Fast enumeration and unique subsampling
    %------------------------------------------------------------
    if subset_size == 1

        fprintf('Using fast enumeration method for subset size 1...\n');
        [X, Y]       = ndgrid(1:n_trials_total, 1:n_trials_total);
        all_k1_pairs = [X(:), Y(:)];
        all_k1_pairs = all_k1_pairs(all_k1_pairs(:,1) ~= all_k1_pairs(:,2), :);
        
        total_possible = size(all_k1_pairs, 1);
        n_perms_to_run = min(n_perms, total_possible);
        
        if n_perms_to_run < total_possible
            subset_idx  = randperm(total_possible, n_perms_to_run);
            final_pairs = all_k1_pairs(subset_idx, :);
        else
            final_pairs = all_k1_pairs;
        end
        
        combinations_y    = final_pairs(:, 1);
        combinations_pred = final_pairs(:, 2);
    
    % GENERAL CASE (k>1): Always use fast random sampling
    %----------------------------------------------------
    else

        % Use a fast pre-check before the slow symbolic calculation
        %----------------------------------------------------------
        % Temporarily disable the precision warning for the fast pre-check
        warning('off', 'MATLAB:nchoosek:LargeCoefficient');
        fast_check_total = nchoosek(n_trials_total, subset_size);
        warning('on', 'MATLAB:nchoosek:LargeCoefficient'); % Turn it back on
        
        if fast_check_total > 1000*n_perms
            % If standard combinations are effectively infinite, so are the derangements.
            total_possible_perms = Inf;
        else
            % Otherwise, get the exact count using the symbolic helper function.
            total_possible_perms = calculate_deranged_combinations(n_trials_total, subset_size);
        end

        % Determine the number of permutations to run and issue warnings 
        %---------------------------------------------------------------
        if n_perms > total_possible_perms
            warning('For k=%d, requested n_perms (%d) exceeds total pairings (%s). Capping at the maximum.', subset_size, n_perms, char(total_possible_perms));
            % Cap the number of runs at the theoretical maximum
            n_perms_to_run = double(total_possible_perms);
            
        elseif n_perms >= 0.05 * double(total_possible_perms)
            warning('For k=%d, requested n_perms (%d) is a large fraction of total pairings (%s). Duplicates likely.', subset_size, n_perms, char(total_possible_perms));
            % Use the user-requested number of permutations
            n_perms_to_run = n_perms;
        else
            % Default case: n_perms is a small fraction, no warning needed
            n_perms_to_run = n_perms;
        end

        % Generate all random pairings in a vectorized helper function
        [combinations_y, combinations_pred] = generate_random_derangements(n_trials_total, subset_size, n_perms_to_run);

    end

    n_perms_used(loop_idx) = n_perms_to_run;

    % Inner Loop: Process each generated pairing 
    %-------------------------------------------
    r_temp = nan(1, n_perms_to_run);

    for perm_idx = 1:n_perms_to_run

        % Prepare data segments for concatenation
        %----------------------------------------

        % First, determine the lengths of each segment to pre-allocate memory.
        y_indices    = combinations_y(perm_idx, :);
        pred_indices = combinations_pred(perm_idx, :);
        
        % Look up pre-calculated lengths 
        lengths_y       = all_lengths_y(y_indices);
        lengths_pred    = all_lengths_pred(pred_indices);
        segment_lengths = min(lengths_y, lengths_pred);

        % Prepare all segments in cell arrays before concatenation
        y_segments    = cell(1, subset_size);
        pred_segments = cell(1, subset_size);

        for trial_idx_in_subset = 1:subset_size

            y_idx    = y_indices(trial_idx_in_subset);
            pred_idx = pred_indices(trial_idx_in_subset);
            len      = segment_lengths(trial_idx_in_subset);

            % Get the prediction trial and apply optional circular shift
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

            % Store the prepared (truncated and shifted) segments
            y_segments{trial_idx_in_subset}    = y{y_idx}(1:len);
            pred_segments{trial_idx_in_subset} = pred_trial(1:len);

        end % Loop over concatenated trials

        % Concatenate all prepared segments at once
        %------------------------------------------
        y_concat    = [y_segments{:}];
        pred_concat = [pred_segments{:}];

        % Perform the correlation computation
        %------------------------------------  
        r_temp(perm_idx) = mTRFevaluate(y_concat, pred_concat, 'dim', dim, 'corr', corr_metric);

    end % Loop over permutations

    % Compute and store summary statistics for this subset size 
    %----------------------------------------------------------
    r(loop_idx, 1:n_perms_to_run) = r_temp;
    r_mean(loop_idx)              = mean(r_temp, 'omitnan'); 
    r_std(loop_idx)               = std(r_temp, 'omitnan');
    r_prctile(loop_idx, :)        = prctile(r_temp, [2.5, 25, 50, 75, 97.5]);

    % Check if the current iteration is an update point or the very last one.
    if mod(loop_idx, update_step) == 0 || loop_idx == num_points_to_test
        fprintf('Processed %d deranged permutations for subset size %d (%d/%d).\n', n_perms_to_run, subset_size, loop_idx, num_points_to_test);
    end

end % End loop over subset sizes

% Package Results into the Output Struct
%--------------------------------------------------------------------------
stats              = struct();
stats.r            = r;
stats.r_mean       = r_mean;
stats.r_std        = r_std;
stats.r_prctile    = r_prctile;
stats.n_trials     = subset_sizes_to_test'; 
stats.n_perms_used = n_perms_used;

fprintf('Analysis complete.\n');

%% LOCAL FUNCTIONS
%--------------------------------------------------------------------------

function [count] = calculate_deranged_combinations(n, k)
%--------------------------------------------------------------------------
% Till Habersetzer, 03.09.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de  
%
%   DESCRIPTION:
%   This function implements the formula for "partial derangements". It
%   calculates the number of ways to first choose a subset of k items from n,
%   and then match them to a new, distinct subset of k items (also from n)
%   such that there are no fixed points (no item is matched to itself).
%
%   The function uses the Symbolic Math Toolbox to handle the very large
%   integers that result from the factorial calculations, ensuring exact
%   precision.
%
%   FORMULA BREAKDOWN:
%   The calculation follows the structure: Count(n,k) = C(n,k) * D(n,k)
%
%   1. C(n,k) = nchoosek(n,k)
%      Represents the number of ways to choose the initial subset of k items
%      from the total pool of n.
%
%   2. D(n,k) = sum_{j=0 to k} [(-1)^j * C(k,j) * P(n-j, k-j)]
%      Represents the number of partial derangements. This is the number of
%      ways to map the k chosen items to a new, distinct set of k items from
%      the pool of n with no fixed points. It is calculated via the
%      Principle of Inclusion-Exclusion, where:
%
%      - C(k,j): The number of ways to choose j items to be fixed points
%        (which we will subtract/add).
%      - P(n-j, k-j) = (n-j)! / (n-k)!: The number of ways to arrange the
%        remaining (k-j) items into the remaining (n-j) available slots.
%
%   INPUTS:
%   n (integer): The total number of items in the original pool.
%   k (integer): The size of the subset to be chosen.
%
%   OUTPUTS:
%   count (symbolic integer): The total number of possible combinations.
%
%   EXAMPLE:
%   >> count = calculate_deranged_combinations(40, 3);
%   >> disp(count)
%   542876360
%
%--------------------------------------------------------------------------

% Use symbolic variables for exact, high-precision integer arithmetic
n_sym = sym(n);
k_sym = sym(k);

% Calculate the outer combination C(n,k) 
%----------------------------------------------------------------------
% This is the number of ways to choose the initial subset of k items.
combinations_nk = nchoosek(n_sym, k_sym);

% Calculate the summation term D(n,k)
%----------------------------------------------------------------------
% This is the number of ways to create a deranged mapping for a given subset.
sum_val = sym(0);
for j = 0:k
    j_sym = sym(j);
    
    % The alternating sign: (-1)^j
    term_sign = (-1)^j_sym;
    
    % The inner combination: C(k,j)
    term_comb = nchoosek(k_sym, j_sym);
    
    % The permutation part: P(n-j, k-j), calculated as (n-j)! / (n-k)!
    % The symbolic toolbox handles large factorials automatically.
    term_perm = factorial(n_sym - j_sym) / factorial(n_sym - k_sym);
    
    % Add the component for this value of j to the total sum
    sum_val = sum_val + term_sign * term_comb * term_perm;
end

% Final Result: Multiply the two parts 
%-------------------------------------
count = combinations_nk * sum_val;

end % End of local function

function [y_indices_mat, pred_indices_mat] = generate_random_derangements(n, k, num_samples)
%--------------------------------------------------------------------------
% Till Habersetzer, 04.09.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de  
%
%   DESCRIPTION:
%   Generates `num_samples` random "deranged pairings". Each pairing
%   consists of two k-subsets of indices ('y' and 'pred') drawn from a
%   pool of `n` items. The pairing is guaranteed to have no fixed points,
%   meaning the i-th element of the y-subset is never identical to the i-th
%   element of the pred-subset. 
%
%   This is achieved using an efficient "shuffle-on-collision" method. It 
%   generates an initial pairing and, if any fixed points exist, it 
%   repeatedly shuffles the 'pred' subset until the derangement condition 
%   is met. This is significantly faster than pure rejection sampling.
%
%   INPUTS:
%   n           (integer): The total number of items in the pool (i.e., 1:n).
%   k           (integer): The size of each subset to draw.
%   num_samples (integer): The number of random deranged pairings to generate.
%
%   OUTPUTS:
%   y_indices_mat    (matrix): A `num_samples`-by-`k` matrix where each row
%                              is a randomly selected "start" subset.
%   pred_indices_mat (matrix): A `num_samples`-by-`k` matrix where each row
%                              is the corresponding "deranged partner" subset.
%
%--------------------------------------------------------------------------

y_indices_mat    = zeros(num_samples, k);
pred_indices_mat = zeros(num_samples, k);

for i = 1:num_samples

    y_idcs    = randperm(n, k);
    pred_idcs = randperm(n, k); 
    % If there's a collision, just shuffle the partner set until it's valid.
    % This is much faster than creating a whole new random set
    while any(y_idcs == pred_idcs)
        pred_idcs = pred_idcs(randperm(k)); % Shuffle existing indices
    end
        
    y_indices_mat(i, :)    = y_idcs;
    pred_indices_mat(i, :) = pred_idcs;
end

end % End of local function


end % End of function