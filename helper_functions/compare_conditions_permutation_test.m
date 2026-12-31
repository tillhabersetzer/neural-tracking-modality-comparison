function results = compare_conditions_permutation_test(stats, n_perms, tail, apply_fdr)
%--------------------------------------------------------------------------
% Till Habersetzer, 10.10.2025 (Revision: 16.01.2026)
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   Performs a large-scale permutation testing analysis across all unique
%   pairwise combinations of conditions (**fields**) within a data struct.
%   The function handles data with multiple **trials** per condition and
%   automatically removes **NaN** values from each trial before testing.
%   The core statistical test is performed using a fast, **vectorized**
%   method for computational efficiency.
%
%   STATISTICAL LOGIC:
%   For each contrast (Field1 vs. Field2), the function computes:
%   Difference = Mean(Field1) - Mean(Field2).
%   P-values are calculated by pooling data and shuffling group assignments 
%   across n_perms iterations.
%
%   WORKFLOW:
%   1.  **Configuration:** Receives 'stats' struct, 'n_perms', 'tail', and 
%       optional 'apply_fdr' flag.
%   2.  **Contrast Generation:** Identifies all fields and creates a non-
%       redundant list of unique pairwise contrasts (Field 1 vs Field 2).
%   3.  **Data Validation:** Confirms that the number of trials listed in 
%       '.n_trials' matches the number of rows in the '.r' data matrix.
%   4.  **Iterative Testing:** Loops through each contrast and trial. 
%       NaN values are removed before calculating the observed mean difference 
%       (Mean_Field1 - Mean_Field2).
%   5.  **Vectorized Permutation:** For each trial, all 'n_perms' group 
%       shuffles are generated and processed simultaneously as matrix operations.
%   6.  **P-Value Calculation:** Calculates the p-value for the trial based 
%       on the specified 'tail' ('two', 'right', or 'left') using the 
%       conservative (B + 1) / (M + 1) formula.
%   7.  **Global FDR Correction:** If enabled, concatenates p-values from ALL 
%       contrasts and applies a global Benjamini-Hochberg correction.
%   8.  **Results Aggregation:** Stores p-values, adjusted p-values, and 
%       permuted distributions in a structured output.
%
%   INPUTS:
%   - stats:      Struct where each field contains:
%                   .r        [n_trials x n_samples] data matrix.
%                   .n_trials [1 x n_trials] trial index vector.
%   - n_perms:    Integer. Number of permutations (e.g., 1000).
%   - tail:       String. 'two' (two-sided), 'right' (F1 > F2), 'left' (F1 < F2).
%   - apply_fdr:  Logical. If true, applies Benjamini-Hochberg FDR correction 
%                 globally
%
%   OUTPUTS:
%   -   **results:** A struct containing analysis parameters and results. It
%       includes fields 'tail' and 'n_perms'. Each subsequent field
%       represents a tested contrast (e.g., 'snr1_vs_snr2') and contains:
%         - .p_values:        [n_trials x 1] vector of p-values.
%         - .p_values_adj:    [n_trials x 1] vector of FDR-adjusted p-values.
%         - .diffs_observed:  [n_trials x 1] of observed mean differences.
%         - .diffs_permuted:  [n_trials x n_perms] of permuted differences.
%         - .n_trials:        Scalar count of trials analyzed.
%         - .n_samples_distr: [n_trials x 2] matrix of sample counts for
%                             [distr1, distr2] after NaN removal for each trial.
%
%   USAGE:
%   % Create a sample stats struct
%   stats.snr1.r = randn(10, 50); 
%   stats.snr1.n_trials = 1:10;
%   stats.snr2.r = randn(10, 50) + 0.5; 
%   stats.snr2.n_trials = 1:10;
%
%   % Run all pairwise tests with 5000 permutations and FDR correction
%   results = compare_conditions_permutation_test(stats, 5000, 'right', true);
%--------------------------------------------------------------------------

% Input Validation
%-----------------
narginchk(3, 4);
if nargin < 4 || isempty(apply_fdr)
    apply_fdr = false;
end

if ~isstruct(stats)
    error('Input "stats" must be a struct.'); 
end

validatestring(tail, {'two', 'right', 'left'});

% Setup Contrasts
%----------------
field_names = fieldnames(stats);
n_fields    = numel(field_names);
if n_fields < 2
    error('Input struct "stats" must have at least two fields to compare.');
end

% Create all unique pairs of indices to compare
%----------------------------------------------
[L, U]      = meshgrid(1:n_fields, 1:n_fields);
mask        = L > U;
contrasts   = [L(mask), U(mask)];
n_contrasts = size(contrasts, 1);
fprintf('Found %d fields. Performing %d unique pairwise permutation tests...\n', n_fields, n_contrasts);

% Initialize Output 
%------------------
results         = struct();
results.tail    = tail;
results.n_perms = n_perms;

% Loop Over Contrasts 
%--------------------
for contr_idx = 1:n_contrasts

    idx1 = contrasts(contr_idx, 1);
    idx2 = contrasts(contr_idx, 2);
    
    field1 = field_names{idx1};
    field2 = field_names{idx2};
    
    data1 = stats.(field1).r;
    data2 = stats.(field2).r;

    % Get the trials from the length of the stored trial vector
    n_trials1 = stats.(field1).n_trials;
    n_trials2 = stats.(field2).n_trials;

    % Validate that the stored count matches the actual data size (number of rows)
    if length(n_trials1) ~= size(data1, 1)
        error('Mismatch for field "%s": Length of .n_trials vector (%d) does not match actual data rows (%d).', field1, length(n_trials1), size(data1, 1));
    end
    if length(n_trials2) ~= size(data2, 1)
        error('Mismatch for field "%s": Length of .n_trials vector (%d) does not match actual data rows (%d).', field2, length(n_trials2), size(data2, 1));
    end

    % Use the minimum of the (now validated) trial counts for the analysis
    n_trials = min(length(n_trials1), length(n_trials2));

    diffs_observed  = zeros(n_trials, 1);
    diffs_permuted  = zeros(n_trials, n_perms);
    p_values        = zeros(n_trials, 1);
    n_samples_distr = zeros(n_trials,2);
    
    % Loop Over Trials 
    %-----------------
    % Define the interval for progress updates (every 10%)
    update_step = max(1, floor(n_trials / 10));

    for trl_idx = 1:n_trials

        % Get data for the current trial first
        distr1 = data1(trl_idx, :);
        distr2 = data2(trl_idx, :);

        % Remove NaNs from each distribution, e.g. for
        % sorted_without_replacement
        distr1 = distr1(~isnan(distr1));
        distr2 = distr2(~isnan(distr2));

        n_samples_distr(trl_idx,1) = length(distr1);
        n_samples_distr(trl_idx,2) = length(distr2);

        % Calculate observed difference AFTER getting trial data 
        diffs_observed(trl_idx) = mean(distr1) - mean(distr2);

        % Pool data for permutation
        distr_all     = [distr1(:)', distr2(:)'];
        n_samples1    = numel(distr1);
        n_samples_all = numel(distr_all);

        % Compute permutation distribution
        %---------------------------------
        % Vectorizing Permutation

        % Create n_perms columns of shuffled indices
        [~, rand_indices] = sort(rand(n_samples_all, n_perms), 1); % each column is sorted along rows

        % Create a matrix where each column is a shuffled dataset
        shuffled_matrix = distr_all(rand_indices);

        % Split into two matrices for the new groups
        new_distr1_matrix = shuffled_matrix(1:n_samples1, :);
        new_distr2_matrix = shuffled_matrix(n_samples1+1:end, :);
        
        % Compute all permuted differences in one matrix operation
        perm_diff_vector = mean(new_distr1_matrix, 1) - mean(new_distr2_matrix, 1);

        diffs_permuted(trl_idx, :) = perm_diff_vector;
        % End of Vectorization 
        
        % OLD
        % Loop over permutations
        % for perm_idx = 1:n_perms
        % 
        %     distr_shuffled                   = distr_all(randperm(n_samples_all));
        %     new_distr1                       = distr_shuffled(1:n_samples1);
        %     new_distr2                       = distr_shuffled(n_samples1+1:end);
        %     diffs_permuted(trl_idx,perm_idx) = mean(new_distr1) - mean(new_distr2);
        % 
        % end

        % Calculate p-value for the current trial
        %------------------------------------------------------------------
        % Using (Count + 1) / (Perms + 1) for statistical robustness

        switch tail
            case 'two'
                count = sum(abs(diffs_permuted(trl_idx,:)) >= abs(diffs_observed(trl_idx)));
            case 'right'
                count = sum(diffs_permuted(trl_idx,:) >= diffs_observed(trl_idx));
            case 'left'
                count = sum(diffs_permuted(trl_idx,:) <= diffs_observed(trl_idx));
        end

        % Store the single p-value for the current trial
        p_values(trl_idx) = (count + 1) / (n_perms + 1);

        % Check if the current iteration is an update point or the very last one.
        if mod(trl_idx, update_step) == 0 || trl_idx == n_trials
            fprintf('Processed %d permutations for trial %d/%d.\n', n_perms, trl_idx, n_trials);
        end

    end
    fprintf('Processed contrast %d/%d: %s vs. %s\n', contr_idx, n_contrasts, field1, field2);
  
    % Store Results for the current contrast
    %-----------------------------------------
    contrast_name                           = sprintf('%s_vs_%s', field1, field2);
    results.(contrast_name).diffs_observed  = diffs_observed;
    results.(contrast_name).diffs_permuted  = diffs_permuted;
    results.(contrast_name).p_values        = p_values;
    results.(contrast_name).n_trials        = sort(intersect(n_trials1,n_trials2));
    results.(contrast_name).n_samples_distr = n_samples_distr;

end

% Apply optional FDR correction 
%--------------------------------------------------------------------------

if apply_fdr

    % Collect all p-values into a single vector
    all_p_values    = [];
    contrast_fields = fieldnames(results);
    % Remove non-contrast fields like 'tail' or 'n_perms'
    contrast_fields = contrast_fields(structfun(@isstruct, results));
    
    for f = 1:numel(contrast_fields)
        all_p_values = [all_p_values; results.(contrast_fields{f}).p_values];
    end
    
    % Apply FDR correction globally (Benjamini-Hochberg)
    all_p_adj = mafdr(all_p_values, 'BHFDR', true);
    
    % Redistribute the adjusted p-values back to the structure
    current_idx = 1;
    for f = 1:numel(contrast_fields)
        n_p_in_this_field                         = numel(results.(contrast_fields{f}).p_values);
        results.(contrast_fields{f}).p_values_adj = all_p_adj(current_idx : current_idx + n_p_in_this_field - 1);
        current_idx                               = current_idx + n_p_in_this_field;
    end
    
    fprintf('FDR correction applied.\n');
end

fprintf('Permutation tests complete.\n');

end