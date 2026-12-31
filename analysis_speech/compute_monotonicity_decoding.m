function compute_monotonicity_decoding(subjects, conditions, settings, freq_settings, intgrwin_settings, tasks)
%--------------------------------------------------------------------------
% Till Habersetzer, 29.09.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
% 
% Description:
%   Computes and aggregates monotonicity statistics for a neural decoding
%   analysis. This function iterates through a pre-defined list of tasks,
%   loading the corresponding prediction accuracy results (correlation values)
%   for each subject, condition, sensor type, and analysis parameter combination.
%
%   It calculates three distinct monotonicity metrics to quantify the
%   relationship between signal-to-noise ratio (SNR) and decoding accuracy.
%
% Key Steps:
%   1.  **Initialization:** Generates dimension labels (subjects, sessions)
%       and preallocates 5D NaN matrices to store the results efficiently.
%   2.  **Task Iteration:** Loops through each task defined in the `tasks`
%       struct array.
%   3.  **Data Loading:** For each task, it finds the correct result indices
%       and loads the pre-computed prediction accuracy data (r-values vs. SNR).
%   4.  **Metric Calculation:** Computes three monotonicity metrics:
%       a.  **Neighboring Score:** The proportion of adjacent SNR steps
%           that show a strict increase in accuracy (r(i+1) > r(i)).
%       b.  **Spearman's Rho:** The rank correlation between SNR and accuracy.
%       c.  **Lesenfants Score:** The metric from Lesenfants et al. (2019),
%           quantifying global monotonicity based on pairwise comparisons
%           (implemented without a significance threshold).
%       d.  **Weighted Spearman:** Spearman's rho weighted by the effective
%           dynamic range (Max - Baseline), used to prioritize parameters
%           that show both high monotonic quality and high signal gain.
%   5.  **Data Aggregation:** Stores the computed metrics in the preallocated
%       5D matrices.
%   6.  **Grand Averaging:** Calculates the grand average for all metrics
%       across all subjects. For Spearman's rho, both a simple mean and a
%       statistically more robust Fisher-Z transformed mean are computed.
%   7.  **Save Results:** Saves a single .mat file containing all raw scores,
%       grand averages, and dimension labels.
%
% Syntax:
%   compute_monotonicity_decoding(subjects, conditions, settings, freq_settings, intgrwin_settings, tasks)
%
% Inputs:
%   subjects (vector):      Vector of subject numbers (e.g., [1, 2, 4]).
%   conditions (vector):    Vector of condition numbers (e.g., 1:3 for
%                           ses-01, ses-02, ses-pooled).
%   settings (struct):      Main settings struct with paths and parameters.
%   freq_settings (struct): Struct containing all frequency band parameters.
%   intgrwin_settings (struct): Struct with all integration window parameters.
%   tasks (struct array):   A struct array where each element defines a
%                           unique analysis job with fields for bpfreq,
%                           intgrwin, subject, and condition.
%
% Outputs:
%   (None directly, saves a file to disk)
%   - A .mat file is saved to the 'derivatives/monotonicity' directory. The
%     file contains a 'results' struct with the following fields:
%       .monotonicity_neighboring_all:  5D matrix of all neighboring scores.
%       .monotonicity_spearman_all:     5D matrix of all Spearman's rho values.
%       .monotonicity_lesenfants_all:   5D matrix of all Lesenfants scores.
%       .monotonicity_neighboring_gavg: Grand average of neighboring scores.
%       .monotonicity_spearman_gavg:    Grand average (simple mean) of Spearman's rho.
%       .monotonicity_lesenfants_gavg:  Grand average of Lesenfants scores.
%       .monotonicity_spearman_gavg_transformed: Grand average of Spearman's
%         rho, computed using a Fisher-Z transformation (more robust).
%       .subjects, .conditions, .sensors, .freq_settings, .intgrwin_settings:
%         Metadata and dimension labels for the results matrices.
% 
%--------------------------------------------------------------------------

% Generate subjectnames
n_subj       = length(subjects);
subjectnames = cell(1,n_subj);
for sub_idx = 1:n_subj
    subject               = sprintf('sub-%02d',subjects(sub_idx));
    subjectnames{sub_idx} = subject;
end

% Generate sessions
n_cond    = length(conditions);
sessions  = cell(1,n_cond);

for ses_idx = conditions
    session           = sprintf('ses-0%d',ses_idx);
    sessions{ses_idx} = session;
end

% Instantiate sensors
sensors              = settings.analysis.sensors;
n_sens               = length(sensors);

n_freqbands          = size(freq_settings.freqband_pairs,1);
n_integrationwindows = size(intgrwin_settings.integrationwindow_pairs,1);

n_tasks = length(tasks);

%% Import data and compute monotonicity
%--------------------------------------------------------------------------

monotonicity_neighboring_all       = nan(n_subj,n_cond,n_sens,n_freqbands,n_integrationwindows);
monotonicity_spearman_all          = nan(n_subj,n_cond,n_sens,n_freqbands,n_integrationwindows);
monotonicity_lesenfants_all        = nan(n_subj,n_cond,n_sens,n_freqbands,n_integrationwindows);
monotonicity_weighted_spearman_all = nan(n_subj,n_cond,n_sens,n_freqbands,n_integrationwindows);

% Define the interval for progress updates (every 10%)
update_step = max(1, floor(n_tasks / 10));

% Import data from each task
for task_idx = 1:n_tasks
    
    bpfreq    = tasks(task_idx).bpfreq;
    intgrwin  = tasks(task_idx).intgrwin;
    subject   = tasks(task_idx).subject;
    condition = tasks(task_idx).condition;

    freq_idx     = find(ismember(freq_settings.freqband_pairs,bpfreq,'rows'));
    intgrwin_idx = find(ismember(intgrwin_settings.integrationwindow_pairs,intgrwin,'rows'));
    sub_idx      = find(ismember(subjectnames,subject));
    con_idx      = find(ismember(sessions,condition));

    % Rename condition for filename purposes (e.g., 'ses-03' -> 'ses-pooled')
    if strcmp(condition,'ses-03')
        condition = 'ses-pooled';
    end

    % Check data consistency
    %-----------------------
    if isempty(freq_idx)
        error('Frequency band [%.1f %.1f] Hz not found in settings.', bpfreq(1), bpfreq(2));
    end
    if isempty(intgrwin_idx)
        error('Integration window [%d %d] ms not found in settings.', intgrwin(1), intgrwin(2));
    end
    if isempty(sub_idx)
        error('Subject ''%s'' not found in the list of subject names.', subject);
    end
    if isempty(con_idx)
        error('Condition ''%s'' not found in the list of sessions.', condition);
    end

    % Compute monotonicty
    %--------------------
    for sens_idx = 1:n_sens % Loop over all sensors

        sensor = sensors{sens_idx};

        % Import data
        %------------
        fname = sprintf(settings.fnames.prediction_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(intgrwin),'concat_sentences');
        data  = importdata(fullfile(settings.path2decoding_monotonicity(subject),fname));  

        snrs        = data.stats_olsa.snrs; % could also be 1:n_snrs
        corr_values = data.stats_olsa.sorted.r;
        % corr_values_mean = data.stats_olsa.mean_sentence.r; % for later...
        clear data

        % Compute Monotonicity Metric
        %------------------------------------------------------------------

        % 1.) Neighboring Monotonicity Score
        %-----------------------------------
        monotonic_steps = 0;
        total_steps     = length(corr_values) - 1; % There are N-1 steps to compare
        
        for i = 1:total_steps
            % Check if accuracy at step i+1 is greater than at step i
            if corr_values(i) < corr_values(i+1)
                monotonic_steps = monotonic_steps + 1;
            end
        end
        score = monotonic_steps / total_steps;

        monotonicity_neighboring_all(sub_idx,con_idx,sens_idx,freq_idx,intgrwin_idx) = score;

        % 2.) Spearman's Rank Correlation 
        %--------------------------------
        [rho, ~] = corr(snrs(:), corr_values(:), 'Type', 'Spearman');

         monotonicity_spearman_all(sub_idx,con_idx,sens_idx,freq_idx,intgrwin_idx) = rho;

        % 3.) Lesenfants et al. (2019) - Monotonicity Score
        %--------------------------------------------------
        n_corr = length(corr_values);
        
        if n_corr <= 1
            point_scores_mean = 1; % 100%
        else
            point_scores = zeros(1, n_corr);
            denominator  = n_corr - 1;
            
            for i = 1:n_corr
                rho_i = corr_values(i);
                
                lower_correct  = 0;
                higher_correct = 0;
                
                % Compare with lower SNRs (k < i)
                if i > 1
                    lower_correct = sum(corr_values(1:i-1) <= rho_i);
                end
                
                % Compare with higher SNRs (k > i)
                if i < n_corr
                    higher_correct = sum(corr_values(i+1:n_corr) >= rho_i);
                end
                
                % Compute point score
                point_scores(i) = (lower_correct + higher_correct) / denominator;
            end
            
            % Final score is average of all scores
            point_scores_mean = mean(point_scores);
        end
        
        monotonicity_lesenfants_all(sub_idx,con_idx,sens_idx,freq_idx,intgrwin_idx) = point_scores_mean;

        % 4.) Spearman's Rank Correlation weighted with amplitude
        %--------------------------------------------------------
        [rho, ~] = corr(snrs(:), corr_values(:), 'Type', 'Spearman');

        % Clamp negative correlations to 0
        range_val = abs(max(corr_values(:)) - max([0, min(corr_values(:))])); % always positive

        monotonicity_weighted_spearman_all(sub_idx,con_idx,sens_idx,freq_idx,intgrwin_idx) = rho*range_val;

    end % Loop over sensors

    if mod(task_idx, update_step) == 0 || task_idx == n_tasks
        fprintf('Monotonicity for task %-4d/%d computed.\n', task_idx, n_tasks);
    end

end % Loop over tasks


% Add grand average across all subjects
%--------------------------------------
monotonicity_neighboring_gavg       = squeeze(mean(monotonicity_neighboring_all,1,"omitnan"));
monotonicity_spearman_gavg          = squeeze(mean(monotonicity_spearman_all,1,"omitnan")); % Normal average
monotonicity_lesenfants_gavg        = squeeze(mean(monotonicity_lesenfants_all,1,"omitnan"));
monotonicity_weighted_spearman_gavg = squeeze(mean(monotonicity_weighted_spearman_all,1,"omitnan")); % Normal average

% For Spearman's rho, use Fisher Z-transformation for averaging
% Transform all individual rho values to z-scores
z_spearman_all = atanh(monotonicity_spearman_all);
% Compute the mean of the z-scores across subjects (dim 1)
mean_z_spearman = squeeze(mean(z_spearman_all, 1, "omitnan"));
% Transform the mean z-score back to an average rho value
monotonicity_spearman_gavg_transformed = tanh(mean_z_spearman);

% Check: Have a look at computed data
%------------------------------------
% freq_idx     = find(ismember(freqband_pairs,[0.5,4],'rows'));
% intgrwin_idx = find(ismember(integrationwindow_pairs,[0,250],'rows'));
% 
% monotonicity_neighboring_all(:,:,:,freq_idx,intgrwin_idx)
% monotonicity_spearman_all(:,:,:,freq_idx,intgrwin_idx)
% 
% monotonicity_neighboring_gavg(:,:,freq_idx,intgrwin_idx)
% monotonicity_spearman_gavg(:,:,freq_idx,intgrwin_idx)

%% Store and save computed monotonicity
%--------------------------------------------------------------------------

% Update session / condition labels
if any(ismember(sessions,'ses-03'))
    sessions{ismember(sessions,'ses-03')} = 'ses-pooled';
end

results                                        = struct;
results.monotonicity_neighboring_all           = monotonicity_neighboring_all;
results.monotonicity_spearman_all              = monotonicity_spearman_all;
results.monotonicity_lesenfants_all            = monotonicity_lesenfants_all;
results.monotonicity_weighted_spearman_all     = monotonicity_weighted_spearman_all;
results.monotonicity_neighboring_gavg          = monotonicity_neighboring_gavg;
results.monotonicity_spearman_gavg             = monotonicity_spearman_gavg;
results.monotonicity_lesenfants_gavg           = monotonicity_lesenfants_gavg;
results.monotonicity_spearman_gavg_transformed = monotonicity_spearman_gavg_transformed; % Fisher z-transform applied for average
results.monotonicity_weighted_spearman_gavg    = monotonicity_weighted_spearman_gavg;
results.subjects                               = subjectnames;
results.conditions                             = sessions;
results.sensors                                = sensors;
results.freq_settings                          = freq_settings;
results.intgrwin_settings                      = intgrwin_settings;

% Save results
%-------------
dir2save = fullfile(settings.path2derivatives,'monotonicity');
if ~exist(dir2save,'dir')
    mkdir(dir2save)
end
fname = sprintf(settings.fnames.monotonicity);

save(fullfile(dir2save,fname),'results','-v7.3'); 
fprintf("%s saved.\n",fname)

end