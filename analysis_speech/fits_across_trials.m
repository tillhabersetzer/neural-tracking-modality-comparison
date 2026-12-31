%--------------------------------------------------------------------------
% Till Habersetzer, 19.01.2026
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% Script: Analysis and Psychometric Fitting of Neural Decoding Data
%
% DESCRIPTION:
%   This script processes EEG/MEG reconstruction accuracy data (correlations) 
%   to investigate how "concatenating trials" (increasing data length) 
%   affects the stability and accuracy of neural SRT estimation. 
%
% KEY PIPELINE STEPS:
%   1. Data Import: Loads decoding results across subjects, sessions, 
%      and sensors (EEG/MEG/ear-EEG).
%   2. Statistical Preprocessing: Computes distributions, summary stats, 
%      and Cohen's d effect sizes between SNR levels.
%   3. Noise Floor Estimation: Establishes guess rates using control 
%      conditions (shuffled and circshifted data).
%   4. Validity Filtering: Implements a 4-point check (monotonicity, 
%      discriminability from noise, etc.) to identify "good" vs "bad" 
%      fits before final analysis.
%   5. Psychometric Fitting: Performs parallelized 4-parameter logistic 
%      sigmoid fitting (Borges et al., 2025) to estimate SRT_neuro.
%   6. Metric Comparison: Calculates the difference between SRT_neuro and 
%      behavioral SRT_beh, including Pearson correlations and FDR-corrected 
%      p-values.
%   7. Visualization: Generates comprehensive tiled layouts for 
%      individual fit quality, effect sizes, and group-level metrics.
%
% DEPENDENCIES:
%   - fit_psychometric_function.m (Internal helper)
%   - apply_fdr_on_subset.m (Internal helper)
%   - Bioinformatics Toolbox (for mafdr)
%   - Optimization/Curve Fitting Toolbox
%--------------------------------------------------------------------------
close all
clearvars
clc 

% Import main settings
%---------------------
settings_decoding

%% Import main settings 
%--------------------------------------------------------------------------

% Subjects 
% subjects = 9:11;
subjects = 0:20;
n_subj   = length(subjects);

% Conditions
conditions = {'ses-01','ses-02','ses-pooled'}; % ses-01, ses-02, ses-03 -> ses-pooled
n_cond     = length(conditions);

% Select sensors - write into settings
sensors4analysis = settings.analysis.sensors;
% sensors4analysis = {'biochannels','eeg'};
n_sens           = length(sensors4analysis);

% Analysis parameters
bpfreq           = [0.5,4];
decoder_intgrwin = [0,400];

corr_metric = settings.decoding.decoder.corr_metric; % accuracy metric

% Other settings
%--------------------------------------------------------------------------

% Take absolute value of correlation
% apply_abs = true;
apply_abs    = false;
n_snrs_max   = 6;
n_trials_max = 0;

% Add paths
%--------------------------------------------------------------------------
addpath(fullfile(settings.path2project,'analysis','helper_functions'))

% Remap sensor labels based on selection
%---------------------------------------
% Initialize output array
sensor_labels = cell(size(sensors4analysis));

for i = 1:length(sensors4analysis)
    switch sensors4analysis{i}
        case 'meg'
            sensor_labels{i} = 'MEG';
        case 'eeg'
            sensor_labels{i} = 'EEG';
        case 'ear_eeg'
            sensor_labels{i} = 'ear-EEG';
        otherwise
            % Fallback for unknown sensors (e.g., make it just uppercase)
            sensor_labels{i} = upper(strrep(sensors4analysis{i}, '_', '-'));
    end
end

%% Import and extract data
%--------------------------------------------------------------------------

fprintf('--- Loading all data ---\n');

% Use structs for clean organization
stats_data  = struct();
data_fields = {'sorted_with_replacement', 'sorted_with_replacement_circshift', ...
               'shuffled', 'shuffled_circshift'};

% Pre-allocate cell arrays within the struct
for fn_idx = 1:numel(data_fields)
    stats_data.(data_fields{fn_idx}) = cell(n_subj, n_cond, n_sens);
end

% Pre-allocate standard numeric arrays
snrs_all                       = nan(n_subj, n_cond, n_sens, n_snrs_max); 
intelligibilities_all          = nan(n_subj, n_cond, n_sens, n_snrs_max); 
intelligibilities_adapted_all  = nan(n_subj, n_cond, n_sens, n_snrs_max); 
subjectnames                   = cell(1, n_subj);

snr_contrasts                                   = struct();
snr_contrasts.sorted_with_replacement           = cell(n_subj,n_cond,n_sens);
snr_contrasts.sorted_with_replacement_circshift = cell(n_subj,n_cond,n_sens);

% Main Loading Loop 
%------------------
for sub_idx = 1:n_subj
    subject               = sprintf('sub-%02d', subjects(sub_idx));
    subjectnames{sub_idx} = subject;

    for con_idx = 1:n_cond
        condition = conditions{con_idx};

        for sens_idx = 1:n_sens
            sensor = sensors4analysis{sens_idx};

            % Load Data 
            %----------
            fname = sprintf(settings.fnames.prediction_decoder_across_trials, subject, condition, sensor, ...
                            settings.helper.formatFreqBand(bpfreq), ...
                            settings.helper.formatIntgrWin(decoder_intgrwin));

            data_struct = load(fullfile(settings.path2decoding_testing(subject), fname)); 
            data        = data_struct.results;

            % Store SNRs and Intelligibilities 
            %---------------------------------
            if ~issorted(data.stats_olsa.snrs, 'strictascend')
                error('SNRs are not sorted ascending in %s (%s, %s)!', subject, condition, sensor);
            end

            n_snrs_sub                                                      = length(data.stats_olsa.snrs);
            snrs_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub)              = data.stats_olsa.snrs;
            intelligibilities_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub) = data.stats_olsa.intelligibilities;
            % n_trials_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub)          = data.stats_olsa.n_trials_per_snr;
            
            % Adapt intelligibilities
            intellis                 = data.stats_olsa.intelligibilities;
            intellis(intellis <= 5)  = 0;
            intellis(intellis >= 95) = 100;
            intelligibilities_adapted_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub) = intellis;

            % Store Prediction Data 
            %----------------------
            for snr_idx = 1:n_snrs_sub
                snr_name = sprintf('snr%d',snr_idx);

                for fn_idx = 1:numel(data_fields)
                    field = data_fields{fn_idx};
                    switch field
                        case 'sorted_with_replacement'
                            stats_data.(field){sub_idx, con_idx, sens_idx, snr_idx} = data.stats_olsa.sorted.with_replacement.(snr_name);
                        case 'sorted_with_replacement_circshift'
                    	    stats_data.(field){sub_idx, con_idx, sens_idx, snr_idx} = data.stats_olsa.sorted.with_replacement_circshift.(snr_name);
                        case {'shuffled', 'shuffled_circshift'}
                            stats_data.(field){sub_idx, con_idx, sens_idx, snr_idx} = data.stats_olsa.(field).(snr_name);
                        otherwise
                            error('Unexpected fieldname (%s)!',field)
                    end
                    % Across all fields
                    n_trials_max = max([n_trials_max, numel(stats_data.(field){sub_idx, con_idx, sens_idx, snr_idx}.n_trials)]);
                end% Loop fields
            end % Loop snrs

            % Store contrasts
            %----------------
            snr_contrasts.sorted_with_replacement{sub_idx,con_idx,sens_idx}           = data.stats_olsa.sorted.permutation_distr.with_replacement;
            snr_contrasts.sorted_with_replacement_circshift{sub_idx,con_idx,sens_idx} = data.stats_olsa.sorted.permutation_distr.with_replacement_circshift;
            
            fprintf('%s / %s / %s loaded.\n', subject, condition, sensor);
            clear data_struct data intellis  

        end % Loop sensors
    end % Loop conditions
end % Loop subjects

% Load data for Correlartion Thresholds
%--------------------------------------------------------------------------

% Load measured SRTs from original data and check consistency
%------------------------------------------------------------
% subjects x sessions x runs 
srts_bids = nan(n_subj,2,3); % max expected runs are 3?!

for sub_idx = 1:n_subj % subjects
    subject = subjectnames{sub_idx};
    for ses_idx = 1:2 % sessions
        session = sprintf('ses-%02d',ses_idx);

        % list all json files in directory
        data_dir   = fullfile(settings.path2bids,subject,session,'beh');
        fname      = fullfile(data_dir,sprintf('%s_%s_task-OlsaMatrixTest_beh.tsv',subject,session));

        if isfile(fname)
            data  = readtable(fname, "FileType","text",'Delimiter', '\t');
            runs  = data.run;
            srt50 = data.SRT;
            fprintf('%s|%s: maxruns: %d\n',subject,session,length(runs))
            
            for row_i = 1:length(runs) 
                run_idx = runs(row_i);
                if run_idx >= 1 && run_idx <= 3
                    % Use row_i to access the specific SRT value for this run
                    srts_bids(sub_idx, ses_idx, run_idx) = srt50(row_i);
                else
                    error('Unexpected run number (%f)',run_idx)
                end
            end
            clear data srt50 runs
        end % isfile
        clear data_dir fname
    end % session
end % subject

fprintf('--- Data loading complete. ---\n\n');
          
%% Preprocessing and Statistical Computation
%--------------------------------------------------------------------------
fprintf('--- Preprocessing and computing statistics ---\n');

% Determine the transformation function once
transform_func = @(x) x; % Default: identity function
if apply_abs
    transform_func = @abs;
end

% Consistency Check and SNR Mapping 
%--------------------------------------------------------------------------
% Check consistency of intelligibilities and snrs across sessions, sensors 
% and align them across subjects
unique_intelli_values     = [0, 20, 40, 50, 80, 100]; % Expected values
sub_snr_indices           = false(n_subj, n_snrs_max); % Snr mappping for each subject
intelligibilities         = nan(n_subj,n_snrs_max);
intelligibilities_adapted = nan(n_subj,n_snrs_max);
snrs                      = nan(n_subj,n_snrs_max);

for sub_idx = 1:n_subj

    % Get unique adapted intelligibilities and snrs for the subject across sessions & sensors
    sub_intellis         = intelligibilities_all(sub_idx,:,:,:);
    sub_intellis         = unique(sub_intellis(~isnan(sub_intellis)));
    sub_intellis_adapted = intelligibilities_adapted_all(sub_idx, :, :, :);
    sub_intellis_adapted = unique(sub_intellis_adapted(~isnan(sub_intellis_adapted)));
    sub_snrs             = snrs_all(sub_idx,:,:,:);
    sub_snrs             = unique(sub_snrs(~isnan(sub_snrs)));

    % Create a logical map of which SNRs this subject has
    if numel(sub_intellis_adapted) ~= numel(sub_snrs)
        error('Intelligibility clamping caused duplicate values for %s!', subjectnames{sub_idx});
    end

    sub_snr_idx = ismember(unique_intelli_values, sub_intellis_adapted);

    expected_intellis = 6;
    if strcmp(subjectnames{sub_idx}, 'sub-00')
        expected_intellis = 5; 
    end
    if sum(sub_snr_idx) ~= expected_intellis
        error('Unexpected number of intelligibilities for %s!', subjectnames{sub_idx});
    end

    % Store intelligibilities and snrs
    sub_snr_indices(sub_idx, :)                     = sub_snr_idx;
    intelligibilities(sub_idx, sub_snr_idx)         = sub_intellis;
    intelligibilities_adapted(sub_idx, sub_snr_idx) = sub_intellis_adapted;
    snrs(sub_idx,sub_snr_idx)                       = sub_snrs;

    clear expected_intellis sub_intellis sub_intellis_adapted sub_snrs sub_snr_idx
end
fprintf('Subject-specific SNR maps computed.\n');

% Computation of Statistics 
%--------------------------------------------------------------------------
prctiles   = [2.5, 25, 50, 75, 97.5]; % have already been computed but recompute
n_prctiles = length(prctiles);

data_fields = {'sorted_orig', 'sorted_with_replacement', 'sorted_with_replacement_circshift', ...
               'shuffled', 'shuffled_circshift'};

% Pre-allocate results in a clean struct
corr_distr_vals  = struct();
n_perms_all      = struct();
n_trials_all     = nan(n_subj, n_cond, n_sens, n_snrs_max); 
subset_sizes_all = cell(n_subj, n_cond, n_sens, n_snrs_max); 

for fn_idx = 1:numel(data_fields) 
    field = data_fields{fn_idx};

    switch field
        case 'sorted_orig'
            corr_distr_vals.(field) = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max);
        otherwise 
            corr_distr_vals.(field).distr   = cell(n_subj, n_cond, n_sens, n_snrs_max);
            corr_distr_vals.(field).mean    = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max);
            corr_distr_vals.(field).std     = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max);
            corr_distr_vals.(field).sem     = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max); 
            corr_distr_vals.(field).prctile = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max, n_prctiles);

            n_perms_all.(field) = nan(n_subj, n_cond, n_sens, n_snrs_max, n_trials_max);    
    end

end % fields

% Main Computation Loop 
for sub_idx = 1:n_subj
    snr_map    = find(sub_snr_indices(sub_idx, :)); % Get the logical indices for this subject
    n_snrs_sub = length(snr_map); % Number of SNRs for this subject
    
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens
            for sub_snr_idx =  1:n_snrs_sub

                snr_idx = snr_map(sub_snr_idx);

                % Process permutation data 
                %-------------------------
                for fn_idx = 1:numel(data_fields)
                    field = data_fields{fn_idx};
                    
                    switch field
                        case 'sorted_orig'

                            % Tak this data as reference to get original data
                            r_orig   = stats_data.('sorted_with_replacement'){sub_idx, con_idx, sens_idx, sub_snr_idx}.r_orig; 
                            % Apply transformation
                            r_orig   = transform_func(r_orig);
                            n_trials = numel(stats_data.('sorted_with_replacement'){sub_idx, con_idx, sens_idx, sub_snr_idx}.n_trials);

                            corr_distr_vals.(field)(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials) = r_orig;
                            clear r_orig n_trials
                        otherwise
                            % Load number of trials and permutations
                            subset_size = stats_data.(field){sub_idx, con_idx, sens_idx, sub_snr_idx}.n_trials;
                            n_trials    = numel(subset_size);
                            n_perms     = stats_data.(field){sub_idx, con_idx, sens_idx, sub_snr_idx}.n_perms_used;
                            n_perms_all.(field)(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials) = n_perms;
                            % Store (same across all fields?!)
                            subset_sizes_all{sub_idx, con_idx, sens_idx, snr_idx} = subset_size;
                            n_trials_all(sub_idx, con_idx, sens_idx, snr_idx)     = n_trials;

                            % Compute and store summary statistics for this subset size 
                            %----------------------------------------------------------
                            % Get distribution
                            distr = stats_data.(field){sub_idx, con_idx, sens_idx, sub_snr_idx}.r; % use unsorted idx
                            % Apply transformation
                            distr = transform_func(distr);
                            % Store distrbution
                            corr_distr_vals.(field).distr{sub_idx, con_idx, sens_idx, snr_idx} = distr;
                            n_valid = sum(~isnan(distr), 2);

                            % Compute statistic
                            corr_distr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials)       = mean(distr, 2, 'omitnan');
                            corr_distr_vals.(field).std(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials)        = std(distr, [], 2, 'omitnan');
                            corr_distr_vals.(field).sem(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials)        = std(distr, [], 2, 'omitnan') ./ sqrt(n_valid);
                            corr_distr_vals.(field).prctile(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials, :) = prctile(distr, [2.5, 25, 50, 75, 97.5], 2);
          
                            clear distr n_trials n_perms subset_size n_valid
                    end 

                end % Data fields
            end % snr
        end % sensors
    end % conditions
end % subjects
fprintf('\nAverages, stds and percentiles over all conditions computed.')

% Add Statistics - Compute Effect Sizes
%--------------------------------------------------------------------------
% Compute for two conditions
data_fields = {'sorted_with_replacement', 'sorted_with_replacement_circshift', ...
               'shuffled', 'shuffled_circshift'};

% Create all unique pairs of indices to compare
[L, U]      = meshgrid(1:n_snrs_max, 1:n_snrs_max);
mask        = L > U; 
contrasts   = [L(mask), U(mask)];
n_contrasts = size(contrasts, 1);

% Create label vector for all contrasts
contr_label = cell(n_contrasts,1);

for contr_idx = 1:n_contrasts
    contr_label{contr_idx} = sprintf('%d%% - %d%%',unique_intelli_values(contrasts(contr_idx,1)),unique_intelli_values(contrasts(contr_idx,2)));
end

stats_effect_size = struct();
for fn_idx = 1:numel(data_fields)
    field                              = data_fields{fn_idx};
    stats_effect_size.(field).subjects = nan(n_subj, n_cond, n_sens, n_trials_max, n_contrasts);
    stats_effect_size.(field).gavg     = nan(n_cond, n_sens, n_trials_max, n_contrasts);
end

for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens
            for trl_idx = 1:n_trials_max
                for contr_idx = 1:n_contrasts % Loop over contrasts
    
                    idx1 = contrasts(contr_idx,1);
                    idx2 = contrasts(contr_idx,2);
    
                    % Compute Cohen's d for each subject
                    %-----------------------------------
                    for sub_idx = 1:n_subj

                        snr_map = find(sub_snr_indices(sub_idx, :)); 
                        % Only compute if both snrs are presenet for subject
                        if all(ismember([idx1, idx2], snr_map))
                       
                            % Mean difference      
                            mean_diff = corr_distr_vals.(field).mean(sub_idx, con_idx, sens_idx, idx1, trl_idx) - corr_distr_vals.(field).mean(sub_idx, con_idx, sens_idx, idx2, trl_idx);
                            
                            % Pooled standard deviation
                            var1        = corr_distr_vals.(field).std(sub_idx, con_idx, sens_idx, idx1, trl_idx).^2;
                            var2        = corr_distr_vals.(field).std(sub_idx, con_idx, sens_idx, idx2, trl_idx).^2;
                            n1          = n_perms_all.(field)(sub_idx, con_idx, sens_idx, idx1, trl_idx);
                            n2          = n_perms_all.(field)(sub_idx, con_idx, sens_idx, idx2, trl_idx);
                            pooled_std  = sqrt( ((n1-1)*var1 + (n2-1)*var2)/(n1+n2-2) ); % weight with number of samples
                            effect_size = mean_diff/pooled_std;
    
                            if ~ismember(effect_size,[-Inf,Inf])
                                stats_effect_size.(field).subjects(sub_idx, con_idx, sens_idx, trl_idx, contr_idx) = effect_size;
                            end
                        end
    
                    end % subjects

                    % Compute Effect Size for gavg
                    %-----------------------------
    
                    % Option 1: Based on mean difference and std
                    %-------------------------------------------
                    % Mean difference
                    % mean_diff   = mean(squeeze(corr_distr_vals.(field).mean(:, con_idx, sens_idx, idx1, trl_idx) - corr_distr_vals.(field).mean(:, con_idx, sens_idx, idx2, trl_idx)), 'all' ,'omitnan');
                    % % Pooled standard deviation
                    % var1        = corr_distr_vals.(field).std(:, con_idx, sens_idx, idx1, trl_idx).^2;
                    % var2        = corr_distr_vals.(field).std(:, con_idx, sens_idx, idx2, trl_idx).^2;
                    % pooled_std  = sqrt(mean([var1(:),var2(:)],'all','omitnan')); % take simple mean
                    % effect_size = mean_diff/pooled_std;
                    % if ~ismember(effect_size,[-Inf,Inf])
                    %     stats_effect_size.(field).gavg(con_idx, sens_idx, trl_idx, contr_idx) = effect_size;
                    % end

                    % Option 2: Based individual effect sizes
                    %----------------------------------------
                    effect_size = mean(stats_effect_size.(field).subjects(:, con_idx, sens_idx, trl_idx, contr_idx), 1, 'omitnan');
                    if ~ismember(effect_size,[-Inf,Inf])
                        stats_effect_size.(field).gavg(con_idx, sens_idx, trl_idx, contr_idx) = effect_size;
                    end

                end % combinations
    
            end % trials
        end % sensors
    end % conditions

end % correlation conditions

% Extract subset sizes (plotting effect sizes)
counts           = cellfun(@numel, subset_sizes_all);
[~, max_idx]     = max(counts,[],'all');
subset_sizes_max = subset_sizes_all{max_idx}(:)';

fprintf('\nEffect sizes have been computed.\n')

fprintf('Statistic computed for all conditions.\n');

%% Visualize correlations across number of concatenated trials - Individual subjects
%-----------------------------------------------------------------------------------

% Select data and conditions
%---------------------------
datatypes_to_plot = {'sorted_orig', 'sorted_with_replacement'};
% datatypes_to_plot = {'sorted_orig', 'sorted_with_replacement_circshift'};
% datatypes_to_plot = {'sorted_orig', 'shuffled_circshift', 'shuffled'};
% datatypes_to_plot = {'sorted_orig', 'sorted_with_replacement', 'sorted_with_replacement_circshift', 'shuffled', 'shuffled_circshift'};

conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Choose percentiles for boundaries
%----------------------------------
prctiles2plot = [2.5, 97.5];
% percentiles2plot = [25, 75];
idx_prctile   = find(ismember(prctiles, prctiles2plot)); 

% Plot data for each subject
%--------------------------------------------------------------------------
n_datatypes = length(datatypes_to_plot);
n_cond2plot = length(conditions2plot);
con_idxs    = find(ismember(conditions,conditions2plot));

cmap_all       = distinguishable_colors(n_datatypes  + n_snrs_max); % different colors for snrs
cmap_datatypes = cmap_all(1:n_datatypes,:);
cmap_sorted    = cmap_all(n_datatypes +1:end,:);

% Define fixed properties - Dynamic linestyles and colors
prop                                             = struct();
prop.linestyle.sorted_orig                       = '-';
prop.linestyle.sorted_with_replacement           = ':';
prop.linestyle.sorted_with_replacement_circshift = '-.';
prop.linestyle.shuffled                          = '--';
prop.linestyle.shuffled_circshift                = '--';
prop.cmap.sorted_orig                            = cmap_sorted; % different colors for each snr
prop.cmap.sorted_with_replacement                = cmap_sorted;
prop.cmap.sorted_with_replacement_circshift      = cmap_sorted;
prop.cmap.shuffled                               = repmat(cmap_datatypes(strcmp(datatypes_to_plot, 'shuffled'),:), [n_snrs_max,1]); % all snrs have same color (should not be distinguishable)
prop.cmap.shuffled_circshift                     = repmat(cmap_datatypes(strcmp(datatypes_to_plot, 'shuffled_circshift'),:), [n_snrs_max,1]); % all snrs have same color (should not be distinguishable)

% Define font sizes for plot elements
sgtitleFontSize   = 18; 
titleFontSize     = 18; 
axisLabelFontSize = 14; 
tickLabelFontSize = 12; 
legendFontSize    = 12; 
textBoxFontSize   = 14; 

for sub_idx = 1:n_subj % Loop over subjects
    
    subject    = subjectnames{sub_idx};
    snr_map    = find(sub_snr_indices(sub_idx, :)); % Get the logical indices for this subject
    n_snrs_sub = length(snr_map); % Number of SNRs for this subject

    figure('color','white','name',sprintf("%s: Olsa correlations concatenated sentences over trials",subject),'WindowState', 'maximized');
    tiledlayout(n_cond2plot, n_sens);

    % Pre-allocate ax_handles array for the current figure
    ax_handles = gobjects(n_cond2plot, n_sens);

    % Pre-allocate arrays to store handles for the legend
    h_datasets = gobjects(n_datatypes, 1);
    h_original = gobjects(n_snrs_sub, 1);

    % Global axis limits
    %-------------------
    all_data = cell(1,n_datatypes);
    for dt_idx = 1:numel(datatypes_to_plot)
        field = datatypes_to_plot{dt_idx};
        switch field
            case 'sorted_orig'
                corrs_data = corr_distr_vals.(field)(sub_idx, con_idxs, :, snr_map, :);
            otherwise
                corrs_data = corr_distr_vals.(field).prctile(sub_idx, con_idxs, :, snr_map, :, idx_prctile); 
        end
        all_data{dt_idx} = corrs_data(:)';
    end

    y_min     = min([all_data{:}]);
    y_max     = max([all_data{:}]);
    ylim_min  = y_min - 0.1 * (y_max - y_min);
    ylim_max  = y_max + 0.1 * (y_max - y_min);
    xlim_min  = 0;
    sub_cells = subset_sizes_all(sub_idx, con_idxs, :, snr_map);
    xlim_max  = max(cellfun(@(x) max([NaN; x(:)]), sub_cells), [], 'all');

    clear y_min y_max all_data_y sub_cells

    for con_idx2 = 1:n_cond2plot
        con_idx   = con_idxs(con_idx2);
        condition = conditions{con_idx};

        for sens_idx = 1:n_sens
            sensor = sensor_labels{sens_idx};
    
            ax_handles(con_idx2, sens_idx)                      = nexttile; 
            ax_handles(con_idx2, sens_idx).FontSize             = tickLabelFontSize;
            ax_handles(con_idx2, sens_idx).TickLabelInterpreter = 'latex';

            hold on;

            % Plot mean and percentile for each condition
            %--------------------------------------------
            for dt_idx = 1:n_datatypes
                field       = datatypes_to_plot{dt_idx};
                displayName = strrep(field,'_','-');

                linestyle = prop.linestyle.(field);
                cmap      = prop.cmap.(field);

                for sub_snr_idx =  1:n_snrs_sub
                    snr_idx = snr_map(sub_snr_idx);

                    subset_size = subset_sizes_all{sub_idx, con_idx, sens_idx, snr_idx}(:)';
                    n_trials    = n_trials_all(sub_idx, con_idx, sens_idx, snr_idx);

                    switch field
                        case 'sorted_orig'
                            p_handle_orig = plot(subset_size, squeeze(corr_distr_vals.(field)(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials)), 'LineWidth', 1, "LineStyle", linestyle, 'Color', cmap(snr_idx,:), 'Marker', 'none', 'MarkerSize', 5, 'DisplayName', displayName);
                            % Capture handle only for the FIRST SNR to create a single legend entry
                            if sens_idx == 1 && con_idx2 == 1
                                h_original(sub_snr_idx) = p_handle_orig;
                            end

                        otherwise
                            d1 = squeeze(corr_distr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials));    
                            d2 = reshape(corr_distr_vals.(field).prctile(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials, idx_prctile), n_trials, 2);

                            p_handle = plot(subset_size, d1, 'LineWidth', 1, "LineStyle", linestyle, 'Color', cmap(snr_idx,:), 'Marker', 'none', 'MarkerSize', 2, 'DisplayName', displayName); 
                            % Add percentile
                            fill([subset_size, fliplr(subset_size)], [d2(:,2)', fliplr(d2(:,1)')], cmap(snr_idx,:), 'EdgeColor', 'none', 'FaceAlpha', 0.2);     

                            % Capture handle only for the FIRST SNR to create a single legend entry
                            if sub_snr_idx == 1 && sens_idx == 1 && con_idx2 == 1
                                h_datasets(dt_idx) = p_handle;
                            end  
                            clear d1 d2 p_handle
                    end
                    
                end % snrs
            end % datatypes

            hold off;
            box on;
            grid on;
            grid minor;
            % axis square;
            % Set the same y-axis limits for every subplot
            xlim([xlim_min, xlim_max]); 
            ylim([ylim_min, ylim_max]); 

            if sens_idx == 1
                if apply_abs
                    ylabel(sprintf('$\\left|r_{%s}\\right|$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
                else
                    ylabel(sprintf('$r_{%s}$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
                end
            else
                yticklabels([]);
            end

            if con_idx2 == n_cond2plot
                xlabel('Number of concatenated sentences', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
            else
                xticklabels([]);
            end

            if con_idx2 == 1
                title(sensor, 'FontSize', titleFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex')
            end
    
            % Add modified labels 
            %--------------------
            if sens_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                     'String', condition, ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'latex', ...
                     'FontSize', textBoxFontSize);

            end 

        end % sensors
    end % conditions

    legend_handles = [];
    legend_labels  = {};
    
    % Add entries for the original data (one per SNR/color)
    valid_handles_original = isgraphics(h_original);
    h_orig_valid           = h_original(valid_handles_original);
    
    original_labels = cell(1, numel(h_orig_valid));
    for i = 1:numel(h_orig_valid)
        original_labels{i} = sprintf('Int. %.0f\\%% (sorted)', unique_intelli_values(snr_map(i)));
    end

    legend_handles = [legend_handles; h_orig_valid];
    legend_labels  = [legend_labels, original_labels];

    % Add entries for the datasets (one per type/color)
    valid_handles_datasets = isgraphics(h_datasets);
    legend_handles         = [legend_handles; h_datasets(valid_handles_datasets)];
    legend_labels          = [legend_labels, strrep(datatypes_to_plot(valid_handles_datasets), '_', '\_')];


    
    % Create the legend in the east tile if there are valid entries
    if ~isempty(legend_handles)
        lgd              = legend(legend_handles, legend_labels, 'FontSize', legendFontSize, 'Interpreter', 'latex');
        lgd.Layout.Tile = 'east'; 
    end
    % ----------------------------------------------------

    linkaxes(ax_handles(:), 'xy');
    percent_CI          = prctiles2plot(2) - prctiles2plot(1);
    percentile_info_str = sprintf('Shaded area: %.0f\\%% CI (%.1f--%.1f percentile)', percent_CI, prctiles2plot(1), prctiles2plot(2));
    title_str           = sprintf('\\textbf{%s: Olsa correlations across concatenated sentences}', strrep(subject, '_', '\_'));
    sgtitle({title_str, percentile_info_str}, 'Interpreter', 'latex', 'FontSize', sgtitleFontSize);

end % subjects


%% Visualize correlations and bootstrap variability across concatenated trials - Individual subjects
%--------------------------------------------------------------------------------------------------

% Select data and single condition
%---------------------------------
datatypes_to_plot = {'sorted_orig', 'sorted_with_replacement'};
% datatypes_to_plot = {'sorted_orig', 'sorted_with_replacement_circshift'};

condition2plot     = 'ses-pooled'; % Single session/condition (e.g., 'ses-01', 'ses-02', 'ses-pooled')
plot_percentiles   = true;         % Toggle shaded bootstrap percentile CI in Row 1
variability_metric = 'std';        % Row 2 metric: 'std' (Bootstrap SD) or 'ci_width' (selected interval width)
% variability_metric = 'ci_width';

% Choose percentiles for shaded background CI (Row 1) and/or interval width (Row 2)
%---------------------------------------------------------------------------------
prctiles2plot = [2.5, 97.5];
% prctiles2plot = [25, 75];
idx_prctile   = find(ismember(prctiles, prctiles2plot));
percent_CI    = prctiles2plot(2) - prctiles2plot(1);
ci_alpha      = 0.05; % Very faint background shading

% Validate single condition selection
con_idx = find(strcmp(conditions, condition2plot));
if numel(con_idx) ~= 1
    error('Please specify exactly one valid condition in `condition2plot` (found %d).', numel(con_idx));
end
condition       = conditions{con_idx};
bootstrap_field = datatypes_to_plot{2};

% Colormap setup
%---------------
n_datatypes    = length(datatypes_to_plot);
cmap_all       = distinguishable_colors(n_datatypes + n_snrs_max); % different colors for snrs
cmap_datatypes = cmap_all(1:n_datatypes, :);
cmap_sorted    = cmap_all(n_datatypes + 1:end, :);

% Define font sizes for plot elements
sgtitleFontSize   = 20;
titleFontSize     = 20;
axisLabelFontSize = 18;
tickLabelFontSize = 18;
legendFontSize    = 18;

for sub_idx = 11 %1:n_subj % Loop over subjects

    subject    = subjectnames{sub_idx};
    snr_map    = find(sub_snr_indices(sub_idx, :)); % Logical indices for this subject
    n_snrs_sub = length(snr_map);                   % Number of SNRs for this subject

    figure('Color', 'white', 'Name', sprintf('%s (%s): Reconstruction accuracy and variability across concatenated sentences', subject, condition), 'WindowState', 'maximized');
    tiledlayout(2, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

    % Pre-allocate axes handles: Row 1 = Accuracy (r), Row 2 = Variability (SD or CI width)
    ax_handles = gobjects(2, n_sens);

    % Global axis limits for this subject
    %------------------------------------
    orig_data = corr_distr_vals.sorted_orig(sub_idx, con_idx, :, snr_map, :);
    mean_data = corr_distr_vals.(bootstrap_field).mean(sub_idx, con_idx, :, snr_map, :);

    if plot_percentiles
        prctile_data = corr_distr_vals.(bootstrap_field).prctile(sub_idx, con_idx, :, snr_map, :, idx_prctile);
        r_vals_all   = [orig_data(:); mean_data(:); prctile_data(:)];
    else
        r_vals_all   = [orig_data(:); mean_data(:)];
    end

    switch variability_metric
        case 'std'
            var_data = corr_distr_vals.(bootstrap_field).std(sub_idx, con_idx, :, snr_map, :);
        case 'ci_width'
            p_sub    = corr_distr_vals.(bootstrap_field).prctile(sub_idx, con_idx, :, snr_map, :, idx_prctile);
            var_data = diff(p_sub, 1, 6); % Upper percentile minus lower percentile
        otherwise
            error('Unknown `variability_metric`: "%s". Use ''std'' or ''ci_width''.', variability_metric);
    end

    y_min_r   = min([r_vals_all; 0], [], 'omitnan');
    y_max_r   = max(r_vals_all, [], 'omitnan');
    ylim_r    = [y_min_r - 0.05 * (y_max_r - y_min_r), y_max_r + 0.05 * (y_max_r - y_min_r)];

    y_max_var = max(var_data(:), [], 'omitnan');
    if isempty(y_max_var) || isnan(y_max_var) || y_max_var <= 0
        y_max_var = 1;
    end
    ylim_var = [0, y_max_var * 1.05];

    xlim_min  = 0;
    sub_cells = subset_sizes_all(sub_idx, con_idx, :, snr_map);
    xlim_max  = max(cellfun(@(x) max([NaN; x(:)]), sub_cells), [], 'all');
    clear orig_data mean_data prctile_data p_sub var_data r_vals_all y_min_r y_max_r y_max_var sub_cells

    % Row 1: Reconstruction Accuracy (Original sorted vs. Bootstrap mean)
    %---------------------------------------------------------------------
    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        ax_handles(1, sens_idx)                      = nexttile(sens_idx);
        ax_handles(1, sens_idx).FontSize             = tickLabelFontSize;
        ax_handles(1, sens_idx).TickLabelInterpreter = 'latex';
        hold on;

        % Zero-correlation reference line
        yline(0, '-', 'Color', 'k', 'LineWidth', 1);

        % Plot 1 (optional): Draw faint shaded percentile intervals strictly in the background
        if plot_percentiles
            for sub_snr_idx = 1:n_snrs_sub
                snr_idx     = snr_map(sub_snr_idx);
                subset_size = subset_sizes_all{sub_idx, con_idx, sens_idx, snr_idx}(:).';
                n_trials    = n_trials_all(sub_idx, con_idx, sens_idx, snr_idx);
                color_snr   = cmap_sorted(snr_idx, :);

                d2 = reshape(corr_distr_vals.(bootstrap_field).prctile(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials, idx_prctile), n_trials, 2);
                fill([subset_size, fliplr(subset_size)], [d2(:, 2)', fliplr(d2(:, 1)')], color_snr, 'EdgeColor', 'none', 'FaceAlpha', ci_alpha, 'HandleVisibility', 'off');
            end
        end

        % Plot 2: Draw original (sorted) and bootstrap mean lines on top
        for sub_snr_idx = 1:n_snrs_sub
            snr_idx     = snr_map(sub_snr_idx);
            subset_size = subset_sizes_all{sub_idx, con_idx, sens_idx, snr_idx}(:).';
            n_trials    = n_trials_all(sub_idx, con_idx, sens_idx, snr_idx);
            color_snr   = cmap_sorted(snr_idx, :);

            r_orig = squeeze(corr_distr_vals.sorted_orig(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials));
            r_mean = squeeze(corr_distr_vals.(bootstrap_field).mean(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials));

            % Dashed line: bootstrap mean
            plot(subset_size, r_mean, 'LineWidth', 1.25, 'LineStyle', '--', 'Color', color_snr);
            % Solid line: original chronological sentences (sorted)
            plot(subset_size, r_orig, 'LineWidth', 1.25, 'LineStyle', '-', 'Color', color_snr);
        end

        hold off;
        box on;
        grid on;
        grid minor;
        xlim([xlim_min, xlim_max]);
        ylim(ylim_r);

        % Sensor title only above the first row (keep x-tick numbers, omit x-axis label)
        title(sprintf('\\textbf{%s}', strrep(sensor, '_', '\_')), 'FontSize', titleFontSize, 'Interpreter', 'latex');

        if sens_idx == 1
            if apply_abs
                ylabel({'\textbf{Reconstruction Accuracy}', sprintf('$\\left|r_{\\mathrm{%s}}\\right|$', corr_metric)}, 'FontSize', axisLabelFontSize, 'Interpreter', 'latex');
            else
                ylabel({'\textbf{Reconstruction Accuracy}', sprintf('$r_{\\mathrm{%s}}$', corr_metric)}, 'FontSize', axisLabelFontSize, 'Interpreter', 'latex');
            end
        end
    end

    % Row 2: Bootstrap Variability (Standard Deviation or CI Width across permutations)
    %----------------------------------------------------------------------------------
    for sens_idx = 1:n_sens
        ax_handles(2, sens_idx)                      = nexttile(n_sens + sens_idx);
        ax_handles(2, sens_idx).FontSize             = tickLabelFontSize;
        ax_handles(2, sens_idx).TickLabelInterpreter = 'latex';
        hold on;

        for sub_snr_idx = 1:n_snrs_sub
            snr_idx     = snr_map(sub_snr_idx);
            subset_size = subset_sizes_all{sub_idx, con_idx, sens_idx, snr_idx}(:).';
            n_trials    = n_trials_all(sub_idx, con_idx, sens_idx, snr_idx);
            color_snr   = cmap_sorted(snr_idx, :);

            switch variability_metric
                case 'std'
                    r_var = squeeze(corr_distr_vals.(bootstrap_field).std(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials));
                case 'ci_width'
                    d2    = reshape(corr_distr_vals.(bootstrap_field).prctile(sub_idx, con_idx, sens_idx, snr_idx, 1:n_trials, idx_prctile), n_trials, 2);
                    r_var = d2(:, 2) - d2(:, 1);
            end
            plot(subset_size, r_var, 'LineWidth', 1.25, 'LineStyle', '-', 'Color', color_snr);
        end

        hold off;
        box on;
        grid on;
        grid minor;
        xlim([xlim_min, xlim_max]);
        ylim(ylim_var);

        xlabel('Number of concatenated sentences', 'FontSize', axisLabelFontSize, 'Interpreter', 'latex');

        if sens_idx == 1
            switch variability_metric
                case 'std'
                    ylabel({'\textbf{Bootstrap Variability}', 'Bootstrap std'}, 'FontSize', axisLabelFontSize, 'Interpreter', 'latex');
                case 'ci_width'
                    ylabel({'\textbf{Bootstrap Variability}', sprintf('%.0f\\%% interval width', percent_CI)}, 'FontSize', axisLabelFontSize, 'Interpreter', 'latex');
            end
        end
    end

    % Unified Legend (South Tile, 2 Rows with spacer column before style entries)
    %----------------------------------------------------------------------------
    ax_leg = ax_handles(2, end);
    hold(ax_leg, 'on');

    h_intelli      = gobjects(n_snrs_sub, 1);
    intelli_labels = cell(1, n_snrs_sub);

    for sub_snr_idx = 1:n_snrs_sub
        snr_idx        = snr_map(sub_snr_idx);
        snr_cells      = subset_sizes_all(sub_idx, con_idx, :, snr_idx);
        max_trials_snr = max(cellfun(@(x) max([NaN; x(:)]), snr_cells), [], 'all');

        h_intelli(sub_snr_idx) = plot(ax_leg, nan, nan, '-', 'LineWidth', 4, 'Color', cmap_sorted(snr_idx, :));

        if max_trials_snr < xlim_max
            intelli_labels{sub_snr_idx} = sprintf('Int. %.0f\\%% (ends at $N = %d$)', unique_intelli_values(snr_idx), max_trials_snr);
        else
            intelli_labels{sub_snr_idx} = sprintf('Int. %.0f\\%%', unique_intelli_values(snr_idx));
        end
    end

    h_styles     = plot(ax_leg, nan, nan, '--', 'LineWidth', 1.5, 'Color', 'k');
    style_labels = {'Dashed: Bootstrapped mean'};

    % h_styles = [plot(ax_leg, nan, nan, '-',  'LineWidth', 1.5, 'Color', 'k'); plot(ax_leg, nan, nan, '--', 'LineWidth', 1.5, 'Color', 'k')];
    % style_labels = {'Solid: Original (sorted)', 'Dashed: Bootstrapped mean'};

    if plot_percentiles
        h_styles     = [h_styles; patch(ax_leg, nan, nan, [0.5, 0.5, 0.5], 'EdgeColor', 'none', 'FaceAlpha', 0.22)];
        style_labels = [style_labels, {sprintf('Shaded: %.0f\\%% interval (%.1f--%.1f prctile)', percent_CI, prctiles2plot(1), prctiles2plot(2))}];
    end

    % Insert an invisible blank column between intelligibility levels and style entries
    n_leg_rows = 2;
    n_pad      = mod(-n_snrs_sub, n_leg_rows); % Pads if n_snrs_sub is odd so spacer starts a new column
    n_spacers  = n_pad + n_leg_rows;           % One full empty column
    spacer_str = '\quad';                      % Adjust gap width (e.g., '\quad', '\qquad', '\hspace{1cm}')

    h_spacer      = gobjects(n_spacers, 1);
    spacer_labels = repmat({spacer_str}, 1, n_spacers);
    for sp_idx = 1:n_spacers
        h_spacer(sp_idx) = plot(ax_leg, nan, nan, 'LineStyle', 'none', 'Marker', 'none');
    end

    hold(ax_leg, 'off');

    all_handles = [h_intelli; h_spacer; h_styles];
    all_labels  = [intelli_labels, spacer_labels, style_labels];

    lgd             = legend(all_handles, all_labels, ...
                             'FontSize', legendFontSize, ...
                             'Interpreter', 'latex', ...
                             'NumColumns', ceil(numel(all_handles) / n_leg_rows));
    lgd.Layout.Tile = 'south';

    % Link Axes Row-Wise and Add Super-Title
    %----------------------------------------
    linkaxes(ax_handles(1, :), 'xy');
    linkaxes(ax_handles(2, :), 'xy');

    % sgtitle(sprintf('\\textbf{%s (%s): Neural Speech Tracking across Concatenated Trials}', strrep(subject, '_', '\_'), strrep(condition, '_', '\_')), 'Interpreter', 'latex', 'FontSize', sgtitleFontSize);

end % subjects

%% Visualize Effect Sizes - Individual subjects
%--------------------------------------------------------------------------

% Select combinations for plotting
%---------------------------------
contr2plot = [2,1;
              3,2;
              4,3;      
              5,4;
              6,5];

is_a_member        = ismember(contrasts, contr2plot, 'rows');
contr2plot_indices = find(is_a_member);
n_contr2plot       = length(contr2plot_indices);

% Select conditions for plotting
%--------------------------------------------------------------------------
% datatypes_to_plot = {'sorted_with_replacement'};
datatypes_to_plot = {'sorted_with_replacement', 'shuffled_circshift'};
% datatypes_to_plot = {'sorted_with_replacement_circshift'};
% datatypes_to_plot = {'shuffled'};
% datatypes_to_plot = {'sorted_with_replacement', 'sorted_with_replacement_circshift', 'shuffled', 'shuffled_circshift'};

conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Plot data for each subject
%--------------------------------------------------------------------------
n_datatypes = length(datatypes_to_plot);
n_cond2plot = length(conditions2plot);
con_idxs    = find(ismember(conditions,conditions2plot));

% cmap = distinguishable_colors(n_contr2plot); 
cmap = lines(n_contr2plot); 

% Define fixed properties - Dynamic linestyles and colors
prop                                             = struct();
prop.linestyle.sorted_with_replacement           = '-';
prop.linestyle.sorted_with_replacement_circshift = '--';
prop.linestyle.shuffled                          = '-.';
prop.linestyle.shuffled_circshift                = ':';

% Define font sizes for plot elements
sgtitleFontSize     = 18; 
titleFontSize       = 18; 
axisLabelFontSize   = 14; 
tickLabelFontSize   = 12; 
legendFontSize      = 12; 
textBoxFontSize     = 14; 

for sub_idx = 1:n_subj 
    subject = subjectnames{sub_idx};
    snr_map = find(sub_snr_indices(sub_idx, :)); % Get the logical indices for this subject

    figure('color','white','name',sprintf("%s: Individual Effect Size",subject),'WindowState', 'maximized');
    tiledlayout(n_cond2plot, n_sens);
    
    % Pre-allocate ax_handles array for the current figure
    ax_handles = gobjects(n_sens, n_cond2plot);
    % Pre-allocate arrays to store handles for the legend
    h_datasets = gobjects(n_contr2plot, 1);
    p_datasets = gobjects(n_datatypes, 1);
    h_fill     = gobjects(1);    

    % Global axis limits
    %-------------------
    all_data = cell(1,n_datatypes);
    for fn_idx = 1:numel(datatypes_to_plot)
        field            = datatypes_to_plot{fn_idx};    
        effect_sizes     = stats_effect_size.(field).subjects(sub_idx, con_idxs, :, :, contr2plot_indices);
        all_data{fn_idx} = effect_sizes(:)';
    end

    y_min    = min([all_data{:}]);
    y_max    = max([all_data{:}]);
    ylim_min = y_min - 0.1 * (y_max - y_min);
    ylim_max = y_max + 0.1 * (y_max - y_min);
    xlim_min = 0;
    xlim_max = max(vertcat(subset_sizes_all{sub_idx, con_idxs, :, snr_map}), [], 'all');
    clear y_min y_max all_data

    for con_idx2 = 1:n_cond2plot
        con_idx   = con_idxs(con_idx2);
        condition = conditions{con_idx};

        for sens_idx = 1:n_sens
            sensor = sensor_labels{sens_idx};
    
            ax_handles(con_idx2, sens_idx)          = nexttile; 
            ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

            hold on;
    
            % Plot all curves
            %--------------------------------------------------------------
            for fn_idx = 1:n_datatypes
                field     = datatypes_to_plot{fn_idx};  
                linestyle = prop.linestyle.(field);
                
                for contr_idx = 1:n_contr2plot
                    contr_idx2plot = contr2plot_indices(contr_idx);
                    p_handle1      = plot(subset_sizes_max, squeeze(stats_effect_size.(field).subjects(sub_idx, con_idx, sens_idx,:, contr_idx2plot)), 'LineWidth', 1, 'LineStyle', linestyle, 'Color', cmap(contr_idx,:));   
                     
                    if fn_idx == 1 && sens_idx == 1 && con_idx2 == 1
                        h_datasets(contr_idx) = p_handle1;
                    end    
                end
    
                % Add mean effect size for selected options
                %------------------------------------------
                mean_effect_size = squeeze(mean(stats_effect_size.(field).subjects(sub_idx, con_idx, sens_idx,: , contr2plot_indices), 5, 'omitnan'));
                std_effect_size  = squeeze(std(stats_effect_size.(field).subjects(sub_idx, con_idx, sens_idx,: , contr2plot_indices), [], 5, 'omitnan'));
                n_elements       = sum(~isnan(mean_effect_size)); % for plotting
                
                h1        = mean_effect_size - std_effect_size;
                h2        = mean_effect_size + std_effect_size;
                p_handle2 = plot(subset_sizes_max, mean_effect_size, 'LineWidth', 2, 'LineStyle', linestyle, 'Color', 'k'); % Always black
                p_handle3 = fill([subset_sizes_max(1:n_elements), fliplr(subset_sizes_max(1:n_elements))], [h1(1:n_elements)', fliplr(h2(1:n_elements)')], [0.5,0.5,0.5], 'EdgeColor', 'none', 'FaceAlpha', 0.1); % grey patch color
    
                if sens_idx == 1 && con_idx2 == 1
                    p_datasets(fn_idx) = p_handle2;
    
                    % Capture the fill handle only once 
                    if fn_idx == 1
                        h_fill = p_handle3;
                    end
                end
    
                clear mean_effect_size std_effect_size h1 h2
            end
    
            hold off;
            box on;
            grid on;
            grid minor;
            if n_cond2plot == 1
                axis square;
        	end
            % Set the same y-axis limits for every subplot
            xlim([xlim_min, xlim_max]); 
            ylim([ylim_min, ylim_max]);

            if sens_idx == 1
                ylabel("Effect Size (Cohen's d_z)")
            else
                yticklabels([]);
            end

            if con_idx2 == n_cond2plot
                xlabel('Number of concatenated trials', 'FontSize', axisLabelFontSize);
            else
                xticklabels([]);
            end

            if con_idx2 == 1
                title(sensor, 'FontSize', titleFontSize)
            end
    
            % Add modified labels 
            %--------------------
            if sens_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                     'String', condition, ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'none', ...
                     'FontSize', textBoxFontSize)
            end
    
        end % sensors
    end % conditions
    
    legend_handles = [];
    legend_labels  = {};
    
    % Add entries for the colored lines (Intelligibility Pairs)
    valid_handles  = isgraphics(h_datasets);
    legend_handles = [legend_handles; h_datasets(valid_handles)];
    legend_labels  = [legend_labels, contr_label(contr2plot_indices(valid_handles))'];
    
    % Add entries for the mean lines (one per dataset/linestyle)
    valid_handles = isgraphics(p_datasets);
    mean_labels   = cell(1, sum(valid_handles));
    temp_labels   = datatypes_to_plot(valid_handles); % Get only the labels for which we have handles
    for i = 1:numel(temp_labels)
        mean_labels{i} = ['Mean (' strrep(temp_labels{i},'_','-') ')'];
    end
    legend_handles = [legend_handles; p_datasets(valid_handles)];
    legend_labels  = [legend_labels, mean_labels];
    
    % Add a single entry for the shaded standard deviation area
    if isgraphics(h_fill)
        legend_handles = [legend_handles; h_fill];
        legend_labels  = [legend_labels, 'Mean \pm Std. Dev.'];
    end
    
    % Create the legend in the east tile if there are valid entries
    if ~isempty(legend_handles)
        lgd             = legend(legend_handles, legend_labels, 'FontSize', legendFontSize, 'Interpreter', 'tex');
        lgd.Layout.Tile = 'east';
    end

    linkaxes(ax_handles(:), 'xy');
    sgtitle(sprintf('%s: Effect Size (mean-difference/pooled-std) against concatenated sentences',subject), 'FontWeight', 'normal', 'Interpreter', 'none', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');
    
end % Loop over subject

%% Visualize Effect Sizes - Gavg
%--------------------------------------------------------------------------

% Select combinations for plotting
%---------------------------------
contr2plot = [2,1;
              3,2;
              4,3;      
              5,4;
              6,5];

is_a_member        = ismember(contrasts, contr2plot, 'rows');
contr2plot_indices = find(is_a_member);
n_contr2plot       = length(contr2plot_indices);

% Select conditions for plotting
%--------------------------------------------------------------------------
% datatypes_to_plot = {'sorted_with_replacement'};
datatypes_to_plot = {'sorted_with_replacement', 'shuffled_circshift'};
% datatypes_to_plot = {'sorted_with_replacement_circshift'};
% datatypes_to_plot = {'shuffled'};
% datatypes_to_plot = {'sorted_with_replacement', 'sorted_with_replacement_circshift', 'shuffled', 'shuffled_circshift'};

conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Plot data for each subject
%--------------------------------------------------------------------------
n_datatypes = length(datatypes_to_plot);
n_cond2plot = length(conditions2plot);
con_idxs    = find(ismember(conditions,conditions2plot));

% cmap = distinguishable_colors(n_contr2plot); 
cmap = lines(n_contr2plot); 

% Define fixed properties - Dynamic linestyles and colors
prop                                             = struct();
prop.linestyle.sorted_with_replacement           = '-';
prop.linestyle.sorted_with_replacement_circshift = '--';
prop.linestyle.shuffled                          = '-.';
prop.linestyle.shuffled_circshift                = ':';

% Define font sizes for plot elements
sgtitleFontSize     = 18; 
titleFontSize       = 18; 
axisLabelFontSize   = 14; 
tickLabelFontSize   = 12; 
legendFontSize      = 12; 
textBoxFontSize     = 14; 

figure('color', 'white', 'name', "Gavg Effect Size",'WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);

% Pre-allocate ax_handles array for the current figure
ax_handles = gobjects(n_sens, n_cond2plot);
% Pre-allocate arrays to store handles for the legend
h_datasets = gobjects(n_contr2plot, 1);
p_datasets = gobjects(n_datatypes, 1);
h_fill     = gobjects(1);   

% Global axis limits
%-------------------
all_data = cell(1,n_datatypes);
for fn_idx = 1:numel(datatypes_to_plot)
    field            = datatypes_to_plot{fn_idx};    
    effect_sizes     = stats_effect_size.(field).gavg(con_idxs, :, :, contr2plot_indices);
    all_data{fn_idx} = effect_sizes(:)';
end

y_min    = min([all_data{:}]);
y_max    = max([all_data{:}]);
ylim_min = y_min - 0.1 * (y_max - y_min);
ylim_max = y_max + 0.1 * (y_max - y_min);
xlim_min = 0;
xlim_max = max(vertcat(subset_sizes_all{sub_idx, con_idxs, :, snr_map}), [], 'all');
clear y_min y_max all_data

for con_idx2 = 1:n_cond2plot
    con_idx   = con_idxs(con_idx2);
    condition = conditions{con_idx};

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold on;

        % Plot all curves
        %--------------------------------------------------------------
        for fn_idx = 1:n_datatypes
            field     = datatypes_to_plot{fn_idx};  
            linestyle = prop.linestyle.(field);
            
            for contr_idx = 1:n_contr2plot
                contr_idx2plot = contr2plot_indices(contr_idx);
                p_handle1      = plot(subset_sizes_max, squeeze(stats_effect_size.(field).gavg(con_idx, sens_idx,:, contr_idx2plot)), 'LineWidth', 1, 'LineStyle', linestyle, 'Color', cmap(contr_idx,:));   
                 
                if fn_idx == 1 && sens_idx == 1 && con_idx2 == 1
                    h_datasets(contr_idx) = p_handle1;
                end    
            end

            % Add mean effect size for selected options
            %------------------------------------------
            mean_effect_size = squeeze(mean(stats_effect_size.(field).gavg(con_idx, sens_idx,: , contr2plot_indices), 4, 'omitnan'));
            std_effect_size  = squeeze(std(stats_effect_size.(field).gavg(con_idx, sens_idx,: , contr2plot_indices), [], 4, 'omitnan'));
            n_elements       = sum(~isnan(mean_effect_size)); % for plotting
            
            h1        = mean_effect_size - std_effect_size;
            h2        = mean_effect_size + std_effect_size;
            p_handle2 = plot(subset_sizes_max, mean_effect_size, 'LineWidth', 2, 'LineStyle', linestyle, 'Color', 'k'); % Always black
            p_handle3 = fill([subset_sizes_max(1:n_elements), fliplr(subset_sizes_max(1:n_elements))], [h1(1:n_elements)', fliplr(h2(1:n_elements)')], [0.5,0.5,0.5], 'EdgeColor', 'none', 'FaceAlpha', 0.1); % grey patch color

            if sens_idx == 1 && con_idx2 == 1
                p_datasets(fn_idx) = p_handle2;

                % Capture the fill handle only once 
                if fn_idx == 1
                    h_fill = p_handle3;
                end
            end

            clear mean_effect_size std_effect_size h1 h2
        end

        hold off;
        box on;
        grid on;
        grid minor;
        if n_cond2plot == 1
            axis square;
        end
        % Set the same y-axis limits for every subplot
        xlim([xlim_min, xlim_max]); 
        ylim([ylim_min, ylim_max]);
    
        if sens_idx == 1
            ylabel("Effect Size (Cohen's d_z)")
        else
            yticklabels([]);
        end
    
        if con_idx2 == n_cond2plot
            xlabel('Number of concatenated trials', 'FontSize', axisLabelFontSize);
        else
            xticklabels([]);
        end
    
        if con_idx2 == 1
            title(sensor, 'FontSize', titleFontSize)
        end
    
        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', textBoxFontSize)
        end
    
    end % sensors
end % conditions
    
legend_handles = [];
legend_labels  = {};

% Add entries for the colored lines (Intelligibility Pairs)
valid_handles  = isgraphics(h_datasets);
legend_handles = [legend_handles; h_datasets(valid_handles)];
legend_labels  = [legend_labels, contr_label(contr2plot_indices(valid_handles))'];

% Add entries for the mean lines (one per dataset/linestyle)
valid_handles = isgraphics(p_datasets);
mean_labels   = cell(1, sum(valid_handles));
temp_labels   = datatypes_to_plot(valid_handles); % Get only the labels for which we have handles
for i = 1:numel(temp_labels)
    mean_labels{i} = ['Mean (' strrep(temp_labels{i},'_','-') ')'];
end
legend_handles = [legend_handles; p_datasets(valid_handles)];
legend_labels  = [legend_labels, mean_labels];

% Add a single entry for the shaded standard deviation area
if isgraphics(h_fill)
    legend_handles = [legend_handles; h_fill];
    legend_labels  = [legend_labels, 'Mean \pm Std. Dev.'];
end

% Create the legend in the east tile if there are valid entries
if ~isempty(legend_handles)
    lgd             = legend(legend_handles, legend_labels, 'FontSize', legendFontSize, 'Interpreter', 'tex');
    lgd.Layout.Tile = 'east';
end

linkaxes(ax_handles(:), 'xy');
sgtitle("Gavg Effect Size (mean-difference/pooled-std) against concatenated sentences", 'FontWeight', 'normal', 'Interpreter', 'none', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

%% Fit Psychometric Functions - Preparations
%--------------------------------------------------------------------------
% 1. NOISE FLOOR (GUESS RATE) ESTIMATION
%    Pools control distributions to establish chance-level decoding. 
%    Computes percentiles (2.5, 50, 97.5) to define the 'g' parameter 
%    (lower asymptote) for the sigmoid model.
%
% 2. TASKLIST GENERATION & FILTERING
%    Generates a master index of all subject/session/sensor/trial combinations 
%    and filters for validity based on available recorded data.
%
% 3. DATA RE-ARRANGEMENT & OPTIMIZATION
%    Flattens multidimensional data into a 1D cell array ('corr_distr_all'). 
%    Optimized for 'parfor' to minimize memory overhead and accelerate 
%    parallelized fitting.
%
% 4. FOUR-POINT VALIDITY CHECK (QC)
%    Strict gatekeeper logic ensuring only viable trends proceed to fitting:
%      - Check 1: Response significantly above noise floor (Cohen's d > 0.5).
%      - Check 2: Positive growth trend between SNR steps (d > 0.5).
%      - Check 3: No more than 2 SNRs below the mean noise floor.
%      - Check 4: No significant "roll-off" (drop) at the highest SNR level.

% Estimate noise floor (guess rate)
%--------------------------------------------------------------------------
control_conditions = {'sorted_with_replacement_circshift','shuffled_circshift'};

% Store 
guess_rates        = zeros(n_subj, n_cond, n_sens, n_trials_max, 3); % pooled across snrs
pooled_guess_rates = zeros(n_cond, n_sens, n_trials_max, 3); % pooled across snrs and subjects
noise_floor_distr  = cell(n_subj, n_cond, n_sens, n_trials_max);

for con_idx = 1:n_cond
    condition = conditions{con_idx};
    for sens_idx = 1:n_sens
        sensor      = sensor_labels{sens_idx};
        dist_pooled = [];
        for sub_idx = 1:n_subj
            dist_cond = [];

            % Pool distributions across control conditions
            %---------------------------------------------
            for fn_idx = 1:numel(control_conditions)

                field  = control_conditions{fn_idx};
                % Pad each matrix with NaNs to reach max_rows
                distr2add = corr_distr_vals.(field).distr(sub_idx, con_idx, sens_idx, :);
                distr2add = cellfun(@(x) [x; NaN(n_trials_max - size(x, 1), size(x, 2))], distr2add, 'UniformOutput', false);
                % Merge distributions
                dist_cond = [dist_cond, [distr2add{:}]];
                clear distr2add
                
            end

            % Store for each number of conatenated trials
            for trl_idx = 1:n_trials_max
                distr_trl                                           = dist_cond(trl_idx,:);
                guess_rates(sub_idx, con_idx, sens_idx, trl_idx, :) = prctile(distr_trl(~isnan(distr_trl)), [2.5, 50, 97.5]);

                % Save noise floor distributions for later contrasts
                % against noise floor
                noise_floor_distr{sub_idx, con_idx, sens_idx, trl_idx} = distr_trl;
                clear distr_trl
            end

            % Pool distributions across subjects
            %-----------------------------------
            dist_pooled = [dist_pooled, dist_cond];

            clear dist_cond    
        end % subjects

        % Pool data across subjects
        %--------------------------
        % figure
        % histogram(dist_pooled(80,:))

        % Store for each number of conatenated trials
        for trl_idx = 1:n_trials_max
            distr_trl                                         = dist_pooled(trl_idx,:);
            pooled_guess_rates(con_idx, sens_idx, trl_idx, :) = prctile(distr_trl(~isnan(distr_trl)), [2.5, 50, 97.5]);
            clear distr_trl
        end
        clear dist_pooled

        fprintf('Noise floor (%s / %s) estimated.\n',condition, sensor);
    end % sensors
end % conditions
fprintf('Noise floor estimated.\n');

% Generate filtered tasklist
%--------------------------------------------------------------------------

% Get maximum trials for each combination (across snrs)
max_trials_map = max(n_trials_all(1:n_subj, 1:n_cond, 1:n_sens, :), [], 4, 'omitnan');
[S, C, SN, T]  = ndgrid(1:n_subj, 1:n_cond, 1:n_sens, 1:n_trials_max);
task_list      = [S(:), C(:), SN(:), T(:)];
n_total_tasks  = size(task_list, 1);

% Filter: Only keep T where T is <= the max trials for that specific combination
valid_task_idx     = T <= max_trials_map(sub2ind(size(max_trials_map), S, C, SN));
valid_task_idx     = valid_task_idx(:);
n_tasks_to_compute = sum(valid_task_idx);

% Optimization: Reduce memory load and rearrange data for computation and
% later plotting
%--------------------------------------------------------------------------
data_fields = {'sorted_with_replacement', 'sorted_with_replacement_circshift', ...
               'shuffled', 'shuffled_circshift'};
n_perms_max = struct();

% Flatten the data into a single dimension indexed by tsk_idx
corr_distr_all = struct(); 

for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    % Initialize data
    corr_distr_all.(field) = cell(n_total_tasks, 1);
    n_perms_max.(field)    = max(n_perms_all.(field), [], 'all');

    for tsk_idx = 1:n_total_tasks
        if valid_task_idx(tsk_idx)
            % Grab exactly what this task needs
            sub_idx  = task_list(tsk_idx, 1);
            con_idx  = task_list(tsk_idx, 2);
            sens_idx = task_list(tsk_idx, 3);
            trl_idx  = task_list(tsk_idx, 4);
    
            snr_map    = find(sub_snr_indices(sub_idx, :));
            n_snrs_sub = length(snr_map); 
            distr      = nan(n_perms_max.(field), n_snrs_max);

            for sub_snr_idx =  1:n_snrs_sub
               snr_idx = snr_map(sub_snr_idx);
    
               distr2add = corr_distr_vals.(field).distr{sub_idx, con_idx, sens_idx, snr_idx}; 
               n_trials  = n_trials_all(sub_idx, con_idx, sens_idx, snr_idx);
               % Only sample valid (present) snrs
               if trl_idx <= n_trials
                   distr2add         = distr2add(trl_idx,:);
                   distr(:, snr_idx) = distr2add;
               end
               clear distr2add
            end
            corr_distr_all.(field){tsk_idx} = distr;
            clear distr
            
        end % valid tasks
    end % all tasks
end % datatypes

fprintf('Re-arranged conditions computed.\n');

% Check data validity (Monotonicity and Effect Size)
%--------------------------------------------------------------------------
% This section verifies that each task (subject/condition/sensor/subset) 
% produces a valid psychometric trend. Four criteria are checked:
%   1. High discriminability: Mean response must be significantly above noise floor.
%   2. Incremental growth: Positive effect sizes between increasing SNR levels.
%   3. Noise Floor limit: No more than 2 conditions should fall below the noise floor.
%   4. Saturation logic: Higher SNRs should generally yield higher correlations.
fit_validity_monotonicity = false(n_total_tasks, 1);

% Select combinations for plotting
%---------------------------------
% check for all contrasts with L>U
[L, U]       = meshgrid(1:n_snrs_max, 1:n_snrs_max);
mask         = L > U; 
contr2test   = [L(mask), U(mask)];
is_a_member  = ismember(contrasts, contr2test, 'rows');
contr_idxs   = find(is_a_member);
n_contr2test = length(contr_idxs);

for tsk_idx = 1:n_total_tasks

    % ONLY compute if combination is valid
    if valid_task_idx(tsk_idx)

        % Extract indices for this specific task
        sub_idx  = task_list(tsk_idx, 1);
        con_idx  = task_list(tsk_idx, 2);
        sens_idx = task_list(tsk_idx, 3);
        trl_idx  = task_list(tsk_idx, 4);

        % PART 1: Effect Size against noise floor 
        %------------------------------------------------------------------

        % Code to visualize distributions
        %--------------------------------
        % distr1 = noise_floor_distr{sub_idx, con_idx, sens_idx, trl_idx};
        % figure
        % hold on
        % histogram(distr1, 'DisplayName', 'Baseline');
        % for snr_idx = 1:6
        %     distr2 = corr_distr_all.sorted_with_replacement{tsk_idx}(:,snr_idx)'; 
        %     % Plot and set DisplayName for each SNR
        %     h = histogram(distr2);
        %     set(h, 'DisplayName', sprintf('SNR %d', snr_idx));
        % end
        % hold off
        % lgd = legend('show', 'Location', 'best');

        % Effect Size against noise floor
        %--------------------------------
        % Parameter noise floor
        distr1 = noise_floor_distr{sub_idx, con_idx, sens_idx, trl_idx};
        var1   = var(distr1, 'omitnan');
        n1     = sum(~isnan(distr1));

        snr_map      = find(sub_snr_indices(sub_idx, :));
        n_snrs_sub   = length(snr_map); 
        effect_sizes = nan(1, n_snrs_max);

        for sub_snr_idx =  1:n_snrs_sub
           snr_idx = snr_map(sub_snr_idx);

           distr2 = corr_distr_all.sorted_with_replacement{tsk_idx}(:, snr_idx)'; 
           % Mean difference      
           mean_diff = mean(distr2, 'omitnan') - mean(distr1, 'omitnan');
           % Pooled standard deviation
           var2        = var(distr2, 'omitnan');
           n2          = sum(~isnan(distr2));
           pooled_std  = sqrt( ((n1-1)*var1 + (n2-1)*var2)/(n1+n2-2) ); % weight with number of samples
           % Effect Size
           effect_sizes(snr_idx) = mean_diff/pooled_std;
           clear distr2
        end
        clear distr1

        % Check 1: Average effect size across SNRs (excluding lowest) must be medium 
        check1 = mean(effect_sizes(2:end), 'omitnan') > 0.5; % large effect against noise
        clear effect_sizes

        % PART 2: Effect size between SNR levels
        %---------------------------------------   
        % Have already been computed

        % Otherwise - Compute them with this code (leads to same results)
        %----------------------------------------
        % effect_sizes = nan(1,length(contr2test));
        % for contr_idx = 1:length(contr2test)
        %     idx1 = contr2test(contr_idx,1);
        %     idx2 = contr2test(contr_idx,2);
        % 
        %     if all(ismember([idx1, idx2], snr_map))
        % 
        %        distr1 = corr_distr_all.sorted_with_replacement{tsk_idx}(:,idx1)'; 
        %        distr2 = corr_distr_all.sorted_with_replacement{tsk_idx}(:,idx2)'; 
        %        % Mean difference      
        %        mean_diff = mean(distr1, 'omitnan') - mean(distr2, 'omitnan');
        %        % Pooled standard deviation
        %        var1        = var(distr1, 'omitnan');
        %        var2        = var(distr2, 'omitnan');
        %        n1          = sum(~isnan(distr1));
        %        n2          = sum(~isnan(distr2));
        %        pooled_std  = sqrt( ((n1-1)*var1 + (n2-1)*var2)/(n1+n2-2) ); % weight with number of samples
        %        % Effect Size
        %        effect_sizes(contr_idx) = mean_diff/pooled_std;
        %        clear distr1 distr2
        %     end
        % end

        effect_sizes = squeeze(stats_effect_size.sorted_with_replacement.subjects(sub_idx, con_idx, sens_idx, trl_idx, contr_idxs));
        % Check 2: Average trend between steps must show a "medium" effect
        check2 = mean(effect_sizes, 'omitnan') > 0.5;
        clear effect_sizes

        % PART 3: Global Mean Trends 
        % Check that mean reconstruction accuracy in no more than two conditions
        % is above maximum or below minimum value
        %------------------------------------------------------------------
        data_means = mean(corr_distr_all.sorted_with_replacement{tsk_idx}, 1, 'omitnan');

        % Check 3: At most 2 SNRs can be poorer than the noise floor
        %-----------------------------------------------------------
        mean_noise = mean(noise_floor_distr{sub_idx, con_idx, sens_idx, trl_idx}, 'omitnan');
        check3     = sum(data_means < mean_noise) <= 2; 

        % Check 4: Values should generally increase towards the max SNR
        %--------------------------------------------------------------
        check4     = sum(data_means(1:end-1) > data_means(end)) <= 2;
        
        % Final check
        %------------------------------------------------------------------
        fit_validity_monotonicity(tsk_idx) = check1 && check2 && check3 && check4;
    end % valid tasks
end % total tasks
fprintf('Amount of valid data for fit: %.1f%%.\n', 100*sum(fit_validity_monotonicity)/sum(valid_task_idx));
fprintf('Data validity for fit has been checked!.\n');

% Extract distribution for fit
distr4fit = corr_distr_all.sorted_with_replacement;

% Reshape all correlation distributions
%--------------------------------------------------------------------------
% That way it is easier to plot them (RENAME)
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};
    % Only reshape once
    if size(corr_distr_all.(field),1) == n_total_tasks
        corr_distr_all.(field) = reshape(corr_distr_all.(field), [n_subj, n_cond, n_sens, n_trials_max]);      
    end
end


%% Perform parallelized fits
%--------------------------------------------------------------------------
fprintf('\n--- Starting psychometric fitting ---\n');

% Select guess_rate option
%-------------------------
% guess_rate_option = {'individual','fixed'}; % individual guess rate for each subject (fixed median)
guess_rate_option = {'individual','fitted'}; % individual guess rate for each subject (fitted wihtin boundaries)
% guess_rate_option = {'pooled','fixed'}; % pooled guess rate across subjecta
% guess_rate_option = {'pooled','fitted'}; % individual guess rate for each subject

% Select fitting method
%----------------------
% Number of fits during fitting routine
n_fits = 50; 
n_best = 5;

% Define the minimum acceptable R-squared to mark as bad 
rsquare_threshold = 0.4; 

% Setup and Pre-allocation 
%-------------------------
% Pre-allocate output arrays as flat vectors for parfor efficiency
srt_neuro_all             = nan(n_total_tasks, 2); % threshold and corr value
fit_validity_rsquare      = false(n_total_tasks, 1);
fit_validity_srt_neuro    = false(n_total_tasks, 1);
fit_rsquare_all           = nan(n_total_tasks, n_fits);
fit_srt_neuro_all         = nan(n_total_tasks, n_fits);
fit_rsquare               = nan(n_total_tasks, 1);
fit_psyfunc4plot          = cell(n_total_tasks, 2);

% Counter setup for parallelized loop
q = parallel.pool.DataQueue;
% We pass n_total_tasks into the function handle so it knows the limit
afterEach(q, @(x) n_updateProgress(n_tasks_to_compute));

% Single Parallel Loop
%---------------------
myCluster = parcluster('Processes');
delete(myCluster.Jobs);
max_workers    = parcluster('local').NumWorkers;
workers_to_use = min([n_total_tasks, max_workers, n_subj]);

% Perfrom parallelized loop
%--------------------------
parpool(workers_to_use);
parfor tsk_idx = 1:n_total_tasks

    % ONLY compute if combination is valid
    if valid_task_idx(tsk_idx)
    
        % Extract indices for this specific task
        sub_idx  = task_list(tsk_idx, 1);
        con_idx  = task_list(tsk_idx, 2);
        sens_idx = task_list(tsk_idx, 3);
        trl_idx  = task_list(tsk_idx, 4);

        % Data Preparation 
        %-----------------
        % Get SNR mapping for this subject
        snr_map      = find(sub_snr_indices(sub_idx, :));
        snrs4fit     = snrs(sub_idx, snr_map);
        intellis4fit = intelligibilities_adapted(sub_idx, snr_map);
    
        % Extract the specific data slice for this fit
        corrs4fit = distr4fit{tsk_idx}(:, snr_map);
    
        % % Plot distributions over snrs
        % figure
        % plot(snrs4fit, corrs4fit, 'x')
        % 
        % % Plot mean values 
        % figure
        % errorbar(mean(corrs4fit, 1, 'omitnan'), std(corrs4fit, 1, 'omitnan'), 'x')
        
        % Guess Rate Selection
        if strcmp(guess_rate_option{1}, 'individual')
            guess_rate = squeeze(guess_rates(sub_idx, con_idx, sens_idx, trl_idx, :));
        else
            guess_rate = squeeze(pooled_guess_rates(con_idx, sens_idx, trl_idx, :));
        end
        
        % Input data
        snrs_in  = repmat(snrs4fit, n_perms_max.sorted_with_replacement, 1);
        snrs_in  = snrs_in(:);
        corrs_in = corrs4fit(:);
        
        % figure
        % plot(snrs_in, corrs_in, 'x')
    
        % Identify and remove nans
        % High trial numbers might not have all snrs present (e.g. 5<6, missing control condition)
        valid_idx = ~isnan(snrs_in) & ~isnan(corrs_in);
        
        % Fitting of Psychometric Function 
        %--------------------------------- 
        % performed on all data
        [fitObj, gof, rsq_store, threshold_store] = fit_psychometric_function(snrs_in(valid_idx), corrs_in(valid_idx), guess_rate, guess_rate_option{2}, n_fits, n_best);
    
        % Store estimated threshold
        srt_neuro_all(tsk_idx, :) = [fitObj.m, fitObj(fitObj.m)];
        
        % Store estimated psychometric function
        snrs4plot                    = linspace(snrs4fit(1) - 5, snrs4fit(end) + 5, 100); % add +- 5dB window
        fit_psyfunc4plot(tsk_idx, :) = {snrs4plot, fitObj(snrs4plot)};
    
        % Store r-squared values
        fit_rsquare_all(tsk_idx, :)   = rsq_store;
        fit_rsquare(tsk_idx, 1)       = gof.rsquare; 
        fit_srt_neuro_all(tsk_idx, :) = threshold_store;
    
        % Sequantial: without parfor
        % fprintf('Task %d/%d fitted (sub_idx: %d, con_idx: %d, sens_idx: %d, trl_idx: %d).\n', ...
        %         tsk_idx, n_total_tasks, sub_idx, con_idx, sens_idx, trl_idx);
    
        % Send update to the DataQueue
        send(q, tsk_idx);

    end % valid tasks

end % tasks

% Cleanup
%--------
delete(gcp('nocreate')); % Close the parallel pool if it's running
% clear distr4fit

% Check validity of fits
%-----------------------
% R-squared threshold
valid_idx                       = fit_rsquare > rsquare_threshold; 
fit_validity_rsquare(valid_idx) = true;
fprintf('Amount of valid data for fit: %.1f%%.\n', 100*sum(fit_validity_rsquare)/sum(valid_task_idx));

% SRT_neuro range
srt_neuro                         = srt_neuro_all(:, 1);
valid_idx                         = (srt_neuro >= -30) & (srt_neuro <= 0);
fit_validity_srt_neuro(valid_idx) = true;
fprintf('Amount of valid data for fit: %.1f%%.\n', 100*sum(fit_validity_srt_neuro)/sum(valid_task_idx));
clear srt_neuro 
fprintf('All fits computed.\n');

% Reshape results into 4D structures
%--------------------------------------------------------------------------
results_fit = struct();
% Store Fit Validity
results_fit.is_good_fit.valid_monotonicity = reshape(fit_validity_monotonicity, [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.is_good_fit.valid_rsquare      = reshape(fit_validity_rsquare, [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.is_good_fit.valid_srt_neuro    = reshape(fit_validity_srt_neuro, [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.rsquare                        = reshape(fit_rsquare, [n_subj, n_cond, n_sens, n_trials_max]);
% Store estimated SRTneuro and fitted timecourse
results_fit.srt_neuro                      = reshape(srt_neuro_all(:,1), [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.srt_neuro_corr                 = reshape(srt_neuro_all(:,2), [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.psyfunc_snrs                   = reshape(fit_psyfunc4plot(:,1), [n_subj, n_cond, n_sens, n_trials_max]);
results_fit.psyfunc_snrs_corr              = reshape(fit_psyfunc4plot(:,2), [n_subj, n_cond, n_sens, n_trials_max]);
% Iterative fits
results_fit.fit_rsquare_all                = reshape(fit_rsquare_all, [n_subj, n_cond, n_sens, n_trials_max, n_fits]);
results_fit.fit_srt_neuro_all              = reshape(fit_srt_neuro_all, [n_subj, n_cond, n_sens, n_trials_max, n_fits]);

% Save fitted data 
%-----------------
% turned of for safety reasons
filename  = "psychometric_fits.mat";
save_data = false; 
if save_data & exist(filename, 'file') 
    error('File already exists! Change the filename to avoid overwriting.');
elseif save_data & ~exist(filename, 'file') 
    save(filename,"results_fit", "guess_rate_option", "n_fits", "n_best", "rsquare_threshold", "-v7.3")
end

% Load data
%----------
load_data = false;
if load_data
    load("psychometric_fits.mat")
end

% clear fit_validity_monotonicity fit_validity_rsquare fit_validity_srt_neuro fit_rsquare ...
%       srt_neuro_all fit_psyfunc4plot fit_rsquare_all fit_srt_neuro_all

%% Compute SRTneuro Metrics after fit
%--------------------------------------------------------------------------
% 1. VALIDATION FILTERING
%    Combines R-squared, threshold range, and monotonicity flags into a 
%    final 'is_good_fit' mask to exclude unreliable psychometric curves.
%
% 2. GROUND TRUTH SELECTION (SRT_beh)
%    Sets the behavioral reference based on the chosen 'srt_option' 
%    (e.g., experiment-fixed, session-specific, or final measured run).
%
% 3. OUTLIER & BIAS HANDLING
%    Removes statistical outliers and applies subject-specific corrections 
%    (e.g., adjusting sub-00's fixed threshold).
%
% 4. CORE METRIC CALCULATION
%    Computes the difference between neural and behavioral thresholds:
%    - Precision: Mean/Median error, STD, and RMSE.
%    - Tracking: Pearson correlation (r) and p-values per condition.
%
% 5. STATISTICAL STABILITY
%    Applies FDR correction to p-values and assesses fit consistency by 
%    calculating the variance of thresholds across iterations.

% Choose which meausred SRTs should be used
%------------------------------------------
srt_option = 'option1'; % Same SRT for all sessions (used during experiment)
% srt_option = 'option2'; % Session-specific SRT
% srt_option = 'option3'; % Take last srt measured for all sessions

% Select definition of a good fit
%--------------------------------
% Select options included to be considered a good fit
% rsquare: value must be below threshold
% threshold: estimated thresholds not too close to boundaries
% monotonicity: accuracy increases with SNR
gof_options = {'rsquare','srt_neuro','monotonicity'};

is_good_fit = true(n_subj, n_cond, n_sens, n_trials_max);
for fn_idx = 1:numel(gof_options)
    is_good_fit = and(is_good_fit, results_fit.is_good_fit.(sprintf('valid_%s', gof_options{fn_idx})));
end
fprintf('Amount of good data for analysis: %.1f%%.\n', 100*sum(is_good_fit(:))/sum(valid_task_idx));

% Enable outlier removal
remove_outlier = true; % true OR false

% Select behavioral SRTs
%--------------------------------------------------------------------------
srts     = snrs(:,unique_intelli_values == 50); 
srts_beh = nan(n_subj, n_cond);

for con_idx = 1:n_cond
    
    switch srt_option
        % Option 1: SRTs used during MEEG experiments
        %--------------------------------------------
        case 'option1'
            srts_beh(:,con_idx) = srts;
            % fix sub-00
            srts_beh(strcmp(subjectnames, 'sub-00'), :) = -11.6;

        % Option 2: Session-specific SRTs
        %--------------------------------
        case 'option2'

            condition = conditions{con_idx};
    
            switch condition
                case {'ses-01','ses-02'}
                    ses_idx                = str2double(condition(6));
                    session_data           = squeeze(srts_bids(:, ses_idx, :));
                    col_idx                = sum(~isnan(session_data), 2); % last srt measured in session
                    linear_idx             = sub2ind(size(session_data), (1:n_subj)', col_idx);
                    srts_beh(:,con_idx)    = session_data(linear_idx);
                case 'ses-pooled'
                    % mean?!
                    is_valid               = ~isnan(srts_bids);
                    run_indices            = repmat(reshape(1:3, [1, 1, 3]), [n_subj, 2, 1]);
                    run_indices(~is_valid) = -Inf; % Mask out the indices for NaN values
                    [~, idx_of_last_run]   = max(run_indices, [], 3);
                    [subj_grid, sess_grid] = ndgrid(1:n_subj, 1:2);
                    linear_idx             = sub2ind(size(srts_bids), subj_grid, sess_grid, idx_of_last_run); % Convert the (subj, sess, run_to_pick) into linear indices
                    last_run_values        = srts_bids(linear_idx);
                    srts_beh(:,con_idx)    = mean(last_run_values, 2, 'omitnan');   
            end

        % Option 3: Take last SRT measured for all sessions
        %--------------------------------------------------
        case 'option3'

            session_data        = squeeze(srts_bids(:, 2, :)); % take always from 2nd session
            col_idx             = sum(~isnan(session_data), 2); % last srt measured in session
            linear_idx          = sub2ind(size(session_data), (1:n_subj)', col_idx);
            srts_beh(:,con_idx) = session_data(linear_idx);
    end
end

% Notes
%--------------------------------------------------------------------------
% Comparison between behavioral SRTs drawn from MEG recordings which were
% used during the recordings and SRTs drawn from behavioral Olsa
% measurements

% From MEG recordings logs
% srts1 = snrs(:,unique_intelli_values == 50); 
% From behavioral Olsa measurements
% srts2 = srts_bids(:, 1, 2); % 1st session 

% Findings
%---------
% All SRTs equal except sub-00 and sub-08
% - sub-00
%   - fixed threshold was used during recording (-9.6 dB)
%     -> Adjust SNR towards - 11.6 dB
% - sub-08
%   - three SRTs were recorded during 1st recordings session cause 2nd
%     measurement was too good (-8.6, -11 dB) and rechecked -> 3rd
%     measurement with -10.2 dB was used
%     -> no interaction necessary

% Computation of Metrics
%--------------------------------------------------------------------------
srt_comparison            = struct();
srt_comparison.dist_diff   = nan(n_subj, n_cond, n_sens, n_trials_max);
srt_comparison.mean_diff   = nan(n_cond, n_sens, n_trials_max);
srt_comparison.median_diff = nan(n_cond, n_sens, n_trials_max);
srt_comparison.std_diff    = nan(n_cond, n_sens, n_trials_max);
srt_comparison.rmse_diff   = nan(n_cond, n_sens, n_trials_max);
srt_comparison.r_diff      = nan(n_cond, n_sens, n_trials_max);
srt_comparison.p_diff      = nan(n_cond, n_sens, n_trials_max);
srt_comparison.n_good      = nan(n_cond, n_sens, n_trials_max);

for con_idx = 1:n_cond
    condition = conditions{con_idx};

    % SRT_beh
    srt_beh = srts_bids(:, con_idx);

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};
        for trl_idx = 1:n_trials_max

            % SRT_neuro
            srt_neuro = results_fit.srt_neuro(:, con_idx, sens_idx, trl_idx);

            % Apply mask
            %-----------
            mask = squeeze(is_good_fit(:, con_idx, sens_idx, trl_idx));

            % Outlier removal
            if remove_outlier
                % 1D case - only SRT neuro
                mask_outlier = isoutlier(srt_neuro); 
            else
                mask_outlier = false(size(srt_neuro)); % nothing removed
            end

            % Merge
            mask = and(mask, ~mask_outlier);
    
            % Only compute for non-empty mask
            if any(mask)
                % Compute Metrics
                %----------------
                % Difference
                difference  = srt_neuro - srt_beh;
                n_good      = sum(mask);
                % Mean difference 
                mean_diff   = mean(difference(mask), 'omitnan');
                median_diff = median(difference(mask), 'omitnan');
                std_diff    = std(difference(mask), 'omitnan');
                rmse_diff   = sqrt(mean(difference(mask).^2, 'omitnan'));
    
                [r_pearson, p_pearson] = corr(srt_beh(mask), srt_neuro(mask), 'Type', 'Pearson');
    
                % Store data
                srt_comparison.dist_diff(:, con_idx, sens_idx, trl_idx) = difference;
                srt_comparison.mean_diff(con_idx, sens_idx, trl_idx)    = mean_diff;
                srt_comparison.median_diff(con_idx, sens_idx, trl_idx)  = median_diff;
                srt_comparison.std_diff(con_idx, sens_idx, trl_idx)     = std_diff;
                srt_comparison.rmse_diff(con_idx, sens_idx, trl_idx)    = rmse_diff;
                srt_comparison.r_diff(con_idx, sens_idx, trl_idx)       = r_pearson;
                srt_comparison.p_diff(con_idx, sens_idx, trl_idx)       = p_pearson;
                srt_comparison.n_good(con_idx, sens_idx, trl_idx)       = n_good;
                clear difference mean_diff median_diff std_diff rmse_diff r_pearson p_pearson
            end % mask check

        end % trials
    end % sensors
end % conditions

% Apply FDR on selected conditions 
%---------------------------------
% Select conditions for FDR correction of p-values
fdr_conditions     = {'ses-01','ses-02','ses-pooled'};
fdr_conditions_idx = ismember(conditions, fdr_conditions);

dim_idx                         = 1; % position of conditions argument
stats_corrected                 = apply_fdr_on_subset(srt_comparison.p_diff, fdr_conditions_idx, dim_idx);
srt_comparison.p_diff_corrected = stats_corrected;
clear stats_corrected

% Compute fit statistic across n_fits
%------------------------------------
fit_statistic                       = struct();
fit_statistic.fit_rsquare_all_std   = std(results_fit.fit_rsquare_all, [], 5, 'omitnan'); 
fit_statistic.fit_srt_neuro_all_std = std(results_fit.fit_srt_neuro_all, [], 5, 'omitnan'); 

fprintf('SRT statistics.\n');

%% Plot fitted r-squared values
%--------------------------------------------------------------------------

% Select data for plotting
%-------------------------
% r2           : final r-squared
% r2_std       : std of r-squared across n_fits
% srt_neuro    : estimated final SRT_neuro
% srt_neuro_std: std of SRT_neuro across n_fits

% datatype_to_plot = 'r2';
% datatype_to_plot = 'r2_std';
datatype_to_plot = 'srt_neuro';
% datatype_to_plot = 'srt_neuro_std';

% Select conditions
conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Plot data 
%--------------------------------------------------------------------------
n_cond2plot = length(conditions2plot);
con_idxs    = find(ismember(conditions,conditions2plot));

% Different color for each subject
cmap = distinguishable_colors(n_subj);

% Define font sizes for plot elements
sgtitleFontSize   = 18; 
titleFontSize     = 18; 
axisLabelFontSize = 14; 
tickLabelFontSize = 12; 
legendFontSize    = 12; 
textBoxFontSize   = 14; 

% Global axis limits
%-------------------
switch datatype_to_plot
    case 'r2'
        % ylim_min = min(results_fit.rsquare(:, con_idx, :, :), [], 'all') - 0.1;
        % ylim_max = max(results_fit.rsquare(:, con_idx, :, :), [], 'all') + 0.1;
        ylim_min = 0;
        ylim_max = 1;
        ylabel_text = 'R^2';
    case 'r2_std'
        all_data = fit_statistic.fit_rsquare_all_std(:, con_idxs, :, :);
        y_min    = min(all_data(:));
        y_max    = max(all_data(:));
        ylim_min = y_min - 0.1 * (y_max - y_min);
        ylim_max = y_max + 0.1 * (y_max - y_min);  
        ylabel_text = 'std(R^2)';
    case 'srt_neuro'
        all_data = results_fit.srt_neuro(:, con_idxs, :, :);
        y_min    = min(all_data(:));
        y_max    = max(all_data(:));
        ylim_min = y_min - 0.1 * (y_max - y_min);
        ylim_max = y_max + 0.1 * (y_max - y_min); 
        ylabel_text = 'SRT_{neuro}';
    case 'srt_neuro_std'
        all_data = fit_statistic.fit_srt_neuro_all_std(:, con_idxs, :, :);
        y_min    = min(all_data(:));
        y_max    = max(all_data(:));
        ylim_min = y_min - 0.1 * (y_max - y_min);
        ylim_max = y_max + 0.1 * (y_max - y_min);  
        ylabel_text = 'std(SRT_{neuro})';
end
xlim_min = 0;
xlim_max = max(vertcat(subset_sizes_all{:, con_idxs, :, :}), [], 'all');
clear all_data

figure('color', 'white', 'name', sprintf('Fit Quality: %s', ylabel_text), 'WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);

% Pre-allocate ax_handles array for the current figure
ax_handles  = gobjects(n_cond2plot, n_sens);
sub_handles = gobjects(n_subj, 1);

for con_idx2 = 1:n_cond2plot
    con_idx   = con_idxs(con_idx2);
    condition = conditions{con_idx};

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold on;

        % Plot data
        %------------------------------------------------------------------
        n_trials = max(n_trials_all(:, con_idx, sens_idx, :) ,[], 'all');

        % Plot individual data color-coded
        mean_data2plot = nan(n_subj, n_trials);
        for sub_idx = 1:n_subj

            switch datatype_to_plot
                case 'r2'
                    data2plot = squeeze(results_fit.rsquare(sub_idx, con_idx, sens_idx, :)); % subjects x n_trials
                case 'r2_std'
                    data2plot = squeeze(fit_statistic.fit_rsquare_all_std(sub_idx, con_idx, sens_idx, :)); % subjects x n_trials
                case 'srt_neuro'
                    data2plot = squeeze(results_fit.srt_neuro(sub_idx, con_idx, sens_idx, :)); % subjects x n_trials
                case 'srt_neuro_std'  
                    data2plot = squeeze(fit_statistic.fit_srt_neuro_all_std(sub_idx, con_idx, sens_idx, :)); % subjects x n_trials
            end

            % Plot data
            h_sub = plot(subset_sizes_max(1:n_trials), data2plot(1:n_trials), 'x', 'Color', cmap(sub_idx,:), 'DisplayName', subjectnames{sub_idx});
            if con_idx2 == 1 && sens_idx == 1
                sub_handles(sub_idx) = h_sub;
            end
            % Add data
            mean_data2plot(sub_idx, 1:length(data2plot)) = data2plot;
            clear data2plot
        end

        % Plot mean
        mean_data2plot = mean(mean_data2plot, 1, 'omitnan');
        h_mean         = plot(subset_sizes_max(1:n_trials), mean_data2plot(1:n_trials), '-x', 'Color', 'k', 'LineWidth', 2, 'DisplayName', 'Gavg');
        clear mean_data2plot
        hold off;
        box on;
        grid on;
        grid minor;
        if n_cond2plot == 1
            axis square;
        end
        % Set the same y-axis limits for every subplot
        xlim([xlim_min, xlim_max]); 
        ylim([ylim_min, ylim_max]);
    
        if sens_idx == 1
            ylabel(ylabel_text, 'Interpreter', 'tex', 'FontSize', axisLabelFontSize);
        else
            yticklabels([]);
        end
    
        if con_idx2 == n_cond2plot
            xlabel('Number of concatenated trials', 'FontSize', axisLabelFontSize);
        else
            xticklabels([]);
        end
    
        if con_idx2 == 1
            title(sensor, 'FontSize', titleFontSize)
        end
    
        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', textBoxFontSize)
        end

    end % sensors
end % conditions
linkaxes(ax_handles(:), 'xy');

sgtitle(sprintf('Fit Quality: %s', ylabel_text), 'FontWeight', 'normal', 'Interpreter', 'tex', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Combine subject handles and the mean handle
all_legend_handles = [sub_handles; h_mean];
lgd                = legend(all_legend_handles, 'Orientation', 'vertical', 'FontSize', legendFontSize, 'Interpreter', 'none');
lgd.Layout.Tile    = 'east';

%% Visualize individual olsa data (mean + std + fitted curves)
%--------------------------------------------------------------------------

% Select subject, conditions and number of concatenated trials
%-------------------------------------------------------------
sub_idx = 2;

% conditions2plot = conditions;
conditions2plot = {'ses-pooled'};

subset_size = 50; % Number of concatenated trials 

% Select conditions for plotting
%-------------------------------
% datatypes_to_plot = {'sorted_with_replacement'};
datatypes_to_plot = {'sorted_with_replacement', 'shuffled_circshift'};
% datatypes_to_plot = {'sorted_with_replacement_circshift'};
% datatypes_to_plot = {'shuffled'};
% datatypes_to_plot = {'sorted_with_replacement', 'sorted_with_replacement_circshift', 'shuffled', 'shuffled_circshift'};

% Plot data 
%--------------------------------------------------------------------------
n_datatypes  = length(datatypes_to_plot);
n_cond2plot  = length(conditions2plot);
con_idxs     = find(ismember(conditions,conditions2plot));
[~, trl_idx] = min(abs(subset_sizes_max - subset_size), [], 'omitnan');
subset_size  = subset_sizes_max(trl_idx);

% Define font sizes for plot elements
sgtitleFontSize   = 18; 
titleFontSize     = 18; 
axisLabelFontSize = 14; 
tickLabelFontSize = 12; 
legendFontSize    = 12; 
textBoxFontSize   = 14; 

cmap = distinguishable_colors(n_datatypes + 1); % + fitted curve

prop                                          = struct();
prop.marker.sorted_with_replacement           = 'x';
prop.marker.sorted_with_replacement_circshift = '*';
prop.marker.shuffled                          = '<';
prop.marker.shuffled_circshift                = '>';

% Global axis limits
%-------------------
all_data = cell(1,n_datatypes);
for fn_idx = 1:numel(datatypes_to_plot)
    field            = datatypes_to_plot{fn_idx};
    corrs_data       = [corr_distr_all.(field){sub_idx, con_idxs, :, trl_idx}];
    all_data{fn_idx} = corrs_data(:)';
end
y_min     = min([all_data{:}]);
y_max     = max([all_data{:}]);
ylim_min  = y_min - 0.1 * (y_max - y_min);
ylim_max  = y_max + 0.1 * (y_max - y_min);

snrs4plot = [results_fit.psyfunc_snrs{sub_idx, con_idxs ,:, trl_idx}]; 
xlim_min  = min(snrs4plot(:)); 
xlim_max  = max(snrs4plot(:)); 
clear snrs4plot

% Others
subject    = subjectnames{sub_idx};
snr_map    = find(sub_snr_indices(sub_idx, :));
n_snrs_sub = length(snr_map); 
snrs4sub   = snrs(sub_idx, snr_map);

figure('color', 'white', 'name', sprintf("Correlation Values with Fit (%s / trials: %d)", subject, subset_size), 'WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);

% Pre-allocate ax_handles array
ax_handles     = gobjects(n_cond, n_sens);
legend_handles = struct();

for con_idx2 = 1:n_cond2plot
    con_idx   = con_idxs(con_idx2);
    condition = conditions{con_idx};

    for sens_idx = 1:n_sens

        % Check if this tile should be skipped
        % condition: subset_size must be <= max trials available
        max_trials_available = max(vertcat(subset_sizes_all{sub_idx, con_idx, sens_idx, :}), [], 'all');

        if subset_size <= max_trials_available

            ax_handles(con_idx2, sens_idx)          = nexttile; 
            ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;
    
            %subset_size > max(n_trials_all(sub_idx, con_idx, sens_idx, :))
            
            hold on;
    
            % Plot data
            %----------
            for fn_idx = 1:numel(datatypes_to_plot)
                field       = datatypes_to_plot{fn_idx};
                displayName = strrep(field,'_','-');
    
                % Plot distributions
                corrs_data = corr_distr_all.(field){sub_idx, con_idx, sens_idx, trl_idx};
                corrs_data = corrs_data(:, snr_map);
                % Plot original values
                p_dist = scatter(snrs4sub, corrs_data, 10, cmap(fn_idx,:), 'Marker', prop.marker.(field), 'LineWidth', 1, 'MarkerFaceAlpha', 0.1, 'MarkerEdgeAlpha', 0.1);           
                p_mean = errorbar(snrs4sub, mean(corrs_data, 1, 'omitnan'), std(corrs_data, 1, 'omitnan'), 'LineWidth', 2, 'LineStyle', 'none', 'Color', cmap(fn_idx, :), 'Marker', prop.marker.(field), 'MarkerSize', 5);    
            
                % Capture handle for the legend only the first time we see this data type
                if ~isfield(legend_handles, field)
                    legend_handles.(field) = p_mean;
                    set(p_mean, 'DisplayName', displayName);
                end
            end % Loop over selected datatypes
    
            % Add Fit
            %--------
            is_bad_fit = ~is_good_fit(sub_idx, con_idx, sens_idx, trl_idx);
            % Fitted function
            snrs4plot  = results_fit.psyfunc_snrs{sub_idx, con_idx , sens_idx, trl_idx};
            corrs4plot = results_fit.psyfunc_snrs_corr{sub_idx, con_idx, sens_idx, trl_idx}';
            % Threshold
            srt_neuro4plot4plot      = results_fit.srt_neuro(sub_idx, con_idx, sens_idx, trl_idx);
            srt_neuro4plot4plot_corr = results_fit.srt_neuro_corr(sub_idx, con_idx, sens_idx, trl_idx);
    
            if ~is_bad_fit     
                p_fit       = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", '-', 'Color', cmap(n_datatypes + 1, :));
                p_srt_neuro = plot(srt_neuro4plot4plot, srt_neuro4plot4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color',  'k', 'Marker', 'o', 'MarkerSize', 5, 'MarkerFaceColor', cmap(n_datatypes + 1,:));
                if ~isfield(legend_handles, 'fit')
                    legend_handles.fit = p_fit;
                    set(p_fit, 'DisplayName', 'Psychometric Fit');
                end
                if ~isfield(legend_handles, 'srt_neuro')
                    legend_handles.srt_neuro = p_srt_neuro;
                    set(p_srt_neuro, 'DisplayName', 'SRT_{neuro}');
                end
    
            else
                p_fit       = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", '-', 'Color', [0.7 0.7 0.7]);
                p_srt_neuro = plot(srt_neuro4plot4plot, srt_neuro4plot4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color', [0.7 0.7 0.7], 'Marker', 'o', 'MarkerSize', 5, 'MarkerFaceColor', cmap(n_datatypes + 1,:));
                if ~isfield(legend_handles, 'bad fit')
                    legend_handles.('badfit') = p_fit;
                    set(p_fit , 'DisplayName', 'Bad Fit');
                end
                if ~isfield(legend_handles, 'srt_neuro')
                    legend_handles.srt_neuro = p_srt_neuro;
                    set(p_srt_neuro, 'DisplayName', 'SRT_{neuro}');
                end
                
            end
    
            xlim([xlim_min, xlim_max]); 
            ylim([ylim_min, ylim_max]); 
    
            if is_bad_fit % Add it only once
                current_rsquare = results_fit.rsquare(sub_idx, con_idx, sens_idx, trl_idx);
    
                ax_limits = axis; % Get [xmin xmax ymin ymax]
                x_pos     = ax_limits(1) + 0.05 * (ax_limits(2) - ax_limits(1)); % 5% from the left edge
                y_pos     = ax_limits(4) - 0.05 * (ax_limits(4) - ax_limits(3)); % 5% from the top edge
                text(x_pos, y_pos, sprintf('Bad Fit\n(R^2=%.2f)', current_rsquare), 'Color', 'red', 'FontSize', textBoxFontSize, 'FontWeight', 'bold', 'VerticalAlignment', 'top', 'BackgroundColor', 'w', 'EdgeColor', 'r');
            end
    
            if con_idx2==n_cond2plot
                xlabel('SNR / dB', 'FontSize', axisLabelFontSize);
            else
                xticklabels([]);
            end
    
            if sens_idx == 1
                if apply_abs
                    ylabel(sprintf("|r_{%s}|",corr_metric), 'FontSize', axisLabelFontSize)
                else
                    ylabel(sprintf("r_{%s}",corr_metric), 'FontSize', axisLabelFontSize)
                end
            else
                yticklabels([]);
            end
    
            hold off;
            box on;
            grid on;
            grid minor;
            if n_cond2plot==1
                axis square;
            end
    
            if con_idx2 == 1
                title(sensor_labels{sens_idx}, 'FontSize', titleFontSize)
            end
    
            % Add modified labels 
            %--------------------
            if sens_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                     'String', condition, ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'none', ...
                     'FontSize', textBoxFontSize);
            end

        else
            % Create the tile so the grid stays aligned, but hide it
            ax_handles(con_idx2, sens_idx) = nexttile;
            axis off; 
            % Optional: add a small text note in the empty space
            text(0.5, 0.5, sprintf('Skipping %s - %s: Not enough trials.\n', conditions{con_idx}, sensor_labels{sens_idx}), 'HorizontalAlignment', 'center');
        end

    end % Loop over sensors

end % Loop over conditions

sgtitle(sprintf("Correlation Values with Fit (%s / trials: %d)", subject, subset_size), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Extract handles from the struct into a cell array
fields = fieldnames(legend_handles);
handles_to_plot = {}; % Start as empty cell

for i = 1:length(fields)
    handle = legend_handles.(fields{i});
    if isgraphics(handle) 
        handles_to_plot{end+1} = handle; % Store in cell
    end
end

if ~isempty(handles_to_plot)
    % Use [handles_to_plot{:}] to "unwrap" the cells for the legend function
    lgd = legend(ax_handles(1, end), [handles_to_plot{:}], 'FontSize', legendFontSize);
    lgd.Layout.Tile = 'east'; % Recommended if using tiledlayout
end

%% Plot SRTneuro vs. SRTbeh
%--------------------------------------------------------------------------

% Select metrics for plotting
%----------------------------
% datatypes_to_plot = {'mean_std','median','rmse','good_fit'};
datatypes_to_plot = {'distribution','mean_std','median','rmse','good_fit'};

conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Plot data 
%--------------------------------------------------------------------------
n_datatypes = length(datatypes_to_plot);
n_cond2plot = length(conditions2plot);
con_idxs    = find(ismember(conditions,conditions2plot));

% Different color for each subject
cmap = distinguishable_colors(n_datatypes);

prop                    = struct();                                   
prop.marker.distr_good  = 'x';
prop.marker.distr_bad   = '*';
prop.linestyle.mean     = '-';
prop.linestyle.median   = '--';                    
prop.linestyle.rmse     = ':';      
prop.linestyle.good_fit = '-.';

% Define font sizes for plot elements
sgtitleFontSize     = 18; 
titleFontSize       = 18; 
axisLabelFontSize   = 14; 
tickLabelFontSize   = 12; 
legendFontSize      = 12; 
textBoxFontSize     = 14; 

% Global axis limits 
%-------------------
% only left axis

all_data = cell(1,n_datatypes);
for fn_idx = 1:numel(datatypes_to_plot)
    field            = datatypes_to_plot{fn_idx};
    switch field
        case 'distribution'
            data2add = srt_comparison.dist_diff(:, con_idxs, :, :);
        case 'mean_std'
            data2add = [srt_comparison.mean_diff(con_idxs, :, :) - srt_comparison.std_diff(con_idxs, :, :), srt_comparison.mean_diff(con_idxs, :, :) + srt_comparison.std_diff(con_idxs, :, :)];
        case {'mean', 'rmse'}
            data2add = srt_comparison.([field,'_diff'])(con_idxs, :, :);
    end
    all_data{fn_idx} = data2add(:)';
end
y_min    = min([all_data{:}]);
y_max    = max([all_data{:}]);
ylim_min = y_min - 0.1 * (y_max - y_min);
ylim_max = y_max + 0.1 * (y_max - y_min);
xlim_min = 0;
xlim_max = max(vertcat(subset_sizes_all{:, con_idxs, :, :}), [], 'all');
clear all_data

figure('color', 'white', 'name', 'Metrics: SRTneuro vs. SRTbeh','WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);

% Pre-allocate ax_handles array for the current figure
ax_handles  = gobjects(n_cond2plot, n_sens);
% Initialize structure to store one handle per datatype for the legend
legend_handles = struct();

for con_idx2 = 1:n_cond2plot
    con_idx   = con_idxs(con_idx2);
    condition = conditions{con_idx};

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold on;

        % Plot data
        %------------------------------------------------------------------
        n_trials         = max(n_trials_all(:, con_idx, sens_idx, :) ,[], 'all');
        subset_size2plot = subset_sizes_max(1:n_trials);

        for fn_idx = 1:n_datatypes
            field = datatypes_to_plot{fn_idx};
            h     = [];

            % Check if we need to switch to right axis
            if strcmp(field, 'good_fit')
                yyaxis right
                data2plot   = squeeze(srt_comparison.n_good(con_idx, sens_idx, :));
                h           = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1.5, ...
                              'LineStyle', prop.linestyle.good_fit, 'Color', cmap(fn_idx,:));
                displayName = 'Good Fit (N)';
                
                % Right Axis Formatting
                ylabel('N_{subjects} (good fits)', 'FontSize', axisLabelFontSize-2);
                ylim([0, n_subj+1]); % Scale to number of subjects
                ax_handles(con_idx2, sens_idx).YColor = cmap(fn_idx,:); % Match axis color to line

            else
                % Ensure we are on the left axis for standard metrics
                yyaxis left
                ax_handles(con_idx2, sens_idx).YAxis(1).Color = [0 0 0]; % Force Left Axis to BLACK

                switch field
                    case 'distribution'
                        % Good data
                        data2plot              = nan(size(srt_comparison.dist_diff));
                        data2plot(is_good_fit) = srt_comparison.dist_diff(is_good_fit);
                        data2plot              = squeeze(data2plot(:, con_idx, sens_idx, :));
                        h_good                 = scatter(subset_size2plot, data2plot(:, 1:n_trials), 10, [0.5, 0.5, 0.5], 'Marker', prop.marker.distr_good, 'LineWidth', 1, 'MarkerFaceAlpha', 0.8, 'MarkerEdgeAlpha', 0.8);  

                        % Bad data
                        data2plot               = nan(size(srt_comparison.dist_diff));
                        data2plot(~is_good_fit) = srt_comparison.dist_diff(~is_good_fit);
                        data2plot               = squeeze(data2plot(:, con_idx, sens_idx, :));
                        h_bad                   = scatter(subset_size2plot, data2plot(:, 1:n_trials), 10, [0.27, 0.51, 0.71], 'Marker', prop.marker.distr_bad, 'LineWidth', 1, 'MarkerFaceAlpha', 0.8, 'MarkerEdgeAlpha', 0.8);           

                        % Specialized Legend Logic for Distribution 
                        if ~isfield(legend_handles, 'distr_good')
                            legend_handles.distr_good = h_good(1);
                            set(h_good, 'DisplayName', 'Distribution (good)');
                        else
                            set(h_good, 'HandleVisibility', 'off');
                        end
                        
                        if ~isfield(legend_handles, 'distr_bad')
                            legend_handles.distr_bad = h_bad(1);
                            set(h_bad, 'DisplayName', 'Distribution (bad)');
                        else
                            set(h_bad, 'HandleVisibility', 'off');
                        end
                        h = []; % Clear h so the generic legend logic at the bottom is skipped

                    case 'mean_std'
                        data2plot   = squeeze(srt_comparison.mean_diff(con_idx, sens_idx, :));
                        h           = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1, "LineStyle", prop.linestyle.mean, 'Color', cmap(fn_idx,:));
                        displayName = 'Mean ± STD';
                        data2plot   = [squeeze(srt_comparison.mean_diff(con_idx, sens_idx, :) - srt_comparison.std_diff(con_idx, sens_idx, :))'; ...
                                      squeeze(srt_comparison.mean_diff(con_idx, sens_idx, :) + srt_comparison.std_diff(con_idx, sens_idx, :))'];
    
                        fill([subset_size2plot, fliplr(subset_size2plot)], [data2plot(2,1:n_trials), fliplr(data2plot(1,1:n_trials))], [0.7, 0.7, 0.7], 'EdgeColor', cmap(fn_idx,:), 'LineStyle', ':', 'FaceAlpha', 0.2, 'HandleVisibility', 'off');     
                    case 'median'
                        data2plot   = squeeze(srt_comparison.median_diff(con_idx, sens_idx, :));
                        h           = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1, "LineStyle", prop.linestyle.median, 'Color', cmap(fn_idx,:));
                        displayName = 'Median';
                    case 'rmse'
                        data2plot   = squeeze(srt_comparison.rmse_diff(con_idx, sens_idx, :));
                        h           = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1, "LineStyle", prop.linestyle.median, 'Color', cmap(fn_idx,:));
                        displayName = 'RMSE';
                end
            end % left / right axis
            clear data2plot

            % Capture handle for the legend only if it hasn't been captured yet
            if ~isempty(h) && ~isfield(legend_handles, field)
                legend_handles.(field) = h;
                set(h, 'DisplayName', displayName);
            else
                % If we already have a handle for this field, don't put this one in the legend
                set(h, 'HandleVisibility', 'off');
            end
        end % Loop over selected datatypes

        % General Subplot Formatting
        hold off;
        box on;
        grid on;
        grid minor;
        yyaxis left
        if n_cond2plot == 1
            axis square;
        end
        % Set the same y-axis limits for every subplot
        xlim([xlim_min, xlim_max]); 
        ylim([ylim_min, ylim_max]);
    
        ylabel('SRT_{neuro}-SRT_{beh} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize-2);
        % if sens_idx == 1
        %     ylabel('SRT_{neuro}-SRT_{beh} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize-2);
        % else
        %     yticklabels([]);
        % end
    
        if con_idx2 == n_cond2plot
            xlabel('Number of concatenated trials', 'FontSize', axisLabelFontSize);
        else
            xticklabels([]);
        end

        % Clean up right labels if not first/last to avoid clutter
        yyaxis right
        if sens_idx ~= n_sens
             yticklabels([]);
             ylabel('');
        end
    
        if con_idx2 == 1
            title(sensor, 'FontSize', titleFontSize)
        end
    
        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', textBoxFontSize)
        end

    end % sensors
end % conditions
linkaxes(ax_handles(:), 'x');

sgtitle('Metrics: SRTneuro vs. SRTbeh', 'FontWeight', 'normal', 'Interpreter', 'none', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Legend Assembly
%----------------
% Convert struct of handles to a cell array, then to a graphics array
final_handles_cell = struct2cell(legend_handles);
final_handles      = [final_handles_cell{:}];

% Final check to ensure handles are still valid (not deleted)
final_handles = final_handles(isgraphics(final_handles));

if ~isempty(final_handles)
    lgd = legend(final_handles, 'Orientation', 'vertical', ...
        'FontSize', legendFontSize, 'Interpreter', 'none');
    lgd.Layout.Tile = 'east';
else
    warning('No valid handles found for legend.');
end

% Plot correlation values
%--------------------------------------------------------------------------

% Global axis limits 
%-------------------
all_data = srt_comparison.r_diff(con_idxs, :, :);
y_min    = min(all_data(:));
y_max    = max(all_data(:));
ylim_min = y_min - 0.1 * (y_max - y_min);
ylim_max = y_max + 0.1 * (y_max - y_min);
xlim_min = 0;
xlim_max = max(vertcat(subset_sizes_all{:, con_idxs, :, :}), [], 'all');
clear all_data

figure('color', 'white', 'name', 'Correlation: SRTneuro vs. SRTbeh','WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);

% Pre-allocate ax_handles array for the current figure
ax_handles  = gobjects(n_cond2plot, n_sens);
% Initialize structure to store one handle per datatype for the legend
legend_handles = struct();

for con_idx2 = 1:n_cond2plot
    con_idx   = con_idxs(con_idx2);
    condition = conditions{con_idx};

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold on;

        % Plot data
        %------------------------------------------------------------------
        n_trials         = max(n_trials_all(:, con_idx, sens_idx, :) ,[], 'all');
        subset_size2plot = subset_sizes_max(1:n_trials);

        % Plot number of good fits
        %-------------------------
        yyaxis right
        data2plot   = squeeze(srt_comparison.n_good(con_idx, sens_idx, :));
        h_good      = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1.5, ...
                      'LineStyle', prop.linestyle.good_fit, 'Color', 'r');
        
        % Right Axis Formatting
        ylabel('N_{subjects} (good fits)', 'FontSize', axisLabelFontSize-2);
        ylim([0, n_subj+1]); % Scale to number of subjects
        ax_handles(con_idx2, sens_idx).YColor = 'r'; % Match axis color to line

        % Plot correlation values and significance
        %-----------------------------------------
        yyaxis left
        ax_handles(con_idx2, sens_idx).YAxis(1).Color = 'k'; 

        data2plot   = squeeze(srt_comparison.r_diff(con_idx, sens_idx, :));
        h_corr      = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 1, 'LineStyle', '-', 'Color', 'k', 'Marker', 'x', 'MarkerSize', 4);

        % Prepare Significance Mask 
        %--------------------------
        % sig_mask = squeeze(srt_comparison.p_diff(con_idx, sens_idx, :));
        sig_mask = squeeze(srt_comparison.p_diff_corrected(con_idx, sens_idx, :)); % p-values FDR corrected
        sig_mask = sig_mask < 0.05;
        
        h_sig = []; % Initialize as empty
        if any(sig_mask)
            % We place the bar at the bottom 2% of the current Y-range
            y_sig_pos           = ylim_min + 0.02 * (ylim_max - ylim_min);
            data2plot           = nan(size(sig_mask));
            data2plot(sig_mask) = y_sig_pos;
            % Plot
            h_sig = plot(subset_size2plot, data2plot(1:n_trials), 'LineWidth', 3, 'Color', [0, 0, 1], 'LineStyle', '-', 'Marker', '.', 'MarkerSize', 10);
        end

        clear sig_mask data2plot
             
        % Legend Logic for both handles 
        %------------------------------
        % Handle Pearson Correlation
        if ~isfield(legend_handles, 'r_pearson')
            legend_handles.r_pearson = h_corr;
            set(h_corr, 'DisplayName', 'r_{Pearson}');
        else
            set(h_corr, 'HandleVisibility', 'off');
        end
        
        % Handle Good Fit
        if ~isfield(legend_handles, 'good_fit')
            legend_handles.good_fit = h_good;
            set(h_good, 'DisplayName', 'Good Fit (N)');
        else
            set(h_good, 'HandleVisibility', 'off');
        end

        if ~isempty(h_sig)
            if ~isfield(legend_handles, 'p_val')
                legend_handles.p_val = h_sig;
                set(h_sig, 'DisplayName', 'p < 0.05');
            else
                set(h_sig, 'HandleVisibility', 'off');
            end
        end
     
        % General Subplot Formatting
        hold off;
        box on;
        grid on;
        grid minor;
        yyaxis left
        if n_cond2plot == 1
            axis square;
        end
        % Set the same y-axis limits for every subplot
        xlim([xlim_min, xlim_max]); 
        ylim([ylim_min, ylim_max]);
    
        ylabel('r_{pearson}', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize-2);
        % if sens_idx == 1
        %     ylabel('r_{pearson}', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize-2);
        % else
        %     yticklabels([]);
        % end
    
        if con_idx2 == n_cond2plot
            xlabel('Number of concatenated trials', 'FontSize', axisLabelFontSize);
        else
            xticklabels([]);
        end

        % Clean up right labels if not first/last to avoid clutter
        yyaxis right
        if sens_idx ~= n_sens
             yticklabels([]);
             ylabel('');
        end
    
        if con_idx2 == 1
            title(sensor, 'FontSize', titleFontSize)
        end
    
        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.15, 0.5], ... % X, Y position relative to the axes
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', textBoxFontSize)
        end

    end % sensors
end % conditions
linkaxes(ax_handles(:), 'x');

sgtitle('Correlation: SRTneuro vs. SRTbeh', 'FontWeight', 'normal', 'Interpreter', 'none', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Legend Assembly
%----------------
% Convert struct of handles to a cell array, then to a graphics array
final_handles_cell = struct2cell(legend_handles);
final_handles      = [final_handles_cell{:}];

% Final check to ensure handles are still valid (not deleted)
final_handles = final_handles(isgraphics(final_handles));

if ~isempty(final_handles)
    lgd = legend(final_handles, 'Orientation', 'vertical', ...
        'FontSize', legendFontSize, 'Interpreter', 'tex');
    lgd.Layout.Tile = 'east';
else
    warning('No valid handles found for legend.');
end

%% Additional functions
%--------------------------------------------------------------------------

function [fitObj, gof, rsq_store, threshold_store] = fit_psychometric_function(snrs_in, corrs_in, guess_rate, guess_rate_type, n_fits, n_best)
%--------------------------------------------------------------------------
% Till Habersetzer, 21.01.2025 
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% fit_psychometric_function - Robust Neural SRT Estimation
%
% DESCRIPTION:
%   Fits a 4-parameter logistic sigmoid to Signal-to-Noise Ratio (SNR) vs. 
%   EEG reconstruction accuracy (correlation) data to estimate SRT_neuro. 
%
%   Following Borges et al. (2025), the function performs n_fits with 
%   random initializations, averages the n_best models, and returns
%   the resulting fit object and goodness-of-fit statistics.
%
% MATHEMATICAL MODEL (Borges et al., 2025):
%   f(x) = g + (p - g) / (1 + exp(4 * s * (m - x) / (p - g)))
%
%   Parameters:
%       x : SNR level (dB)
%       g : Lower asymptote (Noise floor / Guess rate)
%       p : Upper asymptote 
%       m : Midpoint / Threshold (SRT_neuro)
%       s : Slope (Steepness of the curve)
%
% INPUTS:
%   snrs_in         : [N x 1] Vector of SNR levels presented (x-axis)
%   corrs_in        : [N x 1] Vector of correlations (y-axis)
%   guess_rate      : [1 x 3] Vector [2.5%, median, 97.5%] of the noise floor 
%   guess_rate_type : 'fixed' (uses median) or 'fitted' (uses interval bounds)
%   n_fits          : Total number of iterations (Default: 1) 
%   n_best          : Number of top fits to average (Default: 1)
%
% OUTPUTS:
%   fitObj          : cfit object containing the averaged coefficients
%   gof             : Struct with GoF stats (SSE, R-squared, RMSE) for the averaged model
%   rsq_store       : [n_fits x 1] Vector of R-squared values for all iterations
%   threshold_store : [n_fits x 1] Vector containing the estimated midpoint (m) 
%                     for every iteration.
%             
%--------------------------------------------------------------------------

% Set default to 1 fit if not specified 
if nargin < 5
    n_fits = 1; 
end 
if nargin < 6
    n_best = 1;
end 

% Logic check: n_best must be <= n_fits
if n_fits == 1
    n_best = 1;
elseif n_best > n_fits
    warning('n_best cannot be greater than n_fits. Setting n_best = n_fits.');
    n_best = n_fits;
end

% Data preparation
x_data = snrs_in(:);
y_data = corrs_in(:);

% Check dimensionality
if length(x_data) ~= length(y_data)
    error('Dimension Mismatch: x_data has length %d, but y_data has length %d. They must match!', ...
          length(x_data), length(y_data));
end

% Fit that data
%--------------------------------------------------------------------------
% Define the equation string using the following parameterization
psychometric_eq = 'g + (p - g) / (1 + exp(4 * s * (m - x) / (p - g)))';

% Determine bounds for peak (p) and floor (g) 
p_max = max(corrs_in, [], 'all') * 1.1;
if p_max <= 0
    warning('Max correlation value is <= 0. Using absolute buffer.');
    p_max = abs(p_max) + 0.1; 
end
p_min  = max(guess_rate(2), min(corrs_in)); % Peak must be at least the floor
p_bnds = [p_min, p_max];

% Bounds for fitted threshold
m_bnds = [-40, 10];

% Initialize starting point for threshold around measured behavioral mean threshold +-10 dB
m_base_start = -9.8;
if n_fits > 1
    m_startinterval = m_base_start + [-10,10]; 
    m_startpoints   = m_startinterval(1) + diff(m_startinterval) * rand(n_fits, 1);
else
    m_startpoints = m_base_start;
end

% Fit configuration
if strcmp(guess_rate_type, 'fixed')
    % g is treated as a constant 'problem' parameter
    fitType    = fittype(psychometric_eq, 'independent', 'x', 'problem', 'g', 'coefficients', {'p', 'm', 's'});
    num_coeffs = 3;
    lower_bnds = [p_bnds(1), m_bnds(1), 0]; 
    upper_bnds = [p_bnds(2), m_bnds(2), Inf];
    g_fixed    = guess_rate(2);
    thres_idx  = 2;
else

    fitType    = fittype(psychometric_eq, 'independent', 'x', 'coefficients', {'g', 'p', 'm', 's'});
    num_coeffs = 4;
    g_bnds     = guess_rate([1,3]);
    lower_bnds = [g_bnds(1), p_bnds(1), m_bnds(1), 0];
    upper_bnds = [g_bnds(2), p_bnds(2), m_bnds(2), Inf];
    thres_idx  = 3;

end

% Pre-allocate storage
%---------------------
coeff_store = zeros(n_fits, num_coeffs); 
rsq_store   = zeros(n_fits, 1);

for fit_idx = 1:n_fits
    if strcmp(guess_rate_type, 'fixed')
        start_vals = [p_max, m_startpoints(fit_idx), 0];
    else
        start_vals = [guess_rate(2), p_max, m_startpoints(fit_idx), 0];
    end

    fitOptions            = fitoptions(fitType);
    fitOptions.Lower      = lower_bnds;
    fitOptions.Upper      = upper_bnds;
    fitOptions.StartPoint = start_vals;
    fitOptions.Display    = 'notify'; % displays output only if the fit does not converge
    
    if strcmp(guess_rate_type, 'fixed')
        [tempFit, tempGof] = fit(x_data, y_data, fitType, fitOptions, 'problem', g_fixed);
    else
        [tempFit, tempGof] = fit(x_data, y_data, fitType, fitOptions);
    end
    coeff_store(fit_idx, :) = coeffvalues(tempFit);
    rsq_store(fit_idx)      = tempGof.rsquare;

end

% Save estimated thresholds
threshold_store = coeff_store(:, thres_idx);

% fprintf('Finished all %d fitting iterations.\n', n_fits);

% Averaging and Final Output
%--------------------------------------------------------------------------
if n_fits == 1

    fitObj = tempFit;
    gof    = tempGof;

else
    % Process the top n_best fits to find final parameters 
    %-----------------------------------------------------
    [~, sorted_idx] = sort(rsq_store, 'descend');
    final_coeffs    = mean(coeff_store(sorted_idx(1:n_best), :), 1); 
    
    % Build final cfit object using averaged coefficients
    if strcmp(guess_rate_type, 'fixed')
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), final_coeffs(3), guess_rate(2));
    else
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), final_coeffs(3), final_coeffs(4));
    end

    % Final GoF stats for the averaged model
    y_pred      = fitObj(x_data);
    residuals   = y_data - y_pred;
    sse       = sum(residuals.^2);
    sst       = sum((y_data - mean(y_data)).^2);
    
    % Compute actual GoF stats for the final averaged model against raw data
    %-----------------------------------------------------------------------
    gof            = struct();
    gof.sse        = sse;
    gof.rsquare    = 1 - (sse / sst);
    gof.rmse       = sqrt(mean(residuals.^2));
    gof.adjrsquare = 1 - ((sse/(length(y_data)-length(final_coeffs))) / (sst/(length(y_data)-1)));
end

end

%--------------------------------------------------------------------------

function n_updateProgress(total_val)
    % persistent variables stay in memory between function calls
    persistent internal_count
    if isempty(internal_count)
        internal_count = 0;
    end
    
    internal_count = internal_count + 1;
    
    % Update the console every 10 iterations to prevent slowing down the loop
    if mod(internal_count, 10) == 0 || internal_count == total_val
        fprintf('Progress: %.2f%% (%d of %d fits completed)\n', ...
            (internal_count/total_val)*100, internal_count, total_val);
    end
end

%--------------------------------------------------------------------------

function stats_corrected = apply_fdr_on_subset(p_values_full, keep_mask, dim_idx)
%--------------------------------------------------------------------------
% Till Habersetzer, 11.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   Applies FDR correction (Benjamini-Hochberg) to a specific subset of 
%   data while preserving the original matrix structure. It handles 
%   arbitrary dimensions dynamically.
%
%   Key Steps:
%   1.  Creates a dynamic indexer to handle arbitrary dimensions.
%   2.  Extracts the subset of data defined by the mask.
%   3.  Applies FDR correction (mafdr) to valid (non-NaN) values.
%   4.  Reinserts corrected values into the full matrix structure.
%
%   Syntax:
%   stats_corrected = apply_fdr_on_subset(p_values_full, keep_mask, dim_idx)
%
%   Inputs:
%   p_values_full (matrix): Original matrix containing p-values (and NaNs).
%   keep_mask (logical):    Vector indicating indices to keep along 'dim_idx'.
%   dim_idx (scalar):       Dimension number where 'keep_mask' applies.
%
%   Dependencies:
%   Requires Bioinformatics Toolbox (for 'mafdr').
%--------------------------------------------------------------------------

% Create a dynamic indexer to handle arbitrary dimensions.
% This is equivalent to writing (:, mask, :, :) but works for any dimension.
% Create a cell array of colons {':', ':', ...}
indexer = repmat({':'}, 1, ndims(p_values_full));

% Replace the specific dimension with logical mask
indexer{dim_idx} = keep_mask;

% Extract the subset of data based on the mask
p_subset = p_values_full(indexer{:});

% Flatten the subset to a vector for processing
p_flat = p_subset(:);

% Identify non-NaN values (valid statistics)
stat_idx = ~isnan(p_flat);

% Extract only valid p-values to prevent FDR from counting NaNs as tests
p_valid = p_flat(stat_idx);

% Perform FDR Correction (Benjamini-Hochberg)
if ~isempty(p_valid)

    if exist('mafdr', 'file')
        % Note: 'BHFDR' parameter ensures Benjamini-Hochberg procedure
        adj_p_valid = mafdr(p_valid, 'BHFDR', true);
        
        % Place corrected values back into the flat vector
        p_flat(stat_idx) = adj_p_valid;
        fprintf('FDR applied.\n');
    else
        warning('Bioinformatics Toolbox not found: ''mafdr'' function missing. FDR correction skipped.');
    end
end

% Reshape the corrected flat data back to the subset shape
p_subset_corrected = reshape(p_flat, size(p_subset));

% Initialize the output matrix 
stats_corrected = p_values_full;

% Insert the corrected subset back into the FULL matrix structure
stats_corrected(indexer{:}) = p_subset_corrected;

end