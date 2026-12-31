%--------------------------------------------------------------------------
% Till Habersetzer, 13.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% SCRIPT DESCRIPTION
%--------------------------------------------------------------------------
% This script performs a comprehensive analysis and visualization of 
% pre-computed decoder prediction data. It evaluates neural tracking of 
% speech across various signal-to-noise ratios (SNRs).
%
% The main workflow is as follows:
%   1.  **Load Data:** Imports prediction correlation values (e.g., 'sorted', 
%       'shuffled', 'sorted_orig'), SNRs, and intelligibility scores for 
%       multiple subjects, conditions, and sensor types (MEG, EEG, ear-EEG).
%   2.  **Preprocessing & Transformation:** Applies optional absolute value 
%       and Fisher Z-transformations to correlation coefficients. Aligns 
%       subject-specific SNRs to a global grid and computes descriptive 
%       statistics (Mean, SD, SEM, and Percentiles).
%   3.  **Statistical Inference:** %       
%       a) Performs subject-level and group-level contrast analysis (SNR 
%          levels vs. noise floor) using permutation tests or Welch t-tests.
%       b) Calculates effect sizes (Cohen’s $d$ and Hedges’ $g_{av}$).
%       c) Applies multiple comparison corrections (FDR, Bonferroni-Holm).
%   4.  **Psychometric Fitting:** Fits 4-parameter logistic functions to 
%       correlation-vs-SNR data to extract the neural speech reception 
%       threshold (SRTneuro) at 50% intelligibility.
%   5.  **Sensor Comparison:** Computes cross-modal consistency using 
%       Spearman correlations, Linear Regression (slopes/intercepts), 
%       and Intraclass Correlation Coefficients (ICC C-1).
%
% FIGURES GENERATED
%--------------------------------------------------------------------------
% The script generates a suite of multi-panel figures for result reporting:
%
%   1.  **Evaluation Metrics:** 2x3 layout of heatmaps and bar plots 
%       showing main effects and interactions for metrics like 
%       'weighted_monotonicity_corr' and Goodness-of-Fit.
%
%   2.  **Neural Tracking Curves:** Scatter plots and box plots of 
%       Correlation vs. SNR and Intelligibility, including grand averages 
%       and significance markers relative to the noise floor.
%
%   3.  **Contrast Heatmaps:** Tiled matrices showing effect sizes 
%       (Hedges’ $g_{av}$) for pairwise SNR comparisons, masked by 
%       multiple-comparison corrected p-values.
%
%   4.  **Cross-Sensor Association:** Scatter plots comparing reconstruction 
%       accuracies between sensors (e.g., MEG vs. EEG) with linear fits 
%       and ICC values.
%
%   5.  **Individual Psychometric Fits:** Detailed views per subject 
%       overlaying raw data, bootstrapped distributions, and the fitted 
%       logistic curve with its tangent.
%
%   6.  **Global Fit Overview:** Tiled plots for all subjects/conditions 
%       categorizing fits as "Good" or "Bad" based on $R^2$ and monotonicity.
%
%   7.  **Threshold Stability:** Visualization of fit iterations and 
%       standard deviations to evaluate the robustness of the SRT estimation.
%
%   8.  **SRT vs. SRTneuro Validation:** %       
%       - Scatter plots of behavioral SRT vs. SRTneuro
%       - Histograms of $|SRTbeh - SRTneuro|$ differences to quantify bias and 
%         agreement (RMSE).
%--------------------------------------------------------------------------

close all
clearvars
clc 

% Import main settings
%---------------------
settings_decoding

% Display ICA Configuration Feedback
%--------------------------------------------------------------------------
if isfield(settings, 'use_ica') && settings.use_ica
    fprintf('-> CONFIGURATION: ICA is ON (Suffix ''_ica-on'' applied to filenames).\n\n');
else
    fprintf('-> CONFIGURATION: ICA is OFF.\n\n');
end

%% Main settings 
%--------------------------------------------------------------------------

% Subjects 
% subjects = [2:18,20]; % remove 0 (pilot) 1,19: hearing loss
subjects = 0:20; % all
n_subj   = length(subjects);

% Conditions
conditions = {'ses-01','ses-02','ses-pooled'}; % ses-01, ses-02, ses-03 -> ses-pooled
n_cond     = length(conditions);

% Select sensors - write into settings
sensors4analysis = settings.analysis.sensors;
% sensors4analysis = {'biochannels','eeg'};
n_sens           = length(sensors4analysis);

% Analysis parameters
% bpfreq           = [0.5,8];
% decoder_intgrwin = [0,75];
% bpfreq           = [0.5,30];
% decoder_intgrwin = [0,250];
bpfreq           = [0.5,4];
decoder_intgrwin = [0,400];

corr_metric = settings.decoding.decoder.corr_metric; % accuracy metric

% Select conditions for mutiple comparison correction of p-values
mcp_method = 'fdr';
% mcp_method = 'bonferroni';
% mcp_method = 'bonferroni-holm';

mcp_scope = 'per-condition';
% mcp_scope = 'all';

% Other settings
%--------------------------------------------------------------------------

% Take absolute value of correlation
% apply_abs = true;
apply_abs  = false;
n_snrs_max = 6;

% Apply atanh transformation for statistics
apply_fisher_z = true;  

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
% Import computed correlation values 
% Import snrs and intelligibilities to check consistency

fprintf('--- Loading all data ---\n');

% Determine the transformation functions once
if apply_abs
    abs_func = @abs;
    fprintf('Polarity: Applying Absolute Value transformation.\n');
else
    abs_func = @(x) x; % Identity
end

% Define the Fisher Z Function and its Inverse
if apply_fisher_z
    % Clips to 0.999 to avoid Inf at atanh(1)
    fisher_z_func     = @apply_fisher_z_transform;
    inv_fisher_z_func = @apply_inverse_fisher_z_transform;
    fprintf('Statistics: Applying Fisher Z-transform (atanh).\n');
else
    fisher_z_func     = @(x) x; % Identity
    inv_fisher_z_func = @(x) x; % Identity
end

% Use structs for clean organization
prediction_data = struct();
data_fields_all = {'sorted', 'sorted_circshift', 'sorted_orig', 'shuffled_circshift'}; 

% Pre-allocate cell arrays within the struct
for fn_idx = 1:numel(data_fields_all)
    prediction_data.(data_fields_all{fn_idx}) = cell(n_subj, n_cond, n_sens);
end

% Pre-allocate standard numeric arrays
snrs_all                      = nan(n_subj, n_cond, n_sens, n_snrs_max); 
intelligibilities_all         = nan(n_subj, n_cond, n_sens, n_snrs_max); 
intelligibilities_adapted_all = nan(n_subj, n_cond, n_sens, n_snrs_max); 
n_trials_all                  = nan(n_subj, n_cond, n_sens, n_snrs_max);
subjectnames                  = cell(1, n_subj);

% Clean speech correlation values
corr_clean_speech = nan(n_subj, n_cond, n_sens);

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
            fname = sprintf(settings.fnames.prediction_decoder, subject, condition, sensor, ...
                            settings.helper.formatFreqBand(bpfreq), ...
                            settings.helper.formatIntgrWin(decoder_intgrwin), 'concat_sentences');

            data_struct = load(fullfile(settings.path2decoding_testing(subject), fname)); 
            data        = data_struct.results;

            % Store SNRs and Intelligibilities 
            %---------------------------------
            n_snrs_sub                                                      = length(data.stats_olsa.snrs);
            snrs_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub)              = data.stats_olsa.snrs;
            intelligibilities_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub) = data.stats_olsa.intelligibilities;
            n_trials_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub)          = data.stats_olsa.n_trials_per_snr;
            
            % Adapt intelligibilities
            intellis                 = data.stats_olsa.intelligibilities;
            intellis(intellis <= 5)  = 0;
            intellis(intellis >= 95) = 100;
            intelligibilities_adapted_all(sub_idx, con_idx, sens_idx, 1:n_snrs_sub) = intellis;
            
            % Store Prediction Data 
            %----------------------
            for fn_idx = 1:numel(data_fields_all)
                field = data_fields_all{fn_idx};
                switch field
                    case {'sorted','shuffled','shuffled_circshift','mean_sentence'}
                    	prediction_data.(field){sub_idx, con_idx, sens_idx} = fisher_z_func(abs_func(data.stats_olsa.(field).r));
                    case {'sorted_circshift', 'mean_sentence_circshift'}
                        prediction_data.(field){sub_idx, con_idx, sens_idx} = fisher_z_func(abs_func(data.stats_olsa.(strrep(field, '_circshift', '')).r_circshift));
                    case {'sorted_orig','mean_sentence_orig'}
                        prediction_data.(field){sub_idx, con_idx, sens_idx} = fisher_z_func(abs_func(data.stats_olsa.(strrep(field, '_orig', '')).r_orig));
                    otherwise
                        error('Unexpected fieldname (%s)!',field)
                end
            end
            clear data_struct data intellis n_snrs_sub

            % Import trained model for clean speech reference values
            %--------------------------------------------------------------
            % Skip for now
            % fname = sprintf(settings.fnames.training_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin));
            % data  = importdata(fullfile(settings.path2decoding_training(subject),fname));  
            % 
            % clean_speech_vals                             = fisher_z_func(abs_func(data.stats_test.sorted.r));
            % corr_clean_speech(sub_idx, con_idx, sens_idx) = inv_fisher_z_func(mean(clean_speech_vals, 'all', 'omitnan'));
            % clear clean_speech_vals

            fprintf('%s / %s / %s loaded.\n', subject, condition, sensor);
        end % Loop over sensors
    end % Loop over conditions
end % Loop over subjects
fprintf('--- Data loading complete. ---\n\n');

%% Preprocessing and Statistical Computation
%--------------------------------------------------------------------------
% - SNR Mapping: Aligns subject-specific SNR/Intelligibility levels to a global grid
% - Descriptive Stats: Computes Mean, SEM, and Percentiles (2.5%–97.5%) across distributions.
% - Correlation: Calculates Spearman's Rho for neural data vs. SNR and Intelligibility.
% - Inference: Applies FDR correction to p-values across sensors and conditions.
fprintf('--- Preprocessing and computing statistics ---\n');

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
% Mean, Standard Deviation, Percentiles for sampled distributions
prctiles = [2.5, 25, 50, 75, 97.5]; % hard-coded

% Pre-allocate results in a clean struct
corr_vals = struct();
for fn_idx = 1:numel(data_fields_all) 
    field = data_fields_all{fn_idx};
    switch field
        case {'sorted_orig','mean_sentence_orig'}
            corr_vals.(field).mean = nan(n_subj, n_cond, n_sens, n_snrs_max);
        otherwise
            corr_vals.(field).distr    = cell(n_subj, n_cond, n_sens);
            corr_vals.(field).mean     = nan(n_subj, n_cond, n_sens, n_snrs_max);
            corr_vals.(field).std      = nan(n_subj, n_cond, n_sens, n_snrs_max);
            corr_vals.(field).prctile  = nan(n_subj, n_cond, n_sens, n_snrs_max, length(prctiles));
            corr_vals.(field).sem      = nan(n_subj, n_cond, n_sens, n_snrs_max);
            corr_vals.(field).n_perms  = nan(n_subj, n_cond, n_sens, n_snrs_max);
    end
end % fields

% Main Computation Loop 
for sub_idx = 1:n_subj
    snr_map    = sub_snr_indices(sub_idx, :); % Get the logical indices for this subject
    n_snrs_sub = sum(snr_map); % Number of SNRs for this subject
    
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens

            % Process permutation data 
            %-------------------------
            for fn_idx = 1:numel(data_fields_all)
                field = data_fields_all{fn_idx};
                
                switch field
                    case {'sorted_orig','mean_sentence_orig'}

                        corr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_map) = prediction_data.(field){sub_idx, con_idx, sens_idx};
                    
                    otherwise

                        % Get the (n_snrs x n_perms) matrix for this sub/cond/sens
                        corr_matrix = prediction_data.(field){sub_idx, con_idx, sens_idx};

                        % Store distrbution
                        corr_vals.(field).distr{sub_idx, con_idx, sens_idx}             = nan(size(corr_matrix, 2), n_snrs_max);
                        corr_vals.(field).distr{sub_idx, con_idx, sens_idx}(:, snr_map) = corr_matrix';
                      
                        % Calculate stats (vectorized calculation) for all SNRs at once along dimension 2
                        means_vec    = mean(corr_matrix, 2, 'omitnan');
                        stds_vec     = std(corr_matrix, 0, 2, 'omitnan');
                        prctiles_mat = prctile(corr_matrix, prctiles, 2);
                        % SEM
                        n_perms_vec  = sum(~isnan(corr_matrix), 2);
                        sem_vec      = stds_vec ./ sqrt(n_perms_vec);

                        % Place the results directly into the correct SNR slots
                        corr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_map)       = means_vec;
                        corr_vals.(field).std(sub_idx, con_idx, sens_idx, snr_map)        = stds_vec;
                        corr_vals.(field).prctile(sub_idx, con_idx, sens_idx, snr_map, :) = prctiles_mat;
                        corr_vals.(field).sem(sub_idx, con_idx, sens_idx, snr_map)        = sem_vec; 
                        corr_vals.(field).n_perms(sub_idx, con_idx, sens_idx, snr_map)    = n_perms_vec; 
                        clear corr_matrix means_vec stds_vec prctiles_mat
                       
                end % switch
            end % fields
        end % sensors
    end % conditions
end % subjects

% Add grand averages
%--------------------------------------------------------------------------

for fn_idx = 1:numel(data_fields_all)
    field          = data_fields_all{fn_idx};
    corr_vals_mean = corr_vals.(field).mean;

    corr_vals.(field).gavg     = squeeze(mean(corr_vals_mean, 1, 'omitnan'));
    n_subj_mat                 = squeeze(sum(~isnan(corr_vals.(field).mean), 1, 'omitnan'));
    corr_vals.(field).gavg_sem = squeeze(std(corr_vals_mean, 0, 1, 'omitnan'))./sqrt(n_subj_mat);
    clear corr_vals_mean n_subj_mat
end % fields

fprintf('Averages, metrics and grandaverages computed for all conditions.\n');
% clear prediction_data

% Add correlation and p values for neural tracking figure
%--------------------------------------------------------------------------
snrs_data    = snrs(:); 
intells_data = intelligibilities_adapted(:);

stats_conditions = struct();
for fn_idx = 1:numel(data_fields_all) 
    field                              = data_fields_all{fn_idx};
    stats_conditions.(field).snrs.p    = nan(n_cond, n_sens);
    stats_conditions.(field).snrs.r    = nan(n_cond, n_sens); 
    stats_conditions.(field).intells.p = nan(n_cond, n_sens);
    stats_conditions.(field).intells.r = nan(n_cond, n_sens);

    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens

            corrs_data = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :)); 
            corrs_data = inv_fisher_z_func(corrs_data(:));
            valid_idx  = ~isnan(corrs_data) & ~isnan(snrs_data) & ~isnan(intells_data);

            % Correlation with SNR
            [r_spearman, p_spearman] = corr(snrs_data(valid_idx), corrs_data(valid_idx), 'Type', 'Spearman'); 

            stats_conditions.(field).snrs.p(con_idx, sens_idx) = p_spearman;
            stats_conditions.(field).snrs.r(con_idx, sens_idx) = r_spearman;

            % Correlation with Intelligibility
            [r_spearman,p_spearman] = corr(intells_data(valid_idx), corrs_data(valid_idx), 'Type', 'Spearman'); 

            stats_conditions.(field).intells.p(con_idx, sens_idx) = p_spearman;
            stats_conditions.(field).intells.r(con_idx, sens_idx) = r_spearman;

        end % sensors
    end % conditions

    % Apply multiple comparisons correction
    %--------------------------------------
    dim_idx                                     = 1; % position of conditions argument
    [stats_corrected, n_corrected]              = apply_multiple_comparison_correction(stats_conditions.(field).snrs.p, mcp_method, mcp_scope, dim_idx);
    stats_conditions.(field).snrs.p_adj         = stats_corrected;
    stats_conditions.(field).snrs.p_adj_n_tests = n_corrected;

    dim_idx                                        = 1; % position of conditions argument
    [stats_corrected, n_corrected]                 = apply_multiple_comparison_correction(stats_conditions.(field).intells.p, mcp_method, mcp_scope, dim_idx);
    stats_conditions.(field).intells.p_adj         = stats_corrected;
    stats_conditions.(field).intells.p_adj_n_tests = n_corrected;

end
clear corrs_data snrs_data intells_data r_spearman p_spearman stats_corrected n_corrected

fprintf('Correlation and p-values computed.\n');   

% Check stepsizes between snrs
%-----------------------------
% mean(diff(snrs, [], 2), 1, 'omitnan')

% compute based on psychometric function
%---------------------------------------
% L50 = -10.3; % adapted for each participant
% s50 = 0.13; % fixed
% 
% p_vals    = [0.20,0.40,0.50,0.80]; % Predefined intelligibilities that determine SNRs
% snr_vals  = round(L50 - 1/(4*s50)* log(1./p_vals-1), 1);
% snr_vals  = [-40, snr_vals, 0];
% diff_vals = diff(snr_vals);

% SNR range
% min(snrs(snrs ~= -40 & snrs ~= -20), [], 'all') % exlude -40 dB, -20 dB
% max(snrs(snrs ~= 0), [], 'all') % exclude 0 dB

%% Load and process data for comparison of SRTneuro and SRTbeh 
%--------------------------------------------------------------------------

% Choose which meausred SRTs are used for plotting
%-------------------------------------------------
srt_option = 'option1'; % Same SRT for all sessions (used during experiment)
% srt_option = 'option2'; % Session-specific SRT
% srt_option = 'option3'; % Take last srt measured for all sessions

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
end % subjects

% Load behavioral SRT options
%--------------------------------------------------------------------------
srts     = snrs(:, unique_intelli_values == 50); 
srts_beh = nan(n_subj, n_cond);

for con_idx = 1:n_cond
    
    switch srt_option
        % Option 1: SRTs used during MEEG experiments
        %--------------------------------------------
        case 'option1'
            srts_beh(:, con_idx) = srts;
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

% min(srts_beh(:,1),[],'all')
% max(srts_beh(:,1),[],'all')
% mean(srts_beh(:,1))
% std(srts_beh(:,1))

% Import audiograms for PTA4 computaion and comparison with reconstruction
% accuracies
%--------------------------------------------------------------------------

% Load audiograms
%----------------
audiograms      = zeros(11,2,n_subj); % freq x left/right x subjects
audiogram_freqs = zeros(11, n_subj);
for sub_idx = 1:n_subj
    subject                     = subjectnames{sub_idx};
    data                        = readtable(fullfile(settings.path2bids, subject, 'ses-00', 'beh', sprintf('%s_ses-00_task-audiogram_beh.tsv', subject)), 'FileType', 'text', 'Delimiter', '\t');
    audiogram_freqs(:, sub_idx) = data.frequency;
    audiograms(:,:, sub_idx)    = [data.hearingThreshold_left_,data.hearingThreshold_right_];
    clear data
end
% Merge frequencies
if all(all(audiogram_freqs == audiogram_freqs(:, 1)))
    audiogram_freqs = audiogram_freqs(:, 1);
else
    error('Audiogram frequencies are not identical.');
end

%% Compute Statistic between sorted and (pooled) control conditions
%--------------------------------------------------------------------------
% 1. Null Distribution Architecture: 
%    - Aggregates 'circshift' and 'shuffled' into a composite baseline to 
%      estimate global noise characteristics.
%
% 2. Subject-Level Inference (First-Level): 
%    - Distributional Contrast: Performs independent permutation tests or 
%      Welch’s t-tests between experimental and pooled null distributions.
%    - Point-Estimate Validation: Derives rank-based p-values (P = [b+1]/[m+1]) 
%      for 'orig' values against the empirical null to prevent zero-probability bias.
%    - Standardized Effect: Computes Cohen’s d using pooled variance across 
%      shuffles to quantify individual signal-to-noise strength.
%
% 3. Group-Level Inference (Second-Level): 
%    - Cohort Consistency: Evaluates population-wide effects using paired 
%      permutation tests or normality-dependent tests (Paired t-test / Wilcoxon).
%    - Dynamic Effect Size: Calculates Cohen’s d_z (mean difference normalized 
%      by the standard deviation of differences) to account for inter-subject variance.
%
% 4. Multiple Comparison Control: 
%    - Implements adaptive FDR (Benjamini-Hochberg) or Bonferroni correction 
%      selectively across experimental conditions to maintain family-wise error rates.
%--------------------------------------------------------------------------

% The Subject-Level Effect Size is the only part not following the Fisher z-logic. 
% In that specific loop, the mean and std variables were stored before the z_func was applied, 
% whereas all other statistical outputs (p-values and group effects) use the transformed data.

% Initialize data
%----------------
stats_control_contrasts = struct();

% Individual Level using distributions
%--------------------------------------------------------------------------
% Conditions for comparison against control condition
data_fields = {'sorted', 'sorted_orig'};

% Compute (pooled) control distribution
%--------------------------------------
% control_conditions = {'sorted_circshift','shuffled_circshift'};
control_conditions = {'sorted_circshift'};

% Choose test-statistic
%----------------------
% stat_test_option = 'option1'; % non-parameteric (permutation test)
stat_test_option = 'option2'; % parameteric (Welch t-test / Paired t-test / Wilcoxon Signed-Rank)

% Number of permutations for testing
n_perms_test = 1000;

% Initialize data
%----------------
control_percentiles             = [2.5, 50, 97.5]; 
stats_control_contrasts.distr   = cell(n_subj, n_cond, n_sens);
stats_control_contrasts.mean    = nan(n_subj, n_cond, n_sens, n_snrs_max);
stats_control_contrasts.std     = nan(n_subj, n_cond, n_sens, n_snrs_max);
stats_control_contrasts.prctile = nan(n_subj, n_cond, n_sens, n_snrs_max, 3);
stats_control_contrasts.n_perms = nan(n_subj, n_cond, n_sens, n_snrs_max);

for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx}; 
    stats_control_contrasts.(field).p_values.subjects = nan(n_subj, n_cond, n_sens, n_snrs_max); 
    switch field
        case 'sorted'
            stats_control_contrasts.(field).effect_size.subjects = nan(n_subj, n_cond, n_sens, n_snrs_max); 
    end
end

for sub_idx = 1:n_subj
    snr_map    = find(sub_snr_indices(sub_idx, :)); 
    n_snrs_sub = length(snr_map); 
    
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens

            % Compute individual pooled control condition
            %--------------------------------------------------------------
            dist = [];
            for fn_idx = 1:numel(control_conditions)
                field = control_conditions{fn_idx};
                dist  = [dist; corr_vals.(field).distr{sub_idx, con_idx, sens_idx}];
            end

            % Store distributions
            stats_control_contrasts.distr{sub_idx, con_idx, sens_idx} = dist;

            % Compute statistic
            %------------------
            stats_control_contrasts.mean(sub_idx, con_idx, sens_idx, :)          = mean(dist, 1, 'omitnan');
            stats_control_contrasts.std(sub_idx, con_idx, sens_idx, :)           = std(dist, 0, 1, 'omitnan');
            stats_control_contrasts.prctile(sub_idx, con_idx, sens_idx, :, :)    = prctile(dist, control_percentiles, 1)';
            stats_control_contrasts.n_perms(sub_idx, con_idx, sens_idx, snr_map) = sum(~isnan(dist(:, snr_map)), 1); % if no snr_map -> would be zero instead of nan for sub-01
            clear dist

            % Compute p-value: Permutation Test or simple comparison
            %--------------------------------------------------------------
            for fn_idx = 1:numel(data_fields)
                field = data_fields{fn_idx};

                switch field
                    case 'sorted'
                        % Statistical Test for difference
                        %--------------------------------------------------
                        data1 = stats_control_contrasts.distr{sub_idx, con_idx, sens_idx}; % noise
                        data2 = corr_vals.(field).distr{sub_idx, con_idx, sens_idx}; % condition
                        
                        % Test each snr
                        %--------------
                        n1        = size(data1, 1);
                        n2        = size(data2, 1);
                        n_samples = max(n1, n2);
                         
                        stats = nan(1, n_snrs_max);
                        for sub_snr_idx = 1:n_snrs_sub
                            snr_idx = snr_map(sub_snr_idx);

                            data          = nan(2, n_samples);
                            data(1, 1:n1) = data1(:, snr_idx)'; % noise
                            data(2, 1:n2) = data2(:, snr_idx)';

                            switch stat_test_option
                                case 'option1' % Permutation test
                                    n_perms   = n_perms_test;
                                    tail      = 'right';
                                    is_paired = false;
                                    results   = compute_pairwise_permutation_tests(data, [1, 2], n_perms, tail, is_paired); 

                                    stats(snr_idx) = results.p_values;
                                    clear data results
                                case 'option2' % Welch t-test
                                    % 'Tail','right' tests the hypothesis that Mean(data1) > Mean(data2)
                                    [~, p_val, ~, ~] = ttest2(data(2,:), data(1,:), 'Vartype', 'unequal', 'Tail', 'right');

                                    stats(snr_idx) = p_val;
                                    clear data p_val
                            end
                        end

                        % Store statistic
                        stats_control_contrasts.(field).p_values.subjects(sub_idx, con_idx, sens_idx, :) = stats;
                        clear stats

                    case 'sorted_orig'
                        % Test single value against distribution
                        %--------------------------------------------------
                        % Permutation style: Transformations don't change
                        % rank -> not applied

                        data1 = stats_control_contrasts.distr{sub_idx, con_idx, sens_idx}; % noise
                        data2 = squeeze(corr_vals.(field).mean(sub_idx, con_idx, sens_idx, :))'; % condition
                        data1 = data1(:, snr_map);
                        data2 = data2(:, snr_map);

                        % Check how many null distribution samples are greater than or equal to the observed value (p-value)
                        stats = (sum(data1 >= data2, 1) + 1)./(sum(~isnan(data1), 1) + 1);

                        % Store statistic
                        stats_control_contrasts.(field).p_values.subjects(sub_idx, con_idx, sens_idx, snr_map) = stats;                  
                        clear data1 data2 stats
                end % switch
            end % fields

            % Compute  Effect Size
            %--------------------------------------------------------------
            % only available for sorted conditions cause of existing
            % distribution

            for fn_idx = 1:numel(data_fields)
                field = data_fields{fn_idx};

                switch field
                    case 'sorted'
                        % Cohen's ds for independent samples
                        %-----------------------------------
                        % Mean difference   
                        data1     = squeeze(corr_vals.(field).mean(sub_idx, con_idx, sens_idx, :)); 
                        data2     = squeeze(stats_control_contrasts.mean(sub_idx, con_idx, sens_idx, :)); % noise
                        mean_diff = data1 - data2; 
 
                        % Pooled standard deviation
                        var1        = squeeze(corr_vals.(field).std(sub_idx, con_idx, sens_idx, :)).^2;
                        var2        = squeeze(stats_control_contrasts.std(sub_idx, con_idx, sens_idx, :)).^2;
                        n1          = squeeze(corr_vals.(field).n_perms(sub_idx, con_idx, sens_idx, :));
                        n2          = squeeze(stats_control_contrasts.n_perms(sub_idx, con_idx, sens_idx, :));
                        pooled_std  = sqrt( ((n1-1).*var1 + (n2-1).*var2)./(n1+n2-2) ); % weight with number of samples
                        effect_size = mean_diff./pooled_std;
            
                        % Store statistic
                        stats_control_contrasts.(field).effect_size.subjects(sub_idx, con_idx, sens_idx, :) = effect_size;
                        clear effect_size
                end % switch
            end % fields
        end % sensors
    end % conditions
end % subjects

% Apply multiple comparisons corrections selected conditions 
%-----------------------------------------------------------
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    dim_idx                                                       = 2; % position of conditions argument
    [stats_corrected, n_corrected]                                = apply_multiple_comparison_correction(stats_control_contrasts.(field).p_values.subjects, mcp_method, mcp_scope, dim_idx);
    stats_control_contrasts.(field).p_values_adj.subjects         = stats_corrected;
    stats_control_contrasts.(field).p_values_adj_n_tests.subjects = n_corrected;

    clear stats_corrected n_corrected
end

% Group Level
%--------------------------------------------------------------------------
% Individual effect sizes will be build on sampled distributions
data_fields = {'sorted', 'sorted_orig'};

% Initialize data
%----------------
check_normality = struct();

stats_control_contrasts.prctile_pooled = nan(n_cond, n_sens, n_snrs_max, 3);
for fn_idx = 1:numel(data_fields)
    field                                             = data_fields{fn_idx};
    stats_control_contrasts.(field).effect_size.group = nan(n_cond, n_sens, n_snrs_max);
    stats_control_contrasts.(field).p_values.group    = nan(n_cond, n_sens, n_snrs_max);

    check_normality.(field) = zeros(n_cond,2); % counter / total per condition
end

for con_idx = 1:n_cond
    for sens_idx = 1:n_sens

        % Compute pooled control condition across subjects
        %------------------------------------------------------------------
        dist = vertcat(stats_control_contrasts.distr{:, con_idx, sens_idx});
        
        stats_control_contrasts.prctile_pooled(con_idx,sens_idx, :, :) = prctile(dist, control_percentiles, 1)';
        clear dist

        for fn_idx = 1:numel(data_fields)
            field = data_fields{fn_idx};
        
            % Select data
            data1 = squeeze(stats_control_contrasts.mean(:, con_idx, sens_idx, :)); % noise
            data2 = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :)); % subjects x snrs

            % Statistical Test for difference
            %--------------------------------------------------------------
            stats = nan(1, n_snrs_max);
            for snr_idx = 1:n_snrs_max
    
                data      = nan(2, n_subj);
                data(1,:) = data1(:, snr_idx); % noise
                data(2,:) = data2(:, snr_idx);

                switch stat_test_option
                    case 'option1' % Permutation test
                        n_perms   = n_perms_test;
                        tail      = 'right';
                        is_paired = true;
                        results   = compute_pairwise_permutation_tests(data, [1,2], n_perms, tail, is_paired);

                        stats(snr_idx) = results.p_values;
                        clear data results
                    case 'option2' % Paired t-test or Wilcoxon Signed-Rank
                        diffs = data(2,:) - data(1,:);

                        % Check for Normality (Lilliefors test)
                        % h_norm = 0 (Normal), h_norm = 1 (Not Normal)
                        [h_norm, ~] = lillietest(diffs);
                        check_normality.(field)(con_idx, 2) = check_normality.(field)(con_idx, 2) + 1; % increment
                    
                        % Perform t-test anyway
                        [~, p_val, ~, ~] = ttest(data(2,:), data(1,:), 'Tail', 'right');

                        if h_norm == 0
                            % Parametric: Paired T-Test
                            % [~, p_val, ~, ~] = ttest(data(2,:), data(1,:), 'Tail', 'right');
                            check_normality.(field)(con_idx, 1) = check_normality.(field)(con_idx, 1) + 1; % increment
                        else
                            % Non-parametric: Wilcoxon Signed-Rank
                            % [p_val, ~, ~] = signrank(data(2,:), data(1,:), 'tail', 'right');
                        end

                        stats(snr_idx) = p_val;
                        clear data p_val diffs h_norm
                end
            end

            % Store statistic
            stats_control_contrasts.(field).p_values.group(con_idx, sens_idx, :) = stats;
            clear stats

            % Effect Size
            %--------------------------------------------------------------

            % Cohen's dz for paired samples
            %------------------------------
            % difference = data2 - data1;
            % mean_diff  = mean(difference, 1, 'omitnan');
            % std_diff   = std(difference, 0, 1, 'omitnan');
            % 
            % effect_size = mean_diff./std_diff;

            % Hedges gav for paired samples
            %------------------------------
            valid_idx = ~isnan(data1) & ~isnan(data2);
            n_pairs   = sum(valid_idx, 1);

            % Sync data with same amount of subjects
            d1_sync            = nan(size(data1));
            d2_sync            = nan(size(data2));
            d1_sync(valid_idx) = data1(valid_idx);
            d2_sync(valid_idx) = data2(valid_idx);

            difference = d2_sync - d1_sync;   
            mean_diff  = mean(difference, 1, 'omitnan');
            std_avg    = (std(d1_sync, 0, 1, 'omitnan') + std(d2_sync, 0, 1, 'omitnan')) / 2;

            % Apply Hedges' Correction and compute effect size
            df          = n_pairs - 1;
            j_factor    = 1 - (3 ./ (4 .* df - 1)); 
            effect_size = (mean_diff ./ std_avg) .* j_factor;

            % Store statistic
            stats_control_contrasts.(field).effect_size.group(con_idx, sens_idx, :) = effect_size;
            clear valid_idx n_pairs d1_sync d2_sync difference mean_diff std_avg df j_factor effect_size

        end % fields
    end % sensors
end % conditions

% Apply FDR on selected conditions 
%---------------------------------
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    dim_idx                                                    = 1; % position of conditions argument
    [stats_corrected, n_corrected]                             = apply_multiple_comparison_correction(stats_control_contrasts.(field).p_values.group, mcp_method, mcp_scope, dim_idx);
    stats_control_contrasts.(field).p_values_adj.group         = stats_corrected;
    stats_control_contrasts.(field).p_values_adj_n_tests.group = n_corrected;
 
    clear stats_corrected n_corrected
end

% Check normality counter
%------------------------
% Compute fail rate
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    vals = check_normality.(field);
    check_normality.(field)(:, 3) = (vals(:, 2) - vals(:, 1)) ./ vals(:, 2);
    clear vals
end

fprintf('Statistic for control condition computed.\n');

%% Compute Statistic between snrs - Effect Size and P-value
%--------------------------------------------------------------------------
% 1. Contrast Matrix Architecture: 
%    - Generates a combinatorial meshgrid of all SNR pairs.
%    - Implements a directional mask (L >= U) to create a lower-triangular 
%      matrix of contrasts, focusing on incremental SNR improvements.
%
% 2. Subject-Level Inference (Within-Subject SNR Scaling): 
%    - Distributional Contrast: Employs independent permutation testing or 
%      Welch’s t-tests to compare bootstrap distributions across SNR levels.
%    - Individual Effect Magnitude: Calculates Cohen’s d using pooled variance 
%      to quantify the separation between specific SNR response profiles.
%
% 3. Group-Level Inference (Cohort SNR Consistency): 
%    - Paired Comparisons: Assesses population-level trends using paired 
%      statistics (Paired t-test/Wilcoxon) or paired permutations.
%    - Normality-Adaptive Testing: Dynamically selects between parametric 
%      and non-parametric tests based on Lilliefors normality validation.
%    - Standardized Sensitivity: Computes Cohen’s d_z (mean difference/SD 
%      of differences) to track consistent scaling across the cohort.
%
% 4. Statistical Safeguards & Correction: 
%    - Identity Control: Explicitly handles diagonal contrasts (SNR_i vs SNR_i) 
%      by excluding them from correction loops to maximize statistical power.
%    - Error Control: Applies FDR (Benjamini-Hochberg) or Bonferroni 
%      corrections across the subset of valid experimental contrasts.
%--------------------------------------------------------------------------

% The Subject-Level Effect Size calculation is incomplete using Fisher's z-
% transform

% Exclude diagonal -> just increases amount of comparisons
% (Include just for proof of concept
[L, U]      = meshgrid(1:n_snrs_max, 1:n_snrs_max);
mask        = L > U; 
contrasts   = [L(mask), U(mask)];
n_contrasts = size(contrasts, 1);

% Create label vector for all contrasts
contr_label = cell(n_contrasts,1);

for contr_idx = 1:n_contrasts
    contr_label{contr_idx} = sprintf('%d%% - %d%%',unique_intelli_values(contrasts(contr_idx,1)),unique_intelli_values(contrasts(contr_idx,2)));
end

% Choose test-statistic
%----------------------
% stat_test_option = 'option1'; % non-parameteric (permutation test)
stat_test_option = 'option2'; % parameteric (Welch t-test / Paired t-test / Wilcoxon Signed-Rank)

% Number of permutations for testing
n_perms_test = 1000;

% Initialize data
%----------------
stats_snr_contrasts = struct();

% Subject-Level
%--------------------------------------------------------------------------
% Individual effect sizes will be build on sampled distributions
data_fields = {'sorted'};

% Initialize data
%----------------
for fn_idx = 1:numel(data_fields)
    field                                            = data_fields{fn_idx};
    stats_snr_contrasts.(field).effect_size.subjects = nan(n_subj, n_cond, n_sens, n_snrs_max, n_snrs_max);
    stats_snr_contrasts.(field).p_values.subjects    = nan(n_subj, n_cond, n_sens, n_snrs_max, n_snrs_max);
end

for sub_idx = 1:n_subj
    snr_map = find(sub_snr_indices(sub_idx, :));

    % Keep only rows where ALL elements are true (e.g. snrs exist for this subject)
    contrasts_filt   = contrasts(all(ismember(contrasts, snr_map), 2), :);
    n_contrasts_filt = length(contrasts_filt);

    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens
            for fn_idx = 1:numel(data_fields)
                field = data_fields{fn_idx};

                % Statistical Test for difference
                %----------------------------------------------------------
                data = corr_vals.(field).distr{sub_idx, con_idx, sens_idx};
   
                switch stat_test_option
                    case 'option1' % Permutation test
                        n_perms   = n_perms_test;
                        tail      = 'right';
                        is_paired = false;
                        results   = compute_pairwise_permutation_tests(data', fliplr(contrasts_filt), n_perms, tail, is_paired); % fliplr for correct order
                        
                        % Sort and store data according to contrats (double-check)
                        stats = nan(n_snrs_max, n_snrs_max);
                        for contr_idx = 1:n_contrasts_filt
                            idx1              = contrasts_filt(contr_idx, 1);
                            idx2              = contrasts_filt(contr_idx, 2);
                            stats(idx1, idx2) = results.p_values(contr_idx);
                        end
                        clear idx1 idx2 results

                    case 'option2' % Welch t-test
                        % 'Tail','right' tests the hypothesis that Mean(data1) > Mean(data2)
                        stats = nan(n_snrs_max, n_snrs_max);

                        for contr_idx = 1:n_contrasts_filt
                            idx1 = contrasts_filt(contr_idx, 1);
                            idx2 = contrasts_filt(contr_idx, 2);

                            [~, p_val, ~, ~]  = ttest2(data(:, idx1), data(:, idx2), 'Vartype', 'unequal', 'Tail', 'right');
                            stats(idx1, idx2) = p_val;
                            clear idx1 idx2 p_val
                        end
                        clear data p_val
                end
                         
                % Store statistic
                stats_snr_contrasts.(field).p_values.subjects(sub_idx, con_idx, sens_idx, :, :) = stats;
                clear stats

                % Effect Size
                %----------------------------------------------------------
                stats = nan(n_snrs_max, n_snrs_max);

                for contr_idx = 1:n_contrasts % Loop over contrasts
                    idx1 = contrasts(contr_idx,1);
                    idx2 = contrasts(contr_idx,2);

                    % Only compute if both snrs are presenet for subject
                    if all(ismember([idx1, idx2], snr_map))

                        % Cohen's ds for independent samples
                        %--------------------------------------------------
                        % Mean difference      
                        mean_diff = corr_vals.(field).mean(sub_idx, con_idx, sens_idx, idx1) - corr_vals.(field).mean(sub_idx, con_idx, sens_idx, idx2);
                        
                        % Pooled standard deviation
                        var1        = corr_vals.(field).std(sub_idx, con_idx, sens_idx, idx1).^2;
                        var2        = corr_vals.(field).std(sub_idx, con_idx, sens_idx, idx2).^2;
                        n1          = corr_vals.(field).n_perms(sub_idx, con_idx, sens_idx, idx1);
                        n2          = corr_vals.(field).n_perms(sub_idx, con_idx, sens_idx, idx2);
                        pooled_std  = sqrt( ((n1-1)*var1 + (n2-1)*var2)/(n1+n2-2) ); % weight with number of samples
                        effect_size = mean_diff/pooled_std;
            
                        % Store effect size
                        if ~ismember(effect_size,[-Inf, Inf])
                            stats(idx1, idx2) = effect_size;
                        end
                        clear effect_size

                    end % contrast check
                end % contrasts

                % Store statistic
                stats_snr_contrasts.(field).effect_size.subjects(sub_idx, con_idx, sens_idx, :, :) = stats;
                clear stats

            end % fields
        end % sensors
    end % conditions
end % subjects
fprintf('Individual snr statistic computed.\n');

% Apply FDR on selected conditions 
%---------------------------------
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    dim_idx                                                   = 2; % position of conditions argument
    [stats_corrected, n_corrected]                            = apply_multiple_comparison_correction(stats_snr_contrasts.(field).p_values.subjects, mcp_method, mcp_scope, dim_idx);
    stats_snr_contrasts.(field).p_values_adj.subjects         = stats_corrected;
    stats_snr_contrasts.(field).p_values_adj_n_tests.subjects = n_corrected;

    clear stats_corrected n_corrected
end

% Group Level
%--------------------------------------------------------------------------
data_fields = {'sorted', 'sorted_orig'};

% Initialize data
%----------------
check_normality = struct();

for fn_idx = 1:numel(data_fields)
    field                                         = data_fields{fn_idx};
    stats_snr_contrasts.(field).effect_size.group = nan(n_cond, n_sens, n_snrs_max, n_snrs_max);
    stats_snr_contrasts.(field).p_values.group    = nan(n_cond, n_sens, n_snrs_max, n_snrs_max);

    check_normality.(field) = zeros(n_cond, 2); % counter / total per condition
end

for con_idx = 1:n_cond
    for sens_idx = 1:n_sens
        for fn_idx = 1:numel(data_fields)
            field = data_fields{fn_idx};
     
            data = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :)); % subjects x snrs

            % Statistical Test for difference
            %--------------------------------------------------------------
            switch stat_test_option
                case 'option1' % Permutation test
                    n_perms   = n_perms_test;
                    tail      = 'right';
                    is_paired = true;
                    results   = compute_pairwise_permutation_tests(data', fliplr(contrasts), n_perms, tail, is_paired);
            
                    % Sort and store data according to contrasts (double-check)
                    stats = nan(n_snrs_max, n_snrs_max);
                    for contr_idx = 1:n_contrasts
                        idx1              = contrasts(contr_idx,1);
                        idx2              = contrasts(contr_idx,2);
                        stats(idx1, idx2) = results.p_values(contr_idx);
                    end
                    clear idx1 idx2 results

                case 'option2' % Welch t-test
                    % 'Tail','right' tests the hypothesis that Mean(data1) > Mean(data2)
                    stats = nan(n_snrs_max, n_snrs_max);

                    for contr_idx = 1:n_contrasts
                        idx1 = contrasts(contr_idx, 1);
                        idx2 = contrasts(contr_idx, 2);

                        diffs = data(:, idx1) - data(:, idx2);

                        % Check for Normality (Lilliefors test)
                        % h_norm = 0 (Normal), h_norm = 1 (Not Normal)
                        [h_norm, ~] = lillietest(diffs);
                        check_normality.(field)(con_idx, 2) = check_normality.(field)(con_idx, 2) + 1; % increment
                    
                        % Perform t-test any
                        [~, p_val, ~, ~] = ttest(data(:, idx1), data(:, idx2), 'Tail', 'right');

                        if h_norm == 0
                            % Parametric: Paired T-Test
                            % [~, p_val, ~, ~] = ttest(data(:, idx1), data(:, idx2), 'Tail', 'right');
                            check_normality.(field)(con_idx, 1) = check_normality.(field)(con_idx, 1) + 1; % increment
                        else
                            % Non-parametric: Wilcoxon Signed-Rank
                            % [p_val, ~, ~] = signrank(data(:, idx1), data(:, idx2), 'tail', 'right');
                        end

                        stats(idx1, idx2) = p_val;
                        clear idx1 idx2 p_val diffs h_norm
                    end
            end

            % Store statistic
            stats_snr_contrasts.(field).p_values.group(con_idx, sens_idx, :, :) = stats;
            clear stats

            % Effect Size
            %--------------------------------------------------------------
            stats = nan(n_snrs_max, n_snrs_max);
        
            for contr_idx = 1:n_contrasts

                data1 = data(:, contrasts(contr_idx,1));
                data2 = data(:, contrasts(contr_idx,2));
                % Remove nans
                idx1  = ~isnan(data1);
                idx2  = ~isnan(data2);
                idx   = and(idx1,idx2);
                data1 = data1(idx);
                data2 = data2(idx);

                % Cohen's dz for paired samples
                %------------------------------
                % difference = data1 - data2;
                % mean_diff  = mean(difference, 'omitnan');
                % std_diff   = std(difference, 0, 'omitnan');
                % 
                % effect_size = mean_diff/std_diff;

                % Hedges gav for paired samples
                %------------------------------
                difference = data1 - data2;   
                mean_diff  = mean(difference, 'omitnan');
                std_avg    = (std(data1, 0, 'omitnan') + std(data2, 0, 'omitnan')) / 2;
    
                % Apply Hedges' Correction and compute effect size
                n_pairs     = sum(idx);
                df          = n_pairs - 1;
                j_factor    = 1 - (3 / (4 * df - 1)); 
                effect_size = (mean_diff / std_avg) * j_factor;

                % Store effect size
                idx1 = contrasts(contr_idx, 1);
                idx2 = contrasts(contr_idx, 2);
    
                if ~ismember(effect_size,[-Inf, Inf])
                    stats(idx1, idx2) = effect_size;
                end 
                
                clear difference mean_diff std_avg df j_factor effect_size idx1 idx2
            end % contrasts

            % Store statistic
            stats_snr_contrasts.(field).effect_size.group(con_idx, sens_idx, :, :) = stats;
            clear stats
       
        end % fields
    end % sensors
end % conditions

% Apply FDR on selected conditions 
%---------------------------------
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    dim_idx                                                 = 1; % position of conditions argument
    [stats_corrected, n_corrected]                          = apply_multiple_comparison_correction(stats_snr_contrasts.(field).p_values.group, mcp_method, mcp_scope, dim_idx);
    stats_snr_contrasts.(field).p_values_adj.group          = stats_corrected;
    stats_snr_contrasts.(field).p_values_adj_n_tests.groups = n_corrected;

    clear stats2correct stats_corrected 
end

% Check normality counter
%------------------------
% Compute fail rate
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    vals = check_normality.(field);
    check_normality.(field)(:, 3) = (vals(:, 2) - vals(:, 1)) ./ vals(:, 2);
    clear vals
end

fprintf('Statistic between SNR levels computed.\n');

%% Compute metrics for sensor comparison
%--------------------------------------------------------------------------
% 1. Cross-Sensor Association: Calculates Spearman’s rank correlation (ρ) 
%    between sensor pairs to assess monotonic agreement across SNRs,
%    mitigating the influence of non-linear outliers in neural reconstruction.
%
% 2. Linear Sensitivity Analysis: Employs 'fitlm' for regression modeling 
%    (with optional zero-intercept constraints) to determine scaling 
%    gradients and gain differences between acquisition modalities.
%
% 3. Psychometric Reliability (ICC): Computes Intraclass Correlation (ICC C-1) 
%    to quantify measurement consistency and absolute agreement across both 
%    paired combinations and the global sensor ensemble.
%
% 4. Contrast-Level Alignment: Evaluates how sensors agree on effect size 
%    magnitudes (Cohen’s d) for specific intelligibility transitions, ensuring 
%    cross-modal stability of the experimental effect.
%
% 5. Statistical Dominance Testing: Implements paired permutation (sign-flipping) 
%    and normality-adaptive tests (ttest/signrank) to identify significant 
%    performance leads between sensors (e.g., MEG vs. ear-EEG).
%
% 6. Error Control: Executes targeted FDR (Benjamini-Hochberg) or Bonferroni 
%    correction across the multi-dimensional p-value space (Conditions x Sensors).
%--------------------------------------------------------------------------

% Select data
%------------
data_fields = {'sorted', 'sorted_orig'};

% Include control contrast within effect size comparisons
%--------------------------------------------------------
include_control_contrast = true;

% Parameter for Linear Fit
%-------------------------
intercept_on = false; % intercept is set to 0 
% intercept_on = true; % intercept is fitted

% Choose test-statistic for test between sensor
%----------------------------------------------
% stat_test_option = 'option1'; % non-parameteric (permutation test)
stat_test_option = 'option2'; % parameteric (Welch t-test)

% Number of permutations for testing
n_perms_test = 10000;

% Initialize sensor combinations
%-------------------------------
% All sensor combinations
sens_comb        = fliplr(nchoosek(1:n_sens,2));
n_sens_comb      = size(sens_comb,1);
sens_comb_labels = cell(1,n_sens_comb);

for sc_idx = 1:n_sens_comb % sensor combinations
    idx1 = sens_comb(sc_idx,1);
    idx2 = sens_comb(sc_idx,2);
    sens_comb_labels{sc_idx} = sprintf('%s - %s',strrep(sensor_labels{idx1},'_','-'), strrep(sensor_labels{idx2},'_','-'));
end
clear idx1 idx2

% Group effect size in terms of differences
%------------------------------------------
pairs          = nchoosek(unique_intelli_values, 2); % Each row is [smaller, larger]
intell_diffs   = [0; unique(pairs(:,2) - pairs(:,1))]; % inlcude 0
n_intell_diffs = length(intell_diffs);

% Create matrix to map onto differences
map_mat_data = nan(n_snrs_max);
for idx1 = 1:n_snrs_max
    for idx2 = 1:n_snrs_max
        intell_diff = unique_intelli_values(idx1) - unique_intelli_values(idx2);
        if intell_diff >= 0 % contrast requirement
            map_mat_data(idx1, idx2) = intell_diff;
        end
        clear intell_diff
    end
end
map_mat_noise = unique_intelli_values;

% Compare reconstruction accuracies (e.g. correlation values)
%--------------------------------------------------------------------------
stats_sensor_comparisons = struct();
check_normality          = struct();

for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    % Reconstruction accuracies
    %--------------------------
    % All intelligibility levels combined
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.r         = nan(n_cond, n_sens_comb); % correlation coefficient
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p         = nan(n_cond, n_sens_comb); % p-value
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope     = nan(n_cond, n_sens_comb); % fitted slope
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope_se  = nan(n_cond, n_sens_comb); % fitted slope standard error
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.intercept = nan(n_cond, n_sens_comb); % fitted intercept
    % Separate intelligibility level
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.r          = nan(n_cond, n_sens_comb, n_snrs_max); % correlation coefficient
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p          = nan(n_cond, n_sens_comb, n_snrs_max); % p-value
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_permtest = nan(n_cond, n_sens_comb, n_snrs_max); % correlation coefficient
    % Mean of intelligibility levels
    stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.r         = nan(n_cond, n_sens_comb);% correlation coefficient
    stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.p         = nan(n_cond, n_sens_comb); % p-value
    % ICC
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r         = nan(n_cond, 1); % ICC
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p         = nan(n_cond, 1); % p-value
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r_bnds    = nan(n_cond, 2); % ICC bounds
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors. r     = nan(n_cond, n_sens_comb); % ICC
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p      = nan(n_cond, n_sens_comb); % p-value
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.r_bnds = nan(n_cond, n_sens_comb, 2); % ICC bounds

    check_normality.(field) = zeros(n_cond,2); % counter / total per condition
end

for sc_idx = 1:n_sens_comb % sensor combinations

    idx1 = sens_comb(sc_idx,1);
    idx2 = sens_comb(sc_idx,2);
    
    for con_idx = 1:n_cond

        for fn_idx = 1:numel(data_fields)
            field = data_fields{fn_idx};

            data1 = squeeze(corr_vals.(field).mean(:, con_idx, idx1, :)); % subjects x snrs
            data2 = squeeze(corr_vals.(field).mean(:, con_idx, idx2, :)); % subjects x snrs

            % Mean across all intelligibilities
            %----------------------------------
            [r_val ,p_val] = corr(inv_fisher_z_func(mean(data1, 2, 'omitnan')), inv_fisher_z_func(mean(data2, 2, 'omitnan')), 'Type', 'Pearson');
            stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.r(con_idx, sc_idx) = r_val;
            stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.p(con_idx, sc_idx) = p_val;
            clear r_val p_val

            % For each intelligibility
            %-------------------------
            stats = nan(1, n_snrs_max);
            for snr_idx = 1:n_snrs_max
                valid_idx = ~isnan(data1(:, snr_idx)) & ~isnan(data2(:, snr_idx));

                % Compute Correlation
                %--------------------
                [r_val ,p_val] = corr(inv_fisher_z_func(data1(valid_idx, snr_idx)),inv_fisher_z_func(data2(valid_idx, snr_idx)), 'Type', 'Pearson');
            
                stats_sensor_comparisons.(field).corr_vals.intell_all_scores.r(con_idx, sc_idx, snr_idx) = r_val;
                stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p(con_idx, sc_idx, snr_idx) = p_val;

                % Statistical Test for difference
                %--------------------------------
                data      = nan(2, n_subj);
                data(1,:) = data1(:, snr_idx);
                data(2,:) = data2(:, snr_idx);
    
                % Test:
                % MEG > EEG     (2,1)
                % MEG > ear-EEG (3,1) 
                % EEG > ear-EEG (3,2)

                switch stat_test_option
                    case 'option1' % Permutation test
                        n_perms   = n_perms_test;
                        tail      = 'right';
                        is_paired = true;
                        results   = compute_pairwise_permutation_tests(data, [1, 2], n_perms, tail, is_paired);
                        stats(snr_idx) = results.p_values;
                        clear results
                    case 'option2' % Paired t-test or Wilcoxon Signed-Rank
                        diffs = data(2,:) - data(1,:);

                        % Check for Normality (Lilliefors test)
                        % h_norm = 0 (Normal), h_norm = 1 (Not Normal)
                        [h_norm, ~] = lillietest(diffs);
                        check_normality.(field)(con_idx, 2) = check_normality.(field)(con_idx, 2) + 1; % increment
                    
                        % Perform t-test anyway
                        [~, p_val, ~, ~] = ttest(data(2,:), data(1,:), 'Tail', 'right');

                        if h_norm == 0
                            % Parametric: Paired T-Test
                            % [~, p_val, ~, ~] = ttest(data(2,:), data(1,:), 'Tail', 'right');
                            check_normality.(field)(con_idx, 1) = check_normality.(field)(con_idx, 1) + 1; % increment
                        else
                            % Non-parametric: Wilcoxon Signed-Rank
                            % [p_val, ~, ~] = signrank(data(2,:), data(1,:), 'tail', 'right');
                        end
                        stats(snr_idx) = p_val;
                        clear diffs p_val
                end
                clear valid_idx data
            end
            stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_permtest(con_idx, sc_idx, :) = stats;
            clear stats

            % Combining data from all intelligibilities
            %------------------------------------------
            % flatten data
            data1     = inv_fisher_z_func(data1(:));
            data2     = inv_fisher_z_func(data2(:));
            valid_idx = ~isnan(data1) & ~isnan(data2);

            [r_val, p_val] = corr(data1(valid_idx), data2(valid_idx), 'Type', 'Pearson');
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.r(con_idx, sc_idx) = r_val;
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p(con_idx, sc_idx) = p_val;
            clear r_val p_val 

            % Linear Regression
            %------------------
            if intercept_on
                mdl       = fitlm(data1(valid_idx), data2(valid_idx));
                intercept = mdl.Coefficients.Estimate(1);
                slope     = mdl.Coefficients.Estimate(2);
                slope_se  = mdl.Coefficients.SE(2);
            else % Set intercept to 0
                mdl       = fitlm(data1(valid_idx), data2(valid_idx), 'y ~ -1 + x1');
                % 'y ~ -1 + x' removes the intercept term
                intercept = 0;
                slope     = mdl.Coefficients.Estimate(1);
                slope_se  = mdl.Coefficients.SE(1);
            end

            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.intercept(con_idx, sc_idx) = intercept;
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope(con_idx, sc_idx)     = slope;
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope_se(con_idx, sc_idx)  = slope_se;
            clear data1 data2
            % Compute Intraclass Correlation Coefficient
            %-------------------------------------------

            % Paired sensors and all intelligibility levels combined
            scores    = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, [idx1, idx2], :)));
            scores    = permute(scores, [1, 3, 2]); % rearranges the dimensions from (subjects, sensor, snrs) to (subjects, snrs, sensors)
            scores    = reshape(scores, [], 2); % combining the first two dimensions
            valid_idx = ~any(isnan(scores), 2);
            scores    = scores(valid_idx,:);
            [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
        
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.r(con_idx, sc_idx)         = r_icc;
	        stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p(con_idx, sc_idx)         = p_val;
            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.r_bnds(con_idx, sc_idx, :) = [LB,UB];
            clear scores valid_idx r_icc KB UB p_val

            % All sensors together and all intelligibility levels combined
            % (Compute only once)
            if sc_idx == 1

                scores    = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, :, :)));
                scores    = permute(scores, [1, 3, 2]); % rearranges the dimensions from (subjects, sensor, snrs) to (subjects, snrs, sensors)
                scores    = reshape(scores, [], n_sens); % combining the first two dimensions
                valid_idx = ~any(isnan(scores), 2);
                scores    = scores(valid_idx,:);
                [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
            
                stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r(con_idx)         = r_icc;
	            stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p(con_idx)         = p_val;
                stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :) = [LB,UB];
                clear scores valid_idx r_icc KB UB p_val
            end

        end % fields
    end % conditions
end % sensor combinations
fprintf('Metrics for sensor comparison (correlation) have been computed.\n');

% Apply FDR on selected conditions 
%---------------------------------
for fn_idx = 1:numel(data_fields)
    field   = data_fields{fn_idx};
    dim_idx = 1; % position of conditions argument

    % Mean across levels
    [stats_corrected, n_corrected]                                              = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_mean_scores.p_adj_n_tests = n_corrected;

    % Levels separately
    [stats_corrected, n_corrected]                                             = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_adj_n_tests = n_corrected;

    % Difference between sensor distributions
    [stats_corrected, n_corrected]                                                      = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_permtest, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_permtest_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_permtest_adj_n_tests = n_corrected;

    % All levels combined
    [stats_corrected, n_corrected]                                              = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p_adj_n_tests = n_corrected;

    % ICC - paired sensors
    [stats_corrected, n_corrected]                                                                 = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p_adj_n_tests = n_corrected;

    % ICC - all sensors
    [stats_corrected, n_corrected]                                                              = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p_adj_n_tests = n_corrected;

    clear stats_corrected n_corrected
end % fields
fprintf('MCP corrections have been applied.\n');

% Check normality counter
%------------------------
% Compute fail rate
for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    vals = check_normality.(field);
    check_normality.(field)(:, 3) = (vals(:, 2) - vals(:, 1)) ./ vals(:, 2);
    clear vals
end

% Compare effect Sizes
%--------------------------------------------------------------------------

for fn_idx = 1:numel(data_fields)
    field = data_fields{fn_idx};

    % Use group-level effect sizes (available for all fields)
    %--------------------------------------------------------
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.r         = nan(n_cond, n_sens_comb); % correlation coefficient
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p         = nan(n_cond, n_sens_comb); % p-value
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope     = nan(n_cond, n_sens_comb); % fitted slope
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope_se  = nan(n_cond, n_sens_comb); % fitted slope standard error
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.intercept = nan(n_cond, n_sens_comb); % fitted intercept
    % ICC
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r         = nan(n_cond, 1); % ICC
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p         = nan(n_cond, 1); % p-value
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r_bnds    = nan(n_cond, 2); % ICC bounds
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors. r     = nan(n_cond, n_sens_comb); % ICC
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.p      = nan(n_cond, n_sens_comb); % p-value
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.r_bnds = nan(n_cond, n_sens_comb, 2); % ICC bounds

    % Use subject-level effect sizes 
    %-------------------------------
    % Individual effect sizes only availabe for 'sorted' condition
    if ~ismember(field, {'sorted_orig','mean_sentence_orig'})

        % All intelligibility level contrasts combined
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.r         = nan(n_cond, n_sens_comb); % correlation coefficient
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p         = nan(n_cond, n_sens_comb); % p-value
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope     = nan(n_cond, n_sens_comb); % fitted slope
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope_se  = nan(n_cond, n_sens_comb); % fitted slope standard error
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.intercept = nan(n_cond, n_sens_comb); % fitted intercept
        % Separate intelligibility level contrasts
        stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.r          = nan(n_cond, n_sens_comb, n_intell_diffs); % correlation coefficient
        stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p          = nan(n_cond, n_sens_comb, n_intell_diffs); % p-value
        % Mean of intelligibility level contrasts
        stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.r         = nan(n_cond, n_sens_comb);% correlation coefficient
        stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.p         = nan(n_cond, n_sens_comb); % p-value
        % ICC
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r         = nan(n_cond, 1); % ICC
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p         = nan(n_cond, 1); % p-value
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r_bnds    = nan(n_cond, 2); % ICC bounds
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r      = nan(n_cond, n_sens_comb); % ICC
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p      = nan(n_cond, n_sens_comb); % p-value
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r_bnds = nan(n_cond, n_sens_comb, 2); % ICC bounds
    end % case-check

end % fields

for sc_idx = 1:n_sens_comb % sensor combinations

    idx1 = sens_comb(sc_idx,1);
    idx2 = sens_comb(sc_idx,2);
    
    for con_idx = 1:n_cond

        for fn_idx = 1:numel(data_fields)
            field = data_fields{fn_idx};

            % Use Subject-level effect sizes 
            %--------------------------------------------------------------
            if ~ismember(field, {'sorted_orig','mean_sentence_orig'})

                % Prepare data
                %-------------
                data1 = squeeze(stats_snr_contrasts.(field).effect_size.subjects(:, con_idx, idx1, :, :)); % subjects x snrs x snrs
                data2 = squeeze(stats_snr_contrasts.(field).effect_size.subjects(:, con_idx, idx2, :, :));
                
                % Map onto contrasts
                map_mat_data_all = repmat(reshape(map_mat_data, [1, n_snrs_max, n_snrs_max]), [n_subj, 1, 1]); % data

                % Flatten contrasts for easier handling
                data1            = reshape(data1, n_subj, []); % subjects x effectsizes
                data2            = reshape(data2, n_subj, []);
                map_mat_data_all = reshape(map_mat_data_all, n_subj, []);

                % Control_contrasts
                if include_control_contrast
                    data3 = squeeze(stats_control_contrasts.(field).effect_size.subjects(:, con_idx, idx1, :)); % subjects x snrs
                    data4 = squeeze(stats_control_contrasts.(field).effect_size.subjects(:, con_idx, idx2, :));
                    % Map onto contrasts
                    map_mat_noise_all = repmat(map_mat_noise, n_subj, 1); % noise-floor
                   
                    % Concatenate data and maps
                    data1            = [data1, data3];
                    data2            = [data2, data4];
                    map_mat_data_all = [map_mat_data_all, map_mat_noise_all];
                    clear data3 data4 map_mat_noise_all
                end           

                % Mean across all effect sizes
                %-----------------------------
                [r_val ,p_val] = corr(mean(data1, 2, 'omitnan'), mean(data2, 2, 'omitnan'), 'Type', 'Pearson');
                stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.r(con_idx, sc_idx) = r_val;
                stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.p(con_idx, sc_idx) = p_val;
                clear r_val p_val

                % For each difference in intelligibility
                %---------------------------------------
                for d_idx = 1:n_intell_diffs

                    diff_val  = intell_diffs(d_idx);
                    valid_idx = (map_mat_data_all == diff_val);
                    % sum(valid_idx, 'all')
                    % Combine 
                    valid_idx = ~isnan(data1) & ~isnan(data2) & valid_idx;
   
                    % Compute correlation
                    %--------------------
                    [r_val ,p_val] = corr(data1(valid_idx), data2(valid_idx), 'Type', 'Pearson');   
                    stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.r(con_idx, sc_idx, d_idx) = r_val;
                    stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p(con_idx, sc_idx, d_idx) = p_val;
                    clear diff_val valid_idx r_val p_val
                end

                % Combining all intelligbility differences
                %-----------------------------------------
                data1     = data1(:);
                data2     = data2(:);
                valid_idx = ~isnan(data1) & ~isnan(data2);
    
                [r_val, p_val] = corr(data1(valid_idx), data2(valid_idx), 'Type', 'Pearson');
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.r(con_idx, sc_idx) = r_val;
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p(con_idx, sc_idx) = p_val;
                clear r_val p_val 

                % Linear Regression
                %------------------
                if intercept_on
                    mdl       = fitlm(data1(valid_idx), data2(valid_idx));
                    intercept = mdl.Coefficients.Estimate(1);
                    slope     = mdl.Coefficients.Estimate(2);
                    slope_se  = mdl.Coefficients.SE(2);
                else % Set intercept to 0
                    mdl       = fitlm(data1(valid_idx), data2(valid_idx), 'y ~ -1 + x1');
                    % 'y ~ -1 + x' removes the intercept term
                    intercept = 0;
                    slope     = mdl.Coefficients.Estimate(1);
                    slope_se  = mdl.Coefficients.SE(1);
                end
    
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.intercept(con_idx, sc_idx) = intercept;
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope(con_idx, sc_idx)     = slope;
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope_se(con_idx, sc_idx)  = slope_se;
                clear data1 data2

                % Compute Intraclass Correlation Coefficient
                %-------------------------------------------

                % Prepare data - all sensors
                %---------------------------
                scores_all = squeeze(stats_snr_contrasts.(field).effect_size.subjects(:, con_idx, :, :, :)); % subjects x sensors x snrs x snrs
                
                % Flatten contrasts for easier handling
                scores_all = reshape(scores_all, n_subj, n_sens, []); % subjects x effectsizes
                % Control_contrasts
                if include_control_contrast
                    scores_control = squeeze(stats_control_contrasts.(field).effect_size.subjects(:, con_idx, :, :)); % subjects x sensors snrs   
                    scores_all     = cat(3, scores_all, scores_control);
                    clear scores_control
                end           
    
                % Paired sensors and all intelligbility differences combined
                %-----------------------------------------------------------
                scores    = squeeze(scores_all(:, [idx1, idx2], :));
                scores    = permute(scores, [1, 3, 2]); % rearranges the dimensions from (subjects, sensor, differences) to (subjects, differences, sensors)
                scores    = reshape(scores, [], 2); % combining the first two dimensions
                valid_idx = ~any(isnan(scores), 2);
                scores    = scores(valid_idx,:);
                [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
            
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r(con_idx, sc_idx)         = r_icc;
	            stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p(con_idx, sc_idx)         = p_val;
                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r_bnds(con_idx, sc_idx, :) = [LB,UB];
                clear scores valid_idx r_icc KB UB p_val
    
                % All sensors together and all intelligbility differences combined
                %-----------------------------------------------------------------
                % (Compute only once)
                if sc_idx == 1
    
                    scores    = scores_all;
                    scores    = permute(scores, [1, 3, 2]);
                    scores    = reshape(scores, [], n_sens); 
                    valid_idx = ~any(isnan(scores), 2);
                    scores    = scores(valid_idx,:);
                    [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
                
                    stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r(con_idx)         = r_icc;
	                stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p(con_idx)         = p_val;
                    stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :) = [LB,UB];
                    clear scores valid_idx r_icc KB UB p_val
                end
            end % check fields

            % Use Group-level effect sizes 
            %--------------------------------------------------------------

            % Prepare data
            %-------------
            data1 = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, idx1, :, :)); % snrs x snrs
            data2 = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, idx2, :, :));

            % Flatten contrasts for easier handling
            data1 = data1(:);
            data2 = data2(:);

            % Control_contrasts
            if include_control_contrast
                data3 = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, idx1, :)); % 1 x snrs
                data4 = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, idx2, :));
              
                % Concatenate data and maps
                data1 = [data1(:); data3(:)];
                data2 = [data2(:); data4(:)];
                clear data3 data4 
            end       

            % Combining all intelligbility differences
            %-----------------------------------------
            valid_idx = ~isnan(data1) & ~isnan(data2);

            [r_val, p_val] = corr(data1(valid_idx), data2(valid_idx), 'Type', 'Pearson');
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.r(con_idx, sc_idx) = r_val;
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p(con_idx, sc_idx) = p_val;
            clear r_val p_val 

            % Linear Regression
            %------------------
            if intercept_on
                mdl       = fitlm(data1(valid_idx), data2(valid_idx));
                intercept = mdl.Coefficients.Estimate(1);
                slope     = mdl.Coefficients.Estimate(2);
                slope_se  = mdl.Coefficients.SE(2);
            else % Set intercept to 0
                mdl       = fitlm(data1(valid_idx), data2(valid_idx), 'y ~ -1 + x1');
                % 'y ~ -1 + x' removes the intercept term
                intercept = 0;
                slope     = mdl.Coefficients.Estimate(1);
                slope_se  = mdl.Coefficients.SE(1);
            end

            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.intercept(con_idx, sc_idx) = intercept;
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope(con_idx, sc_idx)     = slope;
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope_se(con_idx, sc_idx)  = slope_se;
            clear valid_idx data1 data2

            % Compute Intraclass Correlation Coefficient
            %-------------------------------------------

            % Prepare data - all sensors
            %---------------------------
            scores_all = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, :, :, :)); % sensors x snrs x snrs
           
            % Flatten contrasts for easier handling
            scores_all = reshape(scores_all, n_sens, []); % sensors x effectsizes
            % Control_contrasts
            if include_control_contrast
                scores_control = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, :, :)); % sensors x snrs   
                scores_all     = cat(2, scores_all, scores_control);
                clear scores_control
            end           

            % Paired sensors and all intelligbility differences combined
            %-----------------------------------------------------------
            scores    = scores_all([idx1, idx2], :)'; % snrs x sensors
            valid_idx = ~any(isnan(scores), 2);
            scores    = scores(valid_idx,:);
            [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
        
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.r(con_idx, sc_idx)         = r_icc;
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.p(con_idx, sc_idx)         = p_val;
            stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.r_bnds(con_idx, sc_idx, :) = [LB,UB];
            clear scores valid_idx r_icc KB UB p_val

            % All sensors together and all intelligbility differences combined
            %-----------------------------------------------------------------
            % (Compute only once)
            if sc_idx == 1

                scores    = scores_all'; % snrs x sensors
                valid_idx = ~any(isnan(scores), 2);
                scores    = scores(valid_idx,:);
                [r_icc, LB, UB, ~, ~, ~, p_val] = ICC(scores, 'C-1', 0.05);
            
                stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r(con_idx)         = r_icc;
                stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p(con_idx)         = p_val;
                stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :) = [LB,UB];
                clear scores valid_idx r_icc KB UB p_val
            end

        end % fields
    end % conditions
end % sensor combinations
fprintf('Metrics for sensor comparisons (effect size) have been computed.\n');

% Apply MCP correction
%---------------------
for fn_idx = 1:numel(data_fields)
    field   = data_fields{fn_idx};
    dim_idx = 1; % position of conditions argument

    % Subject-Level
    %----------------------------------------------------------------------
    % Use Subject-level effect sizes 
    if ~ismember(field, {'sorted_orig','mean_sentence_orig'})
        % Mean across levels
        [stats_corrected, n_corrected]                                                         = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.p, mcp_method, mcp_scope, dim_idx);
        stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.p_adj         = stats_corrected;
        stats_sensor_comparisons.(field).effect_size.subjects.intell_mean_scores.p_adj_n_tests = n_corrected;

        % Levels separately
        [stats_corrected, n_corrected]                                                        = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p, mcp_method, mcp_scope, dim_idx);
        stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p_adj         = stats_corrected;
        stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p_adj_n_tests = n_corrected;

        % All levels combined
        [stats_corrected, n_corrected]                                                         = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p, mcp_method, mcp_scope, dim_idx);
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p_adj         = stats_corrected;
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p_adj_n_tests = n_corrected;

        % ICC - paired sensors
        [stats_corrected, n_corrected]                                                                            = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p, mcp_method, mcp_scope, dim_idx);
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p_adj         = stats_corrected;
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p_adj_n_tests = n_corrected;

        % ICC - all sensors
        [stats_corrected, n_corrected]                                                                         = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p, mcp_method, mcp_scope, dim_idx);
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p_adj         = stats_corrected;
        stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p_adj_n_tests = n_corrected;

        clear stats_corrected n_corrected
    end

    % Group-Level
    %----------------------------------------------------------------------
    % All levels combined
    [stats_corrected, n_corrected]                                                      = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p_adj_n_tests = n_corrected;

    % ICC - paired sensors
    [stats_corrected, n_corrected]                                                                         = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.paired_sensors.p_adj_n_tests = n_corrected;

    % ICC - all sensors
    [stats_corrected, n_corrected]                                                                      = apply_multiple_comparison_correction(stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p, mcp_method, mcp_scope, dim_idx);
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p_adj         = stats_corrected;
    stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p_adj_n_tests = n_corrected;

    clear stats_corrected n_corrected
end % fields
fprintf('MCP corrections have been applied.\n');

%% Preprocessing for Fit
%--------------------------------------------------------------------------

% Estimate noise floor (guess rate)
%--------------------------------------------------------------------------
% Use control conditions - data is pooled across all snrs

% Initialize 
guess_rates        = zeros(n_subj,n_cond,n_sens,3); % pooled across snrs
pooled_guess_rates = zeros(n_cond,n_sens,3); % pooled across snrs and subjects

for con_idx = 1:n_cond
    for sens_idx = 1:n_sens
 
        dist_pooled = [];
        for sub_idx = 1:n_subj
     
            dist = stats_control_contrasts.distr{sub_idx, con_idx, sens_idx};
            % Remove nans
            dist        = dist(~isnan(dist));
            dist        = dist(:);
            dist_pooled = vertcat(dist_pooled, dist);

            % figure
            % histogram(dist)

            % Take percentiles for boundaries
            guess_rates(sub_idx, con_idx, sens_idx,:) = prctile(dist, [2.5, 50, 97.5], "all");
            clear dist      
        end % subjects

        % Pool data across subjects
        %--------------------------
        
        % figure
        % histogram(dist_pooled)
        
        % Take percentiles for boundaries
        pooled_guess_rates(con_idx, sens_idx, :) = prctile(dist_pooled, [2.5, 50, 97.5], "all");
        clear dist_pooled

    end % sensors
end % conditions
fprintf('Guess rates for Fit have been computed!\n');

% Generate tasklist to improve computation of fits via parallel computing
%--------------------------------------------------------------------------
[S, C, SN] = ndgrid(1:n_subj, 1:n_cond, 1:n_sens);
task_list  = [S(:), C(:), SN(:)];
n_tasks    = size(task_list, 1);

% Check data validity (monotonicity)
%--------------------------------------------------------------------------
% Data Validity & Monotonicity Check
% 1. Signal-to-Noise: Ensures a "large" average effect size (Cohen's d > 0.8) against the noise floor.
% 2. Contrast Magnitude: Verifies high discriminability (d > 0.8) between different SNR levels.
% 3. Noise Floor Violation: Limits data to cases where no more than two SNR levels fall below the noise mean.
% 4. Monotonic Trend: Confirms values generally increase with SNR, permitting at most two deviations from the maximum value.
% 5. Logic: Aggregates these criteria into a boolean mask used to filter valid subject/condition/sensor triplets for subsequent fitting.

% - sorted condition is used for effect sizes
% - sorted_orig ist used for mean values (they are the same for sorted)

fit_validity_monotonicity = false(n_subj, n_cond, n_sens);

for sub_idx = 1:n_subj
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens

            % 1. Effect Size against noise floor 
            %--------------------------------------------------------------
            effect_sizes = squeeze(stats_control_contrasts.('sorted').effect_size.subjects(sub_idx, con_idx, sens_idx, :));

            % Average effect size across SNRs (excluding lowest) must be large
            check1 = mean(effect_sizes(2:end), 'omitnan') > 0.8; % large effect against noise
            clear effect_sizes

            % 2. Effect size between SNR levels
            %--------------------------------------------------------------  
            effect_sizes = squeeze(stats_snr_contrasts.('sorted').effect_size.subjects(sub_idx, con_idx, sens_idx, :, :));

            % Average effect size across all SNR level contrasts must be large
            check2 = mean(effect_sizes, 'all', 'omitnan') > 0.8;
            clear effect_sizes

            % Global Mean Trends
            %--------------------------------------------------------------
            % Check that mean reconstruction accuracy in no more than two conditions
            % is above maximum or below minimum value
            
            % use original values
            corr_means = squeeze(corr_vals.('sorted_orig').mean(sub_idx, con_idx, sens_idx, :));

            % 3. At most 2 SNRs can be poorer than the noise floor
            %-----------------------------------------------------------
            noise_means = mean(squeeze(stats_control_contrasts.mean(sub_idx, con_idx, sens_idx, :)) ,'omitnan');
            check3      = sum(corr_means < noise_means) <= 2; 

            % 4. Values should generally increase towards the max SNR
            %--------------------------------------------------------------
            check4 = sum(corr_means(1:end-1) > corr_means(end)) <= 2;

            clear corr_means noise_means

            % Final check
            %--------------------------------------------------------------
            fit_validity_monotonicity(sub_idx, con_idx, sens_idx) = check1 && check2 && check3 && check4;

        end % sensors
    end % conditions
end % subjects
fprintf('Monotonicity validity of data has been checked!\n');
fprintf('Amount of valid monotonicity data for fit: %.1f%%.\n', 100*sum(fit_validity_monotonicity, "all")/n_tasks);

%% Fit Psychometric Functions
%--------------------------------------------------------------------------
fprintf('\n--- Starting psychometric fitting ---\n');

% Select options for fitting
%--------------------------------------------------------------------------

% Select guess_rate option
%-------------------------
guess_rate_option = 'individual'; % individual guess rate for each subject 
% guess_rate_option = 'pooled'; % pooled guess rate across subjects

% Select fitting method
%----------------------
% Number of fits during fitting routine
n_fits = 100; 
n_best = 10;
% more variance - set to 10
subsampling_subsetsize = 10; % default 100 == 10%

% Reshape data for the purpose of fitting (linearized)
%--------------------------------------------------------------------------
distribution4fit_sorted = cell(n_tasks, 1);
data4fit_sorted_orig    = nan(n_tasks, n_snrs_max);

for tsk_idx = 1:n_tasks
    % Extract indices for this specific task
    sub_idx  = task_list(tsk_idx, 1);
    con_idx  = task_list(tsk_idx, 2);
    sens_idx = task_list(tsk_idx, 3);
    % Extract data
    distribution4fit_sorted{tsk_idx} = inv_fisher_z_func(corr_vals.('sorted').distr{sub_idx, con_idx, sens_idx});
    data4fit_sorted_orig(tsk_idx, :) = inv_fisher_z_func(squeeze(corr_vals.('sorted_orig').mean(sub_idx, con_idx, sens_idx, :)))';

    min(inv_fisher_z_func(corr_vals.('sorted').distr{sub_idx, con_idx, sens_idx}),[],'all')
end

% Main Fitting Loop 
%--------------------------------------------------------------------------

% Setup Temporary Containers
%--------------------------------------------------------------------------
% Define labels for the three fitting methods
fields_fit = {'orig', 'dist', 'subset'};
num_fields = numel(fields_fit);

results_fit = struct(); % linear
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};
    
    % Store final models
    results_fit.(field).fitObj            = cell(n_tasks, 1);
    results_fit.(field).gof               = cell(n_tasks, 1);
    results_fit.(field).tangent_func      = cell(n_tasks, 1);
    results_fit.(field).psyfunc_threshold = nan(n_tasks, 2); % thresholds
    results_fit.(field).tangent_threshold = nan(n_tasks, 2); % thresholds
    % Store Model Iterations
    results_fit.(field).all_fits_params   = cell(n_tasks, 1);
    results_fit.(field).rsquared          = nan(n_tasks, n_fits);
    results_fit.(field).thresholds        = nan(n_tasks, n_fits);
end

% Deconstruct structs into flat, local variables (Slicable)
%----------------------------------------------------------
% Original
tmp_orig_fitObj            = results_fit.orig.fitObj;
tmp_orig_gof               = results_fit.orig.gof;
tmp_orig_tangent_func      = results_fit.orig.tangent_func;
tmp_orig_psyfunc_threshold = results_fit.orig.psyfunc_threshold;
tmp_orig_tangent_threshold = results_fit.orig.tangent_threshold;
tmp_orig_all_fits_params   = results_fit.orig.all_fits_params;
tmp_orig_rsquared          = results_fit.orig.rsquared;
tmp_orig_thresholds        = results_fit.orig.thresholds;

% Dist
tmp_dist_fitObj            = results_fit.dist.fitObj;
tmp_dist_gof               = results_fit.dist.gof;
tmp_dist_tangent_func      = results_fit.dist.tangent_func;
tmp_dist_psyfunc_threshold = results_fit.dist.psyfunc_threshold;
tmp_dist_tangent_threshold = results_fit.dist.tangent_threshold;
tmp_dist_all_fits_params   = results_fit.dist.all_fits_params;
tmp_dist_rsquared          = results_fit.dist.rsquared;
tmp_dist_thresholds        = results_fit.dist.thresholds;

% Subset
tmp_subset_fitObj            = results_fit.subset.fitObj;
tmp_subset_gof               = results_fit.subset.gof;
tmp_subset_tangent_func      = results_fit.subset.tangent_func;
tmp_subset_psyfunc_threshold = results_fit.subset.psyfunc_threshold;
tmp_subset_tangent_threshold = results_fit.subset.tangent_threshold;
tmp_subset_all_fits_params   = results_fit.subset.all_fits_params;
tmp_subset_rsquared          = results_fit.subset.rsquared;
tmp_subset_thresholds        = results_fit.subset.thresholds;

% Single Parallel Loop
%--------------------------------------------------------------------------
% Counter setup for parallelized loop
q = parallel.pool.DataQueue;
% We pass n_total_tasks into the function handle so it knows the limit
afterEach(q, @(x) n_updateProgress(n_tasks));

myCluster = parcluster('Processes');
delete(myCluster.Jobs);
max_workers    = parcluster('local').NumWorkers;
workers_to_use = min([n_tasks, max_workers]);

% Perfrom parallelized loop
%--------------------------
parpool(workers_to_use);
parfor tsk_idx = 1:n_tasks

    % Extract indices for this specific task
    sub_idx  = task_list(tsk_idx, 1);
    con_idx  = task_list(tsk_idx, 2);
    sens_idx = task_list(tsk_idx, 3);

    % Select lower bound (guess rate)
    %--------------------------------
    switch guess_rate_option
        case 'individual'
            guess_rate = inv_fisher_z_func(squeeze(guess_rates(sub_idx, con_idx, sens_idx, :)));
        case 'pooled' 
            guess_rate = inv_fisher_z_func(squeeze(pooled_guess_rates(con_idx, sens_idx, :)));
        otherwise
            error('Unexpected guess rate option (%s)!', guess_rate_option{1})
    end

    % Data Preparation 
    %-----------------
    % Get SNR mapping for this subject
    snr_map      = find(sub_snr_indices(sub_idx, :));
    snrs4fit     = snrs(sub_idx, snr_map);
    intellis4fit = intelligibilities_adapted(sub_idx, snr_map);

    % 1. Fit based on original sorted data
    %----------------------------------------------------------------------
    % guess_rate will be fitted (not fixed)
    snrs_in  = snrs4fit;
    corrs_in = data4fit_sorted_orig(tsk_idx, snr_map);

    % % Debug
    % tsk_idx = find(ismember(task_list, [6, 1, 3], 'row'));
    % figure
    % plot(snrs_in, corrs_in)

    if any(isnan(corrs_in))
        error('Data contains nans (%d)!', tsk_idx)
    end

    cfg             = [];
    cfg.guess_rate  = guess_rate; % vector
    % cfg.guess_rate  = guess_rate(2); % vector
    cfg.peak        = []; % use default (pmax = 105% of max corrs)
    % cfg.peak        = [nan, nan, corr_clean_speech(sub_idx, con_idx, sens_idx)]; % use ceiling
    % cfg.peak        = corr_clean_speech(sub_idx, con_idx, sens_idx); % fix ceiling
    cfg.midpoint    = -9.8; 
    cfg.n_fits      = n_fits;
    cfg.n_best      = n_best;
    cfg.subsampling = false;
    [fitObj, gof, rsq_store, threshold_store, all_fits_params] = fit_psychometric_function(cfg, snrs_in, corrs_in);

    % Add tangent on final data
    [zerocrossing, tangent_func] = fit_tangent(fitObj);

    % Store results
    %--------------
    tmp_orig_fitObj{tsk_idx}               = fitObj;
    tmp_orig_gof{tsk_idx}                  = gof;    
    tmp_orig_tangent_func{tsk_idx}         = tangent_func;
    tmp_orig_psyfunc_threshold(tsk_idx, :) = [fitObj.m, fitObj(fitObj.m)];
    tmp_orig_tangent_threshold(tsk_idx, :) = [zerocrossing, tangent_func(zerocrossing)];
    tmp_orig_all_fits_params{tsk_idx}      = all_fits_params;
    tmp_orig_rsquared(tsk_idx, :)          = rsq_store;
    tmp_orig_thresholds(tsk_idx, :)        = threshold_store;

    % 2. Fit based on distribution of sorted data
    %----------------------------------------------------------------------
    corrs_in = distribution4fit_sorted{tsk_idx}(: , snr_map);
    snrs_in  = repmat(snrs4fit, size(corrs_in, 1), 1);

    cfg             = [];
    cfg.guess_rate  = guess_rate; % vector
    % cfg.guess_rate  = guess_rate(2); 
    cfg.peak        = []; % use default (pmax = 105% of max corrs)
    % cfg.peak        = [nan, nan, corr_clean_speech(sub_idx, con_idx, sens_idx)]; % use ceiling
    % cfg.peak        = corr_clean_speech(sub_idx, con_idx, sens_idx); % fix ceiling
    cfg.midpoint    = -9.8; 
    cfg.n_fits      = n_fits;
    cfg.n_best      = n_best;
    cfg.subsampling = false;
    [fitObj, gof, rsq_store, threshold_store, all_fits_params] = fit_psychometric_function(cfg, snrs_in, corrs_in);

    % Add tangent on final data
    [zerocrossing, tangent_func] = fit_tangent(fitObj);

    % Store results
    %--------------
    tmp_dist_fitObj{tsk_idx}               = fitObj;
    tmp_dist_gof{tsk_idx}                  = gof;    
    tmp_dist_tangent_func{tsk_idx}         = tangent_func;
    tmp_dist_psyfunc_threshold(tsk_idx, :) = [fitObj.m, fitObj(fitObj.m)];
    tmp_dist_tangent_threshold(tsk_idx, :) = [zerocrossing, tangent_func(zerocrossing)];
    tmp_dist_all_fits_params{tsk_idx}      = all_fits_params;
    tmp_dist_rsquared(tsk_idx, :)          = rsq_store;
    tmp_dist_thresholds(tsk_idx, :)        = threshold_store;

    % 3. Fit based on distribution of sorted data and subset
    %----------------------------------------------------------------------
    corrs_in = distribution4fit_sorted{tsk_idx}(: , snr_map);
    snrs_in  = repmat(snrs4fit, size(corrs_in, 1), 1);
    
    cfg                        = [];
    cfg.guess_rate             = guess_rate; % vector
    % cfg.guess_rate             = guess_rate(2); 
    cfg.peak                   = []; % use default (pmax = 105% of max corrs)
    % cfg.peak                   = [nan, nan, corr_clean_speech(sub_idx, con_idx, sens_idx)]; % use ceiling
    % cfg.peak                   = corr_clean_speech(sub_idx, con_idx, sens_idx); % fix ceiling
    cfg.midpoint               = -9.8; 
    cfg.n_fits                 = n_fits;
    cfg.n_best                 = n_best;
    cfg.subsampling            = true;
    cfg.subsampling_subsetsize = subsampling_subsetsize; % (10%)
    [fitObj, gof, rsq_store, threshold_store, all_fits_params] = fit_psychometric_function(cfg, snrs_in, corrs_in);

    % Add tangent on final data
    [zerocrossing, tangent_func] = fit_tangent(fitObj);

    % Store results
    %--------------
    tmp_subset_fitObj{tsk_idx}               = fitObj;
    tmp_subset_gof{tsk_idx}                  = gof;    
    tmp_subset_tangent_func{tsk_idx}         = tangent_func;
    tmp_subset_psyfunc_threshold(tsk_idx, :) = [fitObj.m, fitObj(fitObj.m)];
    tmp_subset_tangent_threshold(tsk_idx, :) = [zerocrossing, tangent_func(zerocrossing)];
    tmp_subset_all_fits_params{tsk_idx}      = all_fits_params;
    tmp_subset_rsquared(tsk_idx, :)          = rsq_store;
    tmp_subset_thresholds(tsk_idx, :)        = threshold_store;

    % Send update to the DataQueue
    %----------------------------------------------------------------------
    send(q, tsk_idx);

end
fprintf('All fits computed.\n');

% Reconstruct the results struct
%-------------------------------
% Original
results_fit.orig.fitObj            = tmp_orig_fitObj;
results_fit.orig.gof               = tmp_orig_gof;
results_fit.orig.tangent_func      = tmp_orig_tangent_func;
results_fit.orig.psyfunc_threshold = tmp_orig_psyfunc_threshold;
results_fit.orig.tangent_threshold = tmp_orig_tangent_threshold;
results_fit.orig.all_fits_params   = tmp_orig_all_fits_params;
results_fit.orig.rsquared          = tmp_orig_rsquared;
results_fit.orig.thresholds        = tmp_orig_thresholds; 

% Dist
results_fit.dist.fitObj            = tmp_dist_fitObj;
results_fit.dist.gof               = tmp_dist_gof;
results_fit.dist.tangent_func      = tmp_dist_tangent_func;
results_fit.dist.psyfunc_threshold = tmp_dist_psyfunc_threshold;
results_fit.dist.tangent_threshold = tmp_dist_tangent_threshold;
results_fit.dist.all_fits_params   = tmp_dist_all_fits_params;
results_fit.dist.rsquared          = tmp_dist_rsquared;
results_fit.dist.thresholds        = tmp_dist_thresholds;
% Subset
results_fit.subset.fitObj            = tmp_subset_fitObj;
results_fit.subset.gof               = tmp_subset_gof;
results_fit.subset.tangent_func      = tmp_subset_tangent_func;
results_fit.subset.psyfunc_threshold = tmp_subset_psyfunc_threshold;
results_fit.subset.tangent_threshold = tmp_subset_tangent_threshold;
results_fit.subset.all_fits_params   = tmp_subset_all_fits_params;
results_fit.subset.rsquared          = tmp_subset_rsquared;
results_fit.subset.thresholds        = tmp_subset_thresholds; 

% Cleanup
%--------
delete(gcp('nocreate')); % Close the parallel pool if it's running
clear distribution4fit_sorted data4fit_sorted_orig tmp_orig_* tmp_dist_* tmp_sub_*

% Reshape results into 3D (subjects x conditions x sensors)
%--------------------------------------------------------------------------
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};
    
    % Pre-allocate the 3D containers
    results_3D.fitObj            = cell(n_subj, n_cond, n_sens);
    results_3D.gof               = cell(n_subj, n_cond, n_sens);
    results_3D.tangent_func      = cell(n_subj, n_cond, n_sens);
    results_3D.psyfunc_threshold = nan(n_subj, n_cond, n_sens, 2); % thresholds
    results_3D.tangent_threshold = nan(n_subj, n_cond, n_sens, 2); % thresholds
    results_3D.rsquared_final    = nan(n_subj, n_cond, n_sens); 
    % Store Model Iterations
    results_3D.all_fits_params   = cell(n_subj, n_cond, n_sens);
    results_3D.rsquared          = nan(n_subj, n_cond, n_sens, n_fits);
    results_3D.thresholds        = nan(n_subj, n_cond, n_sens, n_fits);    

    % Map linear task indices to 3D indices
    for tsk_idx = 1:n_tasks
        sub_idx  = task_list(tsk_idx, 1); 
        con_idx  = task_list(tsk_idx, 2); 
        sens_idx = task_list(tsk_idx, 3); 
        
        % Transfer objects
        results_3D.fitObj{sub_idx, con_idx, sens_idx}               = results_fit.(field).fitObj{tsk_idx};
        results_3D.gof{sub_idx, con_idx, sens_idx}                  = results_fit.(field).gof{tsk_idx};
        results_3D.tangent_func{sub_idx, con_idx, sens_idx}         = results_fit.(field).tangent_func{tsk_idx};
        results_3D.psyfunc_threshold(sub_idx, con_idx, sens_idx, :) = results_fit.(field).psyfunc_threshold(tsk_idx, :);
        results_3D.tangent_threshold(sub_idx, con_idx, sens_idx, :) = results_fit.(field).tangent_threshold(tsk_idx, :);
        results_3D.all_fits_params{sub_idx, con_idx, sens_idx}      = results_fit.(field).all_fits_params{tsk_idx};
        results_3D.rsquared(sub_idx, con_idx, sens_idx, :)          = results_fit.(field).rsquared(tsk_idx, :);
        results_3D.thresholds(sub_idx, con_idx, sens_idx, :)        = results_fit.(field).thresholds(tsk_idx, :);
      
        % Extract final R-squared from GoF struct if available
        if ~isempty(results_fit.(field).gof{tsk_idx})
            results_3D.rsquared_final(sub_idx , con_idx ,sens_idx) = results_fit.(field).gof{tsk_idx}.rsquare;
        end
    end
    
    % Replace linear field with 3D struct 
    results_fit.(field) = results_3D;
    clear results_3D; 
end
fprintf('Reshaping complete.\n');

% Add Statistic and compute data for plotting
%--------------------------------------------------------------------------
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};
    
    % Compute std across fits
    results_fit.(field).thresholds_std = std(results_fit.(field).thresholds, [], 4, 'omitnan'); 
end

% Add validitiy check for fits
%--------------------------------------------------------------------------
goodness_of_data = struct();

% R-squared threshold
%--------------------
rsquare_threshold = 0.5;

for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};

    rsquare_matrix                  = cellfun(@(x) x.rsquare, results_fit.(field).gof , 'UniformOutput', true);
    fit_validity_rsquare            = false(n_subj, n_cond, n_sens);
    valid_idx                       = rsquare_matrix > rsquare_threshold;
    fit_validity_rsquare(valid_idx) = true;
    % Store
    goodness_of_data.(field).fit_validity_rsquare = fit_validity_rsquare;
    fprintf('Amount of valid data given r-squared after fit: %.1f%%.\n', 100*sum(fit_validity_rsquare, "all")/n_tasks);
    clear valid_idx rsquare_matrix fit_validity_rsquare
end

% SRT_neuro range
%----------------
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};

    threshold_matrix                  = squeeze(results_fit.(field).psyfunc_threshold(:, :, :, 1));
    fit_validity_srt_neuro            = false(n_subj, n_cond, n_sens);
    valid_idx                         = (threshold_matrix >= -30) & (threshold_matrix <= 0);
    fit_validity_srt_neuro(valid_idx) = true;
    % Store
    goodness_of_data.(field).fit_validity_srt_neuro = fit_validity_srt_neuro;
    fprintf('Amount of valid data given estimated threshold after fit: %.1f%%.\n', 100*sum(fit_validity_srt_neuro, "all")/n_tasks);
    clear threshold_matrix valid_idx fit_validity_srt_neuro
end

% Add fit_validity monotonicity for each fittype
%-----------------------------------------------
% Same for all fields
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};
    goodness_of_data.(field).fit_validity_monotonicity = fit_validity_monotonicity;
end

%% Compute Inter-Sensor Consistency for Estimated Thresholds
%--------------------------------------------------------------------------
% 1. QUALITY CONTROL: Filters data via GoF (R², monotonicity, boundaries) 
%    and removes spurious thresholds via median-based outlier detection.
%
% 2. BEHAVIORAL ALIGNMENT: Validates neural SRTs against behavioral ground 
%    truth using Pearson's r and error metrics (Bias, STD, RMSE).
%
% 3. SENSOR RELIABILITY: Evaluates cross-modal consistency (MEG vs. EEG) 
%    through pairwise correlation and linear regression (slope/intercept).
%
% 4. ERROR CONTROL: Applies FDR (Benjamini-Hochberg) across conditions 
%    and sensors to correct for multiple comparisons.
%--------------------------------------------------------------------------

% Enable additional outlier removal
%----------------------------------
remove_outlier = true; % true OR false

% Initialize data structure
%--------------------------
stats_srt_comparisons = struct();
for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};

    % Between sensor and behavioral SRT
    %----------------------------------
    stats_srt_comparisons.(field).intra_sensor.r          = nan(n_cond, n_sens_comb);
    stats_srt_comparisons.(field).intra_sensor.p          = nan(n_cond, n_sens_comb);
    % Save applied mask 
    stats_srt_comparisons.(field).intra_sensor.mask       = false(n_subj, n_cond, n_sens_comb);
    % Save comparison metrics
    stats_srt_comparisons.(field).intra_sensor.difference = nan(n_subj, n_cond, n_sens);
    stats_srt_comparisons.(field).intra_sensor.mean       = nan(n_cond, n_sens);
    stats_srt_comparisons.(field).intra_sensor.median     = nan(n_cond, n_sens);
    stats_srt_comparisons.(field).intra_sensor.rmse       = nan(n_cond, n_sens);
    stats_srt_comparisons.(field).intra_sensor.std        = nan(n_cond, n_sens);

    % Between sensors
    %----------------
    stats_srt_comparisons.(field).inter_sensor.r         = nan(n_cond, n_sens_comb);
    stats_srt_comparisons.(field).inter_sensor.p         = nan(n_cond, n_sens_comb);
    stats_srt_comparisons.(field).inter_sensor.slope     = nan(n_cond, n_sens_comb); 
    stats_srt_comparisons.(field).inter_sensor.slope_se  = nan(n_cond, n_sens_comb); 
    stats_srt_comparisons.(field).inter_sensor.intercept = nan(n_cond, n_sens_comb);
    % Save applied mask 
    stats_srt_comparisons.(field).inter_sensor.mask      = false(n_subj, n_cond, n_sens_comb);

end

gof_options = {'rsquare','srt_neuro','monotonicity'};
% gof_options = {};

for fn_idx = 1:numel(fields_fit)
    field = fields_fit{fn_idx};

    % Combine data validity and outlier rejection
    %----------------------------------------------------------------------
    % Select options included to be considered a good fit: 
    % - monotonicity: correlation increases with SNR
    % - rsquare: value must be below threshold
    % - srt_neuro: estimated thresholds not too close to boundaries

    is_good_data = true(n_subj, n_cond, n_sens);
    for fn_idx2 = 1:numel(gof_options)
        is_good_data = and(is_good_data, goodness_of_data.(field).(sprintf('fit_validity_%s', gof_options{fn_idx2})));
    end
    fprintf('Amount of good data for analysis: %.1f%%.\n', 100*sum(is_good_data(:), "all")/n_tasks);
 
    % Generate outlier mask and merge with mask for good fits
    %--------------------------------------------------------
    outlier_mask = false(n_subj, n_cond, n_sens);
    
    % Create outlier mask
    for con_idx = 1:n_cond
        % srt_beh = srts_beh(:,con_idx);

        for sens_idx = 1:n_sens
            srt_neuro = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, sens_idx, 1));

            % Apply masks: Only good fits and outlier removal
            %------------------------------------------------
            if remove_outlier
                % 1D case - only SRT neuro
                mask = isoutlier(srt_neuro); 

                % Detects outliers based on the 2D distribution as a whole
                % distances    = mahal([srt_beh,srt_neuro],[srt_beh,srt_neuro]);
                % For 2D data (df=2), p < 0.05 is a common threshold
                % threshold    = chi2inv(0.95, 2);
                % outlier_mask = distances > threshold;

            else
                mask = false(size(srt_neuro));
            end

            outlier_mask(:, con_idx, sens_idx) = mask;
            clear mask srt_neuro

        end
        clear srt_beh
    end

    % Merge and remove bad fits
    %--------------------------
    is_good_data = is_good_data & ~outlier_mask;

    % Save mask
    stats_srt_comparisons.(field).intra_sensor.mask = is_good_data;

    for con_idx = 1:n_cond

        % Within sensor - Comparison with SRTbeh
        %------------------------------------------------------------------
        for sens_idx = 1:n_sens

            % Data Selection
            x_all = srts_beh(:, con_idx);
            y_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, sens_idx, 1));
            
            % Apply mask
            mask = squeeze(is_good_data(:, con_idx, sens_idx)) ;
     
            % Filter valid data for stats
            x_valid = x_all(mask);
            y_valid = y_all(mask);
           
            % Correlation
            [r_val, p_val] = corr(x_valid, y_valid,'Type','Pearson');
            stats_srt_comparisons.(field).intra_sensor.r(con_idx, sens_idx) = r_val;
            stats_srt_comparisons.(field).intra_sensor.p(con_idx, sens_idx) = p_val;

            % Compute difference metrics
            %---------------------------    
            difference = x_all - y_all;
            stats_srt_comparisons.(field).intra_sensor.difference(:, con_idx, sens_idx) = difference;
         
            % Compute Statistics (only on good data)
            stats_srt_comparisons.(field).intra_sensor.mean(con_idx, sens_idx)   = mean(difference(mask), 'omitnan');
            stats_srt_comparisons.(field).intra_sensor.median(con_idx, sens_idx) = median(difference(mask), 'omitnan');
            stats_srt_comparisons.(field).intra_sensor.rmse(con_idx, sens_idx)   = std(difference(mask), 'omitnan');
            stats_srt_comparisons.(field).intra_sensor.std(con_idx, sens_idx)    = sqrt(mean(difference(mask).^2, 'omitnan'));

            clear x_all y_all x_valid y_valid r_val p_val 
        end % sensors

        % Between sensors
        %------------------------------------------------------------------
        for sc_idx = 1:n_sens_comb
            idx1 = sens_comb(sc_idx,1);
            idx2 = sens_comb(sc_idx,2);
    
            % Data Selection
            x_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, idx1, 1));
            y_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, idx2, 1));
            
            % Apply mask
            mask = squeeze(is_good_data(:, con_idx, idx1)) & squeeze(is_good_data(:, con_idx, idx2));
            stats_srt_comparisons.(field).inter_sensor.mask(:, con_idx, sc_idx) = mask;
    
            % Filter valid data for stats
            x_valid = x_all(mask);
            y_valid = y_all(mask);
           
            % Correlation
            [r_val, p_val] = corr(x_valid,y_valid,'Type','Pearson');
            stats_srt_comparisons.(field).inter_sensor.r(con_idx,sc_idx) = r_val;
            stats_srt_comparisons.(field).inter_sensor.p(con_idx,sc_idx) = p_val;
    
            % Add linear regression 
            mdl       = fitlm(x_valid,y_valid);
            intercept = mdl.Coefficients.Estimate(1);
            slope     = mdl.Coefficients.Estimate(2);
            slope_se  = mdl.Coefficients.SE(2);
            stats_srt_comparisons.(field).inter_sensor.intercept(con_idx,sc_idx) = intercept;
            stats_srt_comparisons.(field).inter_sensor.slope(con_idx,sc_idx)     = slope;
            stats_srt_comparisons.(field).inter_sensor.slope_se(con_idx,sc_idx)  = slope_se;
    
            clear x_all y_all x_valid y_valid r_val p_val mdl intercept slope slope_se
        end % sensors
    end % conditions
end % fields

% Apply FDR on selected conditions 
%---------------------------------
for fn_idx = 1:numel(fields_fit)
    field   = fields_fit{fn_idx};
    dim_idx = 1; % position of conditions argument

    [stats_corrected, n_corrected]                           = apply_multiple_comparison_correction(stats_srt_comparisons.(field).intra_sensor.p, mcp_method, mcp_scope, dim_idx);
    stats_srt_comparisons.(field).intra_sensor.p_adj         = stats_corrected;
    stats_srt_comparisons.(field).intra_sensor.p_adj_n_tests = n_corrected;

    [stats_corrected, n_corrected]                           = apply_multiple_comparison_correction(stats_srt_comparisons.(field).inter_sensor.p, mcp_method, mcp_scope, dim_idx);
    stats_srt_comparisons.(field).inter_sensor.p_adj         = stats_corrected;
    stats_srt_comparisons.(field).inter_sensor.p_adj_n_tests = n_corrected;

    clear stats_corrected n_corrected
end
fprintf('Statistic computed.\n');

%% Compute Evaluation Metrics
%--------------------------------------------------------------------------

% only perform for original data
field = 'orig';

% Import definition of a good fit 
%--------------------------------
is_good_data = stats_srt_comparisons.(field).intra_sensor.mask;

eval_labels = {'monotonicity_comparison', 'monotonicity_corr', 'weighted_monotonocity_corr'};

% Setup and Pre-allocation 
eval_metrics = struct();

for fn_idx = 1:numel(eval_labels)
    eval_metrics.(eval_labels{fn_idx}) = nan(n_subj, n_cond, n_sens);
end

eval_metrics.('gof_binary') = is_good_data;
eval_metrics.('gof_value')  = results_fit.(field).rsquared_final;
clear is_good_data

fprintf('Evaluation Metrics "gof_binary" and "gof_value" computed.\n');

% Append Monotonicity Measures
%--------------------------------------------------------------------------
for sub_idx = 1:n_subj % Loop over subjects
    snr_map   = find(sub_snr_indices(sub_idx, :));
    snrs4comp = snrs(sub_idx, snr_map);

    for con_idx = 1:n_cond % Loop over conditions
        for sens_idx = 1:n_sens % Loop over sensors

            corr4comp = squeeze(corr_vals.('sorted_orig').mean(sub_idx, con_idx, sens_idx, snr_map));
            corr4comp = inv_fisher_z_func(corr4comp);

            % 1.) Neighboring Monotonicity Score
            %-----------------------------------
            monotonic_steps = 0;
            total_steps     = length(corr4comp) - 1; % There are N-1 steps to compare
            
            for i = 1:total_steps
                % Check if accuracy at step i+1 is greater than at step i
                if corr4comp(i) < corr4comp(i+1)
                    monotonic_steps = monotonic_steps + 1;
                end
            end
            score = monotonic_steps / total_steps;
    
            eval_metrics.('monotonicity_comparison')(sub_idx, con_idx, sens_idx) = score*100; % in percent

            % 2.) Spearman's Rank Correlation 
            %--------------------------------
            [rho, ~] = corr(snrs4comp(:), corr4comp(:), 'Type', 'Spearman');
    
            eval_metrics.('monotonicity_corr')(sub_idx, con_idx, sens_idx) = rho;    

            % 3.) Spearman's Rank Correlation weighted with amplitude
            %--------------------------------------------------------
            [rho, ~] = corr(snrs4comp(:), corr4comp(:), 'Type', 'Spearman');
    
            % Clamp negative correlations to 0
            range_val = abs(max(corr4comp(:)) - max([0, min(corr4comp(:))])); % always positive

            eval_metrics.('weighted_monotonicity_corr')(sub_idx, con_idx, sens_idx) = rho*range_val;
    
        end % sensors
    end % conditions
end % subjects

fprintf('Evaluation Metrics computed.\n');

%% Visualize Evaluation Metrics
%--------------------------------------------------------------------------

% Choose metric for visualization
% metric2plot = 'gof_binary';
% metric2plot = 'gof_value';
% metric2plot = 'monotonicity_comparison';
% metric2plot = 'monotonicity_corr';
% metric2plot = 'weighted_monotonicity_corr';

% Plotting Parameters 
metric2plot         = 'weighted_monotonicity_corr'; %'weighted_monotonicity_corr'; % 'gof_binary', 'monotonicity_corr', etc.
tickFontSize        = 13; % Font size for tick labels
labelFontSize       = 13; % Font size for axis labels and titles
useFisherZTransform = true; % Only applies to 'monotonicity_corr'

% Switch for Condition Pooling
poolOnlySessions    = true; % true: pool only conditions in list below | false: pool all conditions
sessionConditions   = {'ses-01', 'ses-02'}; % Conditions to pool if poolOnlySessions is true

% Data Preparation 
%--------------------------------------------------------------------------
try
    data = eval_metrics.(metric2plot);
catch
    error('The metric "%s" does not exist in the eval_metrics struct.', metric2plot);
end

% Define tick positions
subj_ticks = 1:n_subj;
cond_ticks = 1:n_cond;
sens_ticks = 1:n_sens;

% Set Plotting Parameters based on Metric Type 
%---------------------------------------------

switch metric2plot
    case 'gof_binary'
        % Calculate percentage
        pool_func_1D     = @(x, dims) squeeze(mean(x, dims, 'omitnan')) * 100;
        pool_func_2D     = @(x, dim) squeeze(mean(x, dim, 'omitnan')) * 100;
        y_label_text     = 'Percentage (%)';
        cbar_label_text  = 'Percentage (%)';
        bar_label_format = '%.1f%%'; % Format as "85.0%"
        y_lim_padding    = [0, 110]; % Fixed 0-110% range
        clim_range       = [0, 100]; % Fixed range for percentages

    case 'monotonicity_comparison'
        % Data is already 0-100. Average the percentages.
        pool_func_1D     = @(x, dims) squeeze(mean(x, dims, 'omitnan'));
        pool_func_2D     = @(x, dim) squeeze(mean(x, dim, 'omitnan'));
        y_label_text     = 'Mean Percentage (%)';
        cbar_label_text  = 'Mean Percentage (%)';
        bar_label_format = '%.1f%%'; % Format as "85.0%"
        y_lim_padding    = [0, 110]; % Fixed 0-110% range
        clim_range       = [0, 100]; % Fixed range for percentages

    case 'monotonicity_corr'
 
        if useFisherZTransform
            % Use Fisher z-transformation for pooling
            % Clip data to avoid Inf for values of 1 or -1
            safe_data       = max(min(data, 0.99999), -0.99999); % Clip data
            pool_func_1D    = @(x, dims) tanh(squeeze(mean(atanh(x), dims, 'omitnan')));
            pool_func_2D    = @(x, dim) tanh(squeeze(mean(atanh(x), dim, 'omitnan')));
            y_label_text    = 'Mean Rho (Fisher-z Average)';
            cbar_label_text = 'Mean Rho (Fisher-z Average)';
            data            = safe_data; % Use the clipped data for pooling
        else
            % Use simple averaging
            pool_func_1D    = @(x, dims) squeeze(mean(x, dims, 'omitnan'));
            pool_func_2D    = @(x, dim) squeeze(mean(x, dim, 'omitnan'));
            y_label_text    = 'Mean Rho (Simple Average)';
            cbar_label_text = 'Mean Rho (Simple Average)';
        end
        bar_label_format = '%.2f'; 
        y_lim_padding    = 'auto'; 
        clim_range       = [];

    case 'weighted_monotonicity_corr'
        pool_func_1D     = @(x, dims) squeeze(mean(x, dims, 'omitnan'));
        pool_func_2D     = @(x, dim) squeeze(mean(x, dim, 'omitnan'));
        y_label_text     = 'Average Metric Score';
        cbar_label_text  = 'Average Metric Score';
        bar_label_format = '%.2f'; 
        y_lim_padding    = 'auto'; 
        clim_range       = [];

    otherwise % This covers 'gof_value' and any others
        % Data is a simple float. Calculate simple mean.
        pool_func_1D     = @(x, dims) squeeze(mean(x, dims, 'omitnan'));
        pool_func_2D     = @(x, dim) squeeze(mean(x, dim, 'omitnan'));
        y_label_text     = 'Mean Value';
        cbar_label_text  = 'Mean Value';
        bar_label_format = '%.2f'; 
        y_lim_padding    = 'auto';
        clim_range       = [];
end

% Create Data Subset for Selective Pooling
%-----------------------------------------
pooling_title_suffix = ''; % This will be added to titles if we subset
if poolOnlySessions
    % Find indices of session-only conditions
    % (This assumes 'conditions' is a cell array of strings)
    sessionIdx = ismember(conditions, sessionConditions);
    
    if ~any(sessionIdx)
        warning('poolOnlySessions is true, but no conditions matched sessionConditions. Pooling over ALL conditions.');
        data_for_cond_pooling = data;
    else
        % Create a subset of the data containing only the specified sessions
        data_for_cond_pooling = data(:, sessionIdx, :);
        pooling_title_suffix  = 'Sessions 1/2'; % Update title suffix
    end
else
    % Use all data for pooling
    data_for_cond_pooling = data;
    pooling_title_suffix  = 'all';
end

% Calculate All 6 Data Views 
%---------------------------
% Plots that show all conditions (use original 'data') 
data_cond      = pool_func_1D(data, [1 3]); % Main Effect: Conditions
data_cond_sens = pool_func_2D(data, 1);     % Interaction: Conditions x Sensors / Pool over Subjects
data_subj_cond = pool_func_2D(data, 3);     % Interaction: Subjects x Conditions / Pool over Conditions

% Plots that pool ACROSS conditions (use 'data_for_cond_pooling') 
data_subj      = pool_func_1D(data_for_cond_pooling, [2 3]); % Main Effect: Subjects
data_sens      = pool_func_1D(data_for_cond_pooling, [1 2]); % Main Effect: Sensors
data_subj_sens = pool_func_2D(data_for_cond_pooling, 2);     % Interaction: Subjects x Sensors / Pool over Sensors

% Set Shared Color Limits 
%------------------------
if isempty(clim_range) 
    % Find the global min/max across all 3 heatmap datasets
    globalMin = min([data_cond_sens(:); data_subj_sens(:); data_subj_cond(:)]);
    globalMax = max([data_cond_sens(:); data_subj_sens(:); data_subj_cond(:)]);
    
    % Add a small buffer if min and max are the same
    if globalMin == globalMax
        globalMin = globalMin - 0.1;
        globalMax = globalMax + 0.1;
    end
    
    clim_range = [globalMin, globalMax];
end

% Plotting (2x3 Layout)
%--------------------------------------------------------------------------
figure('Name', sprintf('Visualization of Metric: %s / Pooled Conditions (%s)', strrep(metric2plot,'_','-'), pooling_title_suffix), 'color', 'w');
tl = tiledlayout(2, 3, 'TileSpacing', 'compact', 'Padding', 'loose'); 

% Add a main title for the entire figure
% sgtitle(sprintf('Visualization of Metric: %s', strrep(metric2plot,'_','-')), 'FontSize', 14, 'FontWeight', 'bold');

% Row 1: Interactions (2D Heatmaps) 
%----------------------------------

% Tile 1: Conditions x Sensors
ax1 = nexttile(1);
imagesc(ax1, data_cond_sens);
title(ax1, {'Interaction: Conditions x Sensors', '(Pooled Subjects)'}, 'FontSize', labelFontSize, 'Interpreter', 'latex');
xlabel(ax1, 'Sensors', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax1, 'Conditions', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax1, sens_ticks); 
xticklabels(ax1, sensor_labels);
yticks(ax1, cond_ticks); 
yticklabels(ax1, conditions);
cb1 = colorbar(ax1); 
cb1.TickLabelInterpreter = 'latex';
ylabel(cb1, cbar_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
axis(ax1, 'square');
clim(ax1, clim_range);

% Manual Grid 1
ax1.FontSize             = tickFontSize;
ax1.TickLabelInterpreter = 'latex';
ax1.TickLength           = [0 0];
ax1.XGrid                = 'off';
ax1.YGrid                = 'off';
xline(ax1, 0.5:1:n_sens+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);
yline(ax1, 0.5:1:n_cond+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);

% Tile 2: Subjects x Sensors
ax2 = nexttile(2);
imagesc(ax2, data_subj_sens);
title(ax2, {'Interaction: Subjects x Sensors', '(Pooled Conditions)'}, 'FontSize', labelFontSize, 'Interpreter', 'latex');
xlabel(ax2, 'Sensors', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax2, 'Subjects', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax2, sens_ticks); 
xticklabels(ax2, sensor_labels);
yticks(ax2, subj_ticks); 
yticklabels(ax2, subjectnames);
cb2 = colorbar(ax2); 
cb2.TickLabelInterpreter = 'latex';
ylabel(cb2, cbar_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
axis(ax2, 'square');
clim(ax2, clim_range);

% Manual Grid 2
ax2.FontSize             = tickFontSize;
ax2.TickLabelInterpreter = 'latex';
ax2.TickLength           = [0 0];
ax2.XGrid                = 'off'; 
ax2.YGrid                = 'off';
xline(ax2, 0.5:1:n_sens+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);
yline(ax2, 0.5:1:n_subj+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);

% Tile 3: Subjects x Conditions
ax3 = nexttile(3);
imagesc(ax3, data_subj_cond);
title(ax3, {'Interaction: Subjects x Conditions', '(Pooled Sensors)'}, 'FontSize', labelFontSize, 'Interpreter', 'latex');
xlabel(ax3, 'Conditions', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax3, 'Subjects', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax3, cond_ticks); 
xticklabels(ax3, conditions); 
yticks(ax3, subj_ticks); 
yticklabels(ax3, subjectnames);
cb3 = colorbar(ax3); 
cb3.TickLabelInterpreter = 'latex';
ylabel(cb3, cbar_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
axis(ax3, 'square');
clim(ax3, clim_range);

% Manual Grid 3
ax3.FontSize             = tickFontSize;
ax3.TickLabelInterpreter = 'latex';
ax3.TickLength           = [0 0];
ax3.XGrid                = 'off'; 
ax3.YGrid                = 'off';
xline(ax3, 0.5:1:n_cond+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);
yline(ax3, 0.5:1:n_subj+0.5, 'Color', [0.1 0.1 0.1], 'Alpha', 1);

% Row 2: Main Effects (1D Bar Plots) 
%-----------------------------------
ax4 = nexttile(4);
bar(ax4, data_subj);
title(ax4, {'Main Effect: Subjects', '(Pooled Conditions \& Sensors)'}, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xlabel(ax4, 'Subjects', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax4, y_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax4, subj_ticks); 
xticklabels(ax4, subjectnames); 
xtickangle(ax4, 45);
xlim(ax4, [0.5, n_subj + 0.5]); 
grid on;
labels = arrayfun(@(v) sprintf(bar_label_format, v), data_subj, 'UniformOutput', false);
text(ax4, subj_ticks, data_subj, labels, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8, 'Color', 'k', 'Interpreter', 'latex'); % tickFontSize
set_bar_ylim(ax4, data_subj, y_lim_padding); 
ax4.TickLabelInterpreter = 'latex';
ax4.FontSize             = tickFontSize;

ax5 = nexttile(5);
bar(ax5, data_cond);
title(ax5, {'Main Effect: Conditions', '(Pooled Subjects \& Sensors)'}, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xlabel(ax5, 'Conditions', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax5, y_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax5, cond_ticks); 
xticklabels(ax5, conditions); 
xlim(ax5, [0.5, n_cond + 0.5]); 
grid on;
labels = arrayfun(@(v) sprintf(bar_label_format, v), data_cond, 'UniformOutput', false);
text(ax5, cond_ticks, data_cond, labels, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', tickFontSize, 'Color', 'k', 'Interpreter', 'latex');
set_bar_ylim(ax5, data_cond, y_lim_padding); 
ax5.TickLabelInterpreter = 'latex';
ax5.FontSize             = tickFontSize;

ax6 = nexttile(6);
bar(ax6, data_sens);
title(ax6, {'Main Effect: Sensors', '(Pooled Subjects \& Conditions)'}, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xlabel(ax6, 'Sensors', 'FontSize', labelFontSize, 'FontWeight', 'bold', 'FontWeight', 'bold', 'Interpreter', 'latex'); 
ylabel(ax6, y_label_text, 'FontSize', labelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
xticks(ax6, sens_ticks); 
xticklabels(ax6, sensor_labels); 
xlim(ax6, [0.5, n_sens + 0.5]); 
grid on;
labels = arrayfun(@(v) sprintf(bar_label_format, v), data_sens, 'UniformOutput', false);
text(ax6, sens_ticks, data_sens, labels, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', tickFontSize, 'Color', 'k', 'Interpreter', 'latex');
set_bar_ylim(ax6, data_sens, y_lim_padding);
ax6.TickLabelInterpreter = 'latex';
ax6.FontSize             = tickFontSize;

%% Correlation vs. SNR and Intelligibility
%--------------------------------------------------------------------------
% All control conditions are colored in red
% Percentiles in lower plot is based on control conditions

% User Selections - only a single condition possible
conditions2plot   = 'ses-pooled';
datatypes_to_plot = {'control_condition', 'sorted_orig'}; % (publication)

% Find Data and Calculate Axis Limits 
%------------------------------------
con_idx = ismember(conditions, conditions2plot);

% Aggregate all relevant data to calculate global axis limits
n_datatypes = numel(datatypes_to_plot);
all_data    = cell(1,n_datatypes);

for dt_idx = 1:numel(datatypes_to_plot)
    field            = datatypes_to_plot{dt_idx};
    if strcmp(field, 'control_condition')
        % corrs_data = stats_control_contrasts.mean(:, con_idx, :, :);
        corrs_data = stats_control_contrasts.mean(:, :, :, :); % same for all sessions
    else
        % corrs_data = corr_vals.(field).mean(:, con_idx, :, :); 
        corrs_data = corr_vals.(field).mean(:, :, :, :);  % same for all sessions
    end
    all_data{dt_idx} = inv_fisher_z_func(corrs_data(:));
end
y_min    = min([all_data{:}],[],"all"); 
y_max    = max([all_data{:}],[],"all");
ylim_min = y_min - 0.05 * (y_max - y_min);
ylim_max = y_max + 0.1 * (y_max - y_min);

x_min    = min(snrs,[],"all"); 
x_max    = max(snrs,[],"all"); 
xlim_min = x_min - 0.1 * (x_max - x_min);
xlim_max = x_max + 0.1 * (x_max - x_min);

% Plot data
%--------------------------------------------------------------------------
snrs_data = snrs(:);

% Define font sizes for plot elements
titleFontSize     = 24; % Title for each individual subplot
axisLabelFontSize = 20; % X and Y axis labels (e.g., 'SNR / dB')
tickLabelFontSize = 20; % The numbers on the axes (e.g., -20, -10, 0)
legendFontSize    = 18; % Legend text
textBoxFontSize   = 18; % The Spearman correlation text box
markerSize        = 30;

% Correct p-values manually
%--------------------------
% All Data
% p_control          = stats_control_contrasts.('sorted_orig').p_values_adj.group;
% [p_control_adj, ~] = apply_multiple_comparison_correction(p_control, 'bonferroni-holm', 'per-condition', 2);
% clear p_control

% Get all p-values and correct together
% SNR contrasts
if include_control_contrast
    p_values_snr     = stats_snr_contrasts.('sorted_orig').p_values.group; % conditions x sensors x snrs x snrs
    p_values_control = stats_control_contrasts.('sorted_orig').p_values.group; % conditions x sensors x snrs

    % Reshape Control to [3 x 3 x 6 x 1] to match SNR dimensions
    p_values_control_reshaped = reshape(p_values_control, [n_cond, n_sens, n_snrs_max, 1]);
    % Concatenate along the 4th dimension (the last '6' becomes '7')
    p_combined = cat(4, p_values_snr, p_values_control_reshaped); % is now [3 x 3 x 6 x 7]
    % Apply MCP-correction per condition: Inside each condition, all 3*6*7 = 126 values are treated as one family.
    [p_combined_adj, ~] = apply_multiple_comparison_correction(p_combined, 'bonferroni-holm', 'per-condition', 1);
    % Disentangle (Slice back into original shapes)
    p_snr_adj     = p_combined_adj(:, :, :, 1:n_snrs_max);
    p_control_adj = squeeze(p_combined_adj(:, :, :, end));
    clear p_values_snr p_values_control p_values_control_reshaped p_combined p_combined_adj p_snr_adj
end

% Define plotting aesthetics
if n_datatypes>1
    colors  = {[1,0,0], [0,0,1]}; % (publication) 'control_condition', 'sorted_orig' 
    markers = {'s','o'}; % (publication) 'control_condition', 'sorted_orig'
 
else
    colors = {'k'};
end

figure('color','white','Name', sprintf('Correlation vs. SNR and Intelligibility (%s)', conditions2plot),'WindowState', 'maximized');
tiledlayout(2, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');
% sgtitle(sprintf('Condition: %s / FDR corrected', conditions2plot), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');
plot_handles = gobjects(1, numel(datatypes_to_plot)); % Store handles for the legend

% Correlation vs. SNR
%--------------------
for sens_idx = 1:n_sens
    ax          = nexttile;
    ax.FontSize = tickLabelFontSize;
    ax.TickLabelInterpreter = 'latex';
    hold(ax, 'on');
    
    ptext_combined = {}; % Use a cell array for multi-line text
    ptext          = 'Spearman:';

    for dt_idx = 1:n_datatypes
        field = datatypes_to_plot{dt_idx};

        % Plot the aggregated data for this specific slice
        %-------------------------------------------------
        if strcmp(field, 'control_condition')
            corrs_data = squeeze(stats_control_contrasts.mean(:, con_idx, sens_idx, :));
        else
            corrs_data = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :)); 
        end
        corrs_data = inv_fisher_z_func(corrs_data(:));
        valid_idx  = ~isnan(corrs_data) & ~isnan(snrs_data);

        plot_handles(dt_idx) = scatter(snrs_data(valid_idx), corrs_data(valid_idx), ...
                                       markerSize, ... 
                                       'MarkerFaceColor', colors{dt_idx}, ...
                                       'MarkerEdgeColor', 'k', ...
                                       'MarkerFaceAlpha', 0.3, ... 
                                       'MarkerEdgeAlpha', 1, ...
                                       'Marker', markers{dt_idx});

        % Compute and display Correlation value
        %--------------------------------------
        if ~strcmp(field,'control_condition')
            r_spearman = stats_conditions.(field).snrs.r(con_idx, sens_idx);
            p_spearman = stats_conditions.(field).snrs.p_adj(con_idx, sens_idx);
            stars2plot = get_significance_stars(p_spearman);
    
            % Add correlation and p-value into plot 
            if strcmp(field,'sorted_orig')
                % ptext2add = sprintf('$\\circ \\ \\rho \\approx %.2f \\ [p_{adj} < 10^{%d}]$', r_spearman, ceil(log10(p_spearman)));
                ptext2add = sprintf('$\\circ \\ \\rho \\approx %.2f^{%-3s}$', r_spearman, stars2plot);
            elseif strcmp(field,'shuffled')
                % ptext2add = sprintf('$\\diamond \\ \\rho \\approx %.2f \\ [p_{adj} < 10^{%d}]$', r_spearman, ceil(log10(p_spearman)));
                ptext2add = sprintf('$\\diamond \\ \\rho \\approx %.2f^{%-3s}$', r_spearman, stars2plot);
            elseif strcmp(field,'mean_sentence')
                % ptext2add = sprintf('$\\triangleright \\ \\rho \\approx %.2f \\ [p_{adj} < 10^{%d}]$', r_spearman, ceil(log10(p_spearman)));
                ptext2add = sprintf('$\\triangleright \\ \\rho \\approx %.2f^{%-3s}$', r_spearman, stars2plot);
            end
            ptext = [ptext, {ptext2add}];
        end

    end % datatypes
    text(0.05, 0.95, ptext, ...
             'Units', 'normalized', ... % Position relative to the axes
             'VerticalAlignment', 'top', ...
             'HorizontalAlignment', 'left', ...
             'BackgroundColor', 'white', ...
             'EdgeColor', 'black', ...
             'Interpreter', 'latex', ...
             'FontSize', textBoxFontSize, ...
             'Color', 'k');
       
    % Set axes properties
    title(sensor_labels{sens_idx}, 'FontSize', titleFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
    box on;
    grid on;
    grid minor;
    % axis square;
    xlim([xlim_min, xlim_max]);
    ylim([ylim_min, ylim_max]);
    xlabel('SNR / dB', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
    
    % Add Y-label only to the first plot
    if sens_idx == 1
        if apply_abs
            ylabel(sprintf('$\\left|r_{%s}\\right|$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
        else
            ylabel(sprintf('$r_{%s}$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
        end
        % Add the legend only to the first tile
        ldg = legend(plot_handles, strrep(datatypes_to_plot,'_','-'), 'Location', 'west', 'FontSize', legendFontSize, 'Interpreter', 'latex');
    else
        % For all other plots in the row, hide the y-tick labels
        yticklabels([]);
    end
    
    hold(ax, 'off');

end % sensors

% Correlation vs. Intelligibility
%--------------------------------------------------------------------------
figure('color','white','Name', sprintf('Correlation vs. SNR and Intelligibility (%s)', conditions2plot),'WindowState', 'maximized');
t = tiledlayout(2, n_sens+1, 'TileSpacing', 'compact', 'Padding', 'compact');
field = 'sorted_orig';

for sens_idx = 1:n_sens
    ax          = nexttile;
    ax.FontSize = tickLabelFontSize;
    ax.TickLabelInterpreter = 'latex';
    hold(ax, 'on');

    % Plot percentile
    % Extend data just for plotting
    % prctile2plot = squeeze(stats_control_contrasts.prctile_pooled(con_idx, sens_idx, :, :));
    % p0 = fill([[0.5,1:n_snrs_max,n_snrs_max+0.5], fliplr([0.5,1:n_snrs_max,n_snrs_max+0.5])], [prctile2plot(:,1)', fliplr(prctile2plot(:,2)')], 'y', 'EdgeColor', 'y', 'FaceAlpha', 0.1, 'HandleVisibility', 'off');
     
    % plot for each snr separately
    % for snr_idx = 1:n_snrs_max
    %     p0 = fill([snr_idx-0.25,snr_idx+0.25, fliplr([snr_idx-0.25,snr_idx+0.25])], [prctile2plot(snr_idx,1),prctile2plot(snr_idx,1), fliplr([prctile2plot(snr_idx,3),prctile2plot(snr_idx,3)])], [0.5 0.5 0.5], 'EdgeColor', 'none', 'FaceAlpha', 0.25, 'HandleVisibility', 'off');
    % end
    
    % Plot control distributions
    %---------------------------
    corrs_data = inv_fisher_z_func(squeeze(stats_control_contrasts.mean(:, con_idx, sens_idx, :)));
    jitter     = rand(n_subj, 1);
    x_jitter   = repmat(1:6,n_subj,1) + (jitter - 0.5) * 0.2; % Adjust 0.2 for more/less spread

    valid_idx  = ~isnan(corrs_data) & ~isnan(x_jitter);
    p0 = scatter(x_jitter(valid_idx), corrs_data(valid_idx), ...
                markerSize, ... 
                'MarkerFaceColor', 'r', ...
                'MarkerEdgeColor', 'k', ...
                'MarkerFaceAlpha', 0.3, ... 
                'MarkerEdgeAlpha', 1, ...
                'Marker', 's');

    % Create the Boxplots - The boxplot function automatically groups the data by column.
    boxplot(corrs_data, 'Labels', unique_intelli_values, 'Symbol', ''); % don't mark outliers

    % Plot the individual data points for this SNR
    %---------------------------------------------
    corrs_data = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :)); 
    jitter     = rand(n_subj, 1);
    x_jitter   = repmat(1:6,n_subj,1) + (jitter - 0.5) * 0.2; % Adjust 0.2 for more/less spread

    gavg_data  = inv_fisher_z_func(squeeze(mean(corrs_data, 1, "omitnan")));
    corrs_data = inv_fisher_z_func(corrs_data);

    valid_idx  = ~isnan(corrs_data) & ~isnan(x_jitter);
    p1 = scatter(x_jitter(valid_idx), corrs_data(valid_idx), ...
                 markerSize, ...
                 'MarkerFaceColor', 'b', ...
                 'MarkerEdgeColor', 'k', ...
                 'MarkerFaceAlpha', 0.3, ... 
                 'MarkerEdgeAlpha', 1, ...
                 'Marker', 'o');

    % Create the Boxplots - The boxplot function automatically groups the data by column.
    boxplot(corrs_data, 'Labels', unique_intelli_values, 'Symbol', ''); % don't mark outliers
   
    % Add grandaverage mean
    p2 = plot(1:n_snrs_max, gavg_data, ....
        'LineStyle', 'none', ...
        'Color', 'k', ...
        'Marker', 'o', ...
        'MarkerFaceColor', [0, 0, 1], ...
        'MarkerSize', 10);

    % Add Significance Textboxes above each Intelligibility
    %----------------------------------------------------------------------
    % Calculate a dynamic offset (e.g., 5% of the total y-range)
    y_offset = 0.05 * (ylim_max - ylim_min);

    for snr_idx = 1:n_snrs_max
        % Retrieve p-value
        % pval = stats_control_contrasts.('sorted_orig').p_values_adj.group(con_idx, sens_idx, snr_idx);
        pval  = p_control_adj(con_idx, sens_idx, snr_idx);
        stars = get_significance_stars(pval);
        
        % Find the max data value for this specific SNR column
        % corrs_data dimensions are [Subjects x SNRs]
        current_data_col = corrs_data(:, snr_idx);
        max_val          = max(current_data_col, [], 'omitnan');
        
        % Plot stars just above the whisker/outlier
        text(snr_idx, max_val + y_offset, stars, ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle', ... 
            'FontSize', 16, ...
            'Color', 'k', ...
            'Interpreter', 'latex', ...
            'FontWeight', 'bold');
        
    end
    %----------------------------------------------------------------------

    % Add and display Correlation value
    %----------------------------------
    % Concatenate data for this specific combination across all subjects
    r_spearman = stats_conditions.(field).intells.r(con_idx, sens_idx);
    p_spearman = stats_conditions.(field).intells.p_adj(con_idx, sens_idx);
    stars2plot = get_significance_stars(p_spearman);
 
    % Add correlation and p-value into plot 
    % ptext = {'Spearman:', sprintf('$\\circ \\ \\rho \\approx %.2f \\ [p_{adj} < 10^{%d}]$', r_spearman, ceil(log10(p_spearman)))};
    ptext = {'Spearman:', sprintf('$\\circ \\ \\rho \\approx %.2f^{%-3s}$', r_spearman, stars2plot)};
    text(0.05, 0.95, ptext, ...
         'Units', 'normalized', ... % Position relative to the axes
         'VerticalAlignment', 'top', ...
         'HorizontalAlignment', 'left', ...
         'BackgroundColor', 'white', ...
         'EdgeColor', 'black', ...
         'Interpreter', 'latex', ...
         'Color', 'k', ...
         'FontSize', textBoxFontSize);

    % Set axes properties
    title(sensor_labels{sens_idx}, 'FontSize', titleFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
    box on;
    grid on;
    grid minor;
    % axis square;
    xlim([0.5, n_snrs_max + 0.5]);
    ylim([ylim_min, ylim_max]);
    xlabel('Intelligibility / \%', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
    
    % Add Y-label only to the first plot
    if sens_idx == 1
        if apply_abs
            ylabel(sprintf('$\\left|r_{%s}\\right|$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
        else
            ylabel(sprintf('$r_{%s}$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
        end
        % Add the legend only to the first tile
        legend([p0(1),p1(1), p2], {'control-condition','sorted-orig', 'gavg mean'}, 'Location', 'west', 'FontSize', legendFontSize, 'Interpreter', 'latex');
    else
        % For all other plots in the row, hide the y-tick labels
        yticklabels([]);
    end
    
    set(ax, 'TickLabelInterpreter', 'latex', 'FontSize', tickLabelFontSize);
    hold(ax, 'off');

end % sensors
% Overall title
% title(t, sprintf('\\fbox{\\textbf{%s}}', conditions2plot), 'FontSize', titleFontSize, 'Interpreter', 'latex');

% check variances across subjects for different intelligibility levels
%---------------------------------------------------------------------
% field      = 'sorted_orig';
% con_idx    = 3;
% sens_idx   = 3; 
% corrs_data = squeeze(corr_vals.(field).mean(:, con_idx, sens_idx, :));
% corrs_std  = inv_fisher_z_func(std(corrs_data, 0, 1, 'omitnan'));
% clear corrs_data corrs_std

%% Plot individual data with distribution (example)
%--------------------------------------------------------------------------
% Plot noise-floor and sorted condition

% Select subject, condition and sensor
%-------------------------------------
sub_idx       = 11;
con_idx       = 3;
% Select sensors for plotting
% sens_idx2plot = [1,2,3]; 
sens_idx2plot = [1];

% Choose SRTneuro datatype for comparison
%----------------------------------------
field = 'orig';
% field = 'dist';
% field = 'subset';

% Plot data
%--------------------------------------------------------------------------
% Define jitter amplitude
jitter_amplitude = 0.5; 

sgtitleFontSize   = 24; 
titleFontSize     = 24; 
axisLabelFontSize = 24; 
tickLabelFontSize = 24; 
legendFontSize    = 14; 

% Define mild/muted colors
mildGrey  = [0.75, 0.75, 0.75]; 
mutedBlue = [0.27, 0.51, 0.71]; % Darker mild blue
mildRed   = [0.80, 0.36, 0.36]; % Indian Red

subject  = subjectnames{sub_idx};
snr_map  = find(sub_snr_indices(sub_idx, :));
snrs4sub = snrs(sub_idx, snr_map);

snrs4fit  = snrs(sub_idx, snr_map);
snrs4plot = linspace(snrs4fit(1) - 5, snrs4fit(end) + 5, 100); % add +- 5dB window
xlim_min  = min(snrs4plot(:)); 
xlim_max  = max(snrs4plot(:)); 

add_legend = true;
add_ylabel = true;
figure('Name', sprintf('%s / %s', subjectnames{sub_idx}, conditions{con_idx}), 'Color', 'w');
tiledlayout(1, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

for sens_idx = sens_idx2plot
    ax = nexttile;
    % clear gca
    % ax = gca;
    hold on
    
    % Plot noise floor distribution 
    distr_noise  = inv_fisher_z_func(stats_control_contrasts.distr{sub_idx, con_idx, sens_idx});
    snrs4dist    = repmat(snrs4sub, size(distr_noise, 1), 1);
    jitter_noise = (rand(size(distr_noise)) - 0.5) * jitter_amplitude;
    h_noise      = plot(snrs4dist + jitter_noise, distr_noise, 'x', 'MarkerSize', 6, 'Color', mildRed, 'LineWidth', 0.5);
    
    % Plot 'sorted' distribution 
    distr_sorted  = inv_fisher_z_func(corr_vals.('sorted').distr{sub_idx, con_idx, sens_idx});
    snrs4dist     = repmat(snrs4sub, size(distr_sorted, 1), 1);
    jitter_sorted = (rand(size(distr_sorted)) - 0.5) * jitter_amplitude;
    h_dist        = plot(snrs4dist + jitter_sorted, distr_sorted, 'x', 'MarkerSize', 6, 'Color', mutedBlue, 'LineWidth', 0.5);
    
    % Add means
    data1_mean = inv_fisher_z_func(squeeze(corr_vals.('sorted').mean(sub_idx, con_idx, sens_idx, :)));  
    data2_mean = inv_fisher_z_func(squeeze(corr_vals.('sorted_orig').mean(sub_idx, con_idx, sens_idx, :)));  
    
    h_mean1 = plot(snrs4sub, data1_mean, 'Color', mutedBlue, 'LineStyle', 'none', ...
                   'Marker', 'o', 'MarkerSize', 20, 'LineWidth', 2.5, 'MarkerFaceColor', 'w');
               
    h_mean2 = plot(snrs4sub, data2_mean, 'Color', 'b', 'LineStyle', 'none', ...
                   'Marker', 'x', 'MarkerSize', 20, 'LineWidth', 2.5);
    
    % Add psychometric function and threshold
    threshold4plot      = results_fit.(field).psyfunc_threshold(sub_idx, con_idx, sens_idx, 1);
    threshold4plot_corr = results_fit.(field).psyfunc_threshold(sub_idx, con_idx, sens_idx, 2);
    
    fitObj     = results_fit.(field).fitObj{sub_idx, con_idx, sens_idx};
    corrs4plot = fitObj(snrs4plot)';
    p_fit      = plot(snrs4plot, corrs4plot, 'LineWidth', 4, 'LineStyle', '-', 'Color', 'k');
    
    p_thresh   = plot(threshold4plot, threshold4plot_corr, 'LineStyle', 'none', ...
                    'Color', 'r', 'Marker', 'o', 'MarkerSize', 20, 'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'k');
    
    % Final Axis Formatting
    %----------------------
    hold off
    grid on; 
    grid minor; 
    axis square;
    box on;
    xlim([xlim_min, xlim_max]);
    set(ax, 'FontSize', tickLabelFontSize, ...   
             'FontWeight', 'normal', ...          
             'LabelFontSizeMultiplier', 1.0);     
    % ylim([-0.1, 0.4])
    
    xlabel('SNR / dB', 'FontSize', axisLabelFontSize);
    if add_ylabel
        if apply_abs
            ylabel(sprintf("|r_{%s}|",corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold')
        else
            ylabel(sprintf("r_{%s}",corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold')
        end
        add_ylabel = false;
    end
    
    % title(sprintf('%s', sensor_labels{sens_idx}), 'FontSize', titleFontSize, 'FontWeight', 'bold')
    
    % Legend
    if add_legend
        legend_handles = [h_dist(1), h_noise(1), h_mean1, h_mean2, p_fit, p_thresh];
        % legend_labels  = { ...
        %     'Sorted Data Distribution', ...
        %     'Control Distribution', ...
        %     'Mean (Sorted)', ...
        %     'Sorted-orig', ...
        %     'Psychometric Fit', ...
        %     'SRT_{neuro}'};

        legend_labels  = { ...
            'Sorted-Bootstrapped', ...
            'Control-Bootstrapped', ...
            'Mean (Sorted-Bootstrapped)', ...
            'Sorted-Original', ...
            'Psychometric Fit', ...
            'SRT_{neuro}'};

        % legend_handles = [h_noise(1), h_mean2, p_fit, p_thresh];
        % legend_labels  = { ...
        %     'Control Condition', ...
        %     'Sorted Condition', ...
        %     'Psychometric Fit', ...
        %     'SRT_{neuro}'};
        
        legend(legend_handles, legend_labels, ...
            'Location', 'northwest', ...
            'FontSize', legendFontSize, ...
            'NumColumns', 1, ...
            'Interpreter','tex');

        add_legend = false;
    end
    clear distr_noise snrs4dist jitter_noise jitter_sorted data1_mean data2_mean
end

% sgtitle(sprintf('%s / %s', subjectnames{sub_idx}, conditions{con_idx}), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold')

%% Visualize individual olsa data (mean + std + fitted curves)
%--------------------------------------------------------------------------

% Choose fit
%-----------
fit2plot = 'orig'; 
% fit2plot = 'dist';
% fit2plot = 'subset';

fittypes2plot = {'psychometric_function'};
% fittypes2plot = {'psychometric_function','tangent'};

% User Selections
%----------------
datatypes_to_plot = {'sorted_orig', 'sorted_circshift'};

% Select conditions
%------------------
conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};
% conditions2plot = {'ses-01'};

% Plot data
%--------------------------------------------------------------------------
n_datatypes     = length(datatypes_to_plot);
n_fittypes2plot = length(fittypes2plot);
n_cond2plot     = length(conditions2plot);

is_good_data = stats_srt_comparisons.(fit2plot).intra_sensor.mask;

% Define font sizes for plot elements
sgtitleFontSize   = 24; 
titleFontSize     = 24; % Title for each individual subplot
axisLabelFontSize = 20; % X and Y axis labels (e.g., 'SNR / dB')
tickLabelFontSize = 20; % The numbers on the axes (e.g., -20, -10, 0)
legendFontSize    = 18; % Legend text
textBoxFontSize   = 18; % The Spearman correlation text box
markerSize        = 8;

% Define fixed properties - Dynamic linestyles and colors
prop                           = struct();
prop.sorted_orig.Color         = 'k';
prop.threshold.MarkerFaceColor = 'r';
prop.fit.Color                 = 'k';
prop.rejected_fit.Color        = [0.7 0.7 0.7];

% Define varying linestyles for different fits
fit_linestyles = {'-', '--'}; 

colors = distinguishable_colors(n_datatypes);

% Assign dynamic colors to all other data types
other_datatypes = setdiff(datatypes_to_plot, {'sorted_orig'}, 'stable');
cmap            = distinguishable_colors(numel(other_datatypes));
for i = 1:numel(other_datatypes)
    prop.(other_datatypes{i}).Color = cmap(i,:);
end

for sub_idx = 11
%for sub_idx = 1:n_subj 
    
    subject  = subjectnames{sub_idx};
    snr_map  = find(sub_snr_indices(sub_idx, :));
    snrs4sub = snrs(sub_idx, snr_map);

    snrs4fit  = snrs(sub_idx, snr_map);
    snrs4plot = linspace(snrs4fit(1) - 5, snrs4fit(end) + 5, 100); % add +- 5dB window
    xlim_min  = min(snrs4plot(:)); 
    xlim_max  = max(snrs4plot(:)); 

    figure('color','white','name',sprintf("%s (%s): Olsa correlations",subject , fit2plot),'WindowState', 'maximized');
    % tiledlayout(n_cond2plot, n_sens);
    tiledlayout(n_cond2plot, n_sens, 'TileSpacing', 'compact', 'Padding', 'loose');

    % Pre-allocate ax_handles array
    ax_handles     = gobjects(n_sens, n_cond);
    legend_handles = struct();

    % Global axis limits
    %-------------------
    all_data = cell(1,n_datatypes);

    for dt_idx = 1:numel(datatypes_to_plot)
        field            = datatypes_to_plot{dt_idx};
        corrs_data       = inv_fisher_z_func(corr_vals.(field).mean(sub_idx, ismember(conditions,conditions2plot), :, :)); 
  
        % Append clean speech value
        % clean_speech_vals = corr_clean_speech(sub_idx, ismember(conditions,conditions2plot), :);

        % all_data{dt_idx} = [corrs_data(:)', clean_speech_vals(:)'];
        all_data{dt_idx} = [corrs_data(:)'];
        clear clean_speech_vals

    end
    y_min      = min([all_data{:}]);
    y_max      = max([all_data{:}]);
    ylim_min   = y_min - 0.1 * (y_max - y_min);
    ylim_max   = y_max + 0.1 * (y_max - y_min);

    for con_idx2 = 1:n_cond2plot
        con_idx   = find(ismember(conditions,conditions2plot{con_idx2}));
        condition = conditions{con_idx};
    
        for sens_idx = 1:n_sens
            ax_handles(con_idx2, sens_idx)                      = nexttile; 
            ax_handles(con_idx2, sens_idx).FontSize             = tickLabelFontSize;
            ax_handles(con_idx2, sens_idx).TickLabelInterpreter = 'latex';
            
            hold on;

            % Plot data
            %----------
            for dt_idx = 1:numel(datatypes_to_plot)
                field       = datatypes_to_plot{dt_idx};
                displayName = strrep(field,'_','-');

                switch field
                    case {'sorted_orig','mean_sentence_orig'}
                        corrs_data = inv_fisher_z_func(squeeze(corr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_map)));  

                        % Plot original values - not stds available
                        p = plot(snrs4sub, corrs_data, 'LineWidth', 1, "LineStyle", "none", 'Color', prop.(field).Color', 'Marker', '*', 'MarkerSize', markerSize, 'DisplayName', displayName);
                       
                    otherwise
                        % Transform Z-mean and Z-std back to R-space
                        % Note: Passing std through tanh approximates the dispersion in correlation space
                        corrs_data = inv_fisher_z_func(squeeze(corr_vals.(field).mean(sub_idx, con_idx, sens_idx, snr_map)));  
                        corrs_std  = inv_fisher_z_func(squeeze(corr_vals.(field).std(sub_idx, con_idx, sens_idx, snr_map)));  
                        % Plot mean + std/sem
                        p = errorbar(snrs4sub, corrs_data, corrs_std, 'LineWidth', 1, "LineStyle", "none", 'Color', prop.(field).Color, 'Marker', 'x', 'MarkerSize', markerSize, 'DisplayName', displayName);
                end
                % Capture handle for the legend only the first time we see this data type
                if ~isfield(legend_handles, field)
                    legend_handles.(field) = p;
                    set(p, 'DisplayName', displayName);
                end
            end % Loop over selected datatypes

            % Add Fits
            %---------
            is_bad_fit = ~is_good_data(sub_idx,con_idx,sens_idx);

            for ft_idx = 1:n_fittypes2plot

                switch fittypes2plot{ft_idx}
                    case 'psychometric_function'
                        % Thresholds
                        threshold4plot      = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 1);
                        threshold4plot_corr = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 2);
                        % Generate fit curve
                        fitObj     = results_fit.(fit2plot).fitObj{sub_idx, con_idx, sens_idx};
                        corrs4plot = fitObj(snrs4plot)';
         
                    case 'tangent'
                        % Thresholds
                        threshold4plot      = results_fit.(fit2plot).tangent_threshold(sub_idx, con_idx, sens_idx, 1);
                        threshold4plot_corr = results_fit.(fit2plot).tangent_threshold(sub_idx, con_idx, sens_idx, 2);
                        % Generate fit curve
                        fitObj     = results_fit.(fit2plot).tangent_func{sub_idx, con_idx, sens_idx};
                        corrs4plot = fitObj(snrs4plot);           
                end
                displayName = strrep(fittypes2plot{ft_idx},'_','-');

                if ~is_bad_fit     
                    p        = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", fit_linestyles{ft_idx}, 'Color', prop.fit.Color);
                    p_thresh = plot(threshold4plot, threshold4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color',  'k', 'Marker', 'o', 'MarkerSize', markerSize, 'MarkerFaceColor', prop.threshold.MarkerFaceColor);
                    if ~isfield(legend_handles, fittype)
                        legend_handles.(fittypes2plot{ft_idx}) = p;
                        set(p, 'DisplayName', displayName);
                    end
                    if ~isfield(legend_handles, 'threshold')
                        legend_handles.threshold = p_thresh;
                        set(p_thresh, 'DisplayName', '$SRT_{neuro}$');
                    end

                else
                    p        = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", fit_linestyles{ft_idx}, 'Color', prop.rejected_fit.Color);
                    p_thresh = plot(threshold4plot, threshold4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color', prop.rejected_fit.Color, 'Marker', 'o', 'MarkerSize', markerSize, 'MarkerFaceColor', prop.threshold.MarkerFaceColor);
                    if ~isfield(legend_handles, 'BadFit')
                        legend_handles.('BadFit') = p;
                        set(p, 'DisplayName', 'Bad Fit');
                    end
                    if ~isfield(legend_handles, 'threshold')
                        legend_handles.threshold = p_thresh;
                        set(p_thresh, 'DisplayName', '$SRT_{neuro}$');
                    end
                    
                end

            end % Loop over fits

            % Add clean speech reference line
            %--------------------------------
            % p_upper_lim = yline(corr_clean_speech(sub_idx, con_idx, sens_idx), 'Color', 'r', 'LineStyle', '--');
            % if ~isfield(legend_handles, 'upper_lim')
            %             legend_handles.upper_lim = p_upper_lim;
            %             set(p_upper_lim, 'DisplayName', 'Clean speech (audiobooks)');
            % end

            xlim([xlim_min, xlim_max]); % text is potitioned due to this limits
            ylim([ylim_min, ylim_max]); % text is potitioned due to this limits

            if is_bad_fit % Add it only once
                current_rsquare = results_fit.(fit2plot).rsquared_final(sub_idx,con_idx,sens_idx);

                ax_limits = axis; % Get [xmin xmax ymin ymax]
                x_pos     = ax_limits(1) + 0.05 * (ax_limits(2) - ax_limits(1)); % 5% from the left edge
                y_pos     = ax_limits(4) - 0.05 * (ax_limits(4) - ax_limits(3)); % 5% from the top edge
                text(x_pos, y_pos, sprintf('Bad Fit\n(R^2=%.2f)', current_rsquare), 'Color', 'red', 'FontSize', textBoxFontSize, 'FontWeight', 'bold', 'VerticalAlignment', 'top', 'BackgroundColor', 'w', 'EdgeColor', 'r');
            end

            if con_idx2==n_cond2plot
                xlabel('SNR / dB', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
            else
                xticklabels([]);
            end
    
            if sens_idx == 1
                if apply_abs
                    ylabel(sprintf('$\\left|r_{%s}\\right|$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
                else
                    ylabel(sprintf('$r_{%s}$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
                end
            else
                yticklabels([]);
            end
    
            hold off;
            box on;
            grid on;
            grid minor;
    
            if con_idx2 == 1
                title(sensor_labels{sens_idx}, 'FontSize', titleFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex')
            end
    
            % Add modified labels 
            %--------------------
            if sens_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.22, 0.5], ... % X, Y position relative to the axes
                     'String', condition, ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'latex', ...
                     'FontSize', textBoxFontSize);
            end

        end % Loop over sensors

    end % Loop over conditions

    % sgtitle(sprintf('%s / %s', subject, fit2plot), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');

    % Extract handles and display names from the struct
    fields = fieldnames(legend_handles);
    handles_to_plot = [];
    for i = 1:length(fields)
        handle = legend_handles.(fields{i});
        if isgraphics(handle) % Ensure handle is valid
            handles_to_plot(end+1) = handle;
        end
    end
    if ~isempty(handles_to_plot)
        legend(ax_handles(1, sens_idx), handles_to_plot, 'FontSize', legendFontSize, 'location','eastoutside', 'Interpreter', 'latex');
    end

end % Loop over subjects

clear is_good_fit

%% Scatter Plot Correlation Values across sensor combinations
%--------------------------------------------------------------------------

% Choose condition
%-----------------
conditions2plot = 'ses-pooled';
con_idx         = find(ismember(conditions, conditions2plot));

% Select data
%------------
% field = 'sorted';
field = 'sorted_orig';

% P-Values will be combined - choose mcp-correction
%--------------------------------------------------
% mcp_method4fig = 'fdr';
mcp_method4fig = 'bonferroni-holm';
% mcp_method4fig = 'bonferroni';

% Font Configuration
%--------------------------------------------------------------------------
sgtitleFontSize   = 24; 
titleFontSize     = 24; 
axisLabelFontSize = 20; 
tickLabelFontSize = 20; 
textBoxFontSize   = 13; 

% Get all p-values and correct together
%--------------------------------------------------------------------------
% All Data
p_all_adj = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p(con_idx, :);
p_snr_adj = stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p(con_idx, :, :);

% Intellegibility Levels
p_combined = [p_all_adj(:); p_snr_adj(:)];
% Apply the correction globally
[p_combined_corr, ~] = apply_multiple_comparison_correction(p_combined, mcp_method4fig, 'all');
% Redistribute (Reshape) back to original dimensions
p_all_adj = reshape(p_combined_corr(1:numel(p_all_adj)), size(p_all_adj));
p_snr_adj = reshape(p_combined_corr(numel(p_all_adj)+1:end), size(p_snr_adj));
clear p_combined

% Setup: Colors, Markers, Layout
%--------------------------------------------------------------------------
cmap_snr   = cool(n_snrs_max); % Use 'cool' colormap

markers     = {'+', '*', 'x', 'o', 'square', 'diamond'}; 
% Text equivalents (Unicode) for the text box
markers_txt = {'+', '*', 'x', 'o', char(9633), char(9674)}; 
markerSize  = 60;

figure('color','white','Name', sprintf('Comparison across sensors: Reconstruction Accuracy (%s / %s)', conditions2plot, field), 'WindowState', 'maximized');
tiledlayout(1, n_sens_comb, 'TileSpacing', 'normal', 'Padding', 'normal');

% Retrieve ICC for all three sensors
% icc_val  = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r(con_idx); 
% icc_bnds = squeeze(stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :));
% icc_pval = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.all_sensors.p(con_idx); 
% 
% icc_stars = get_significance_stars(icc_pval);
main_title = sprintf('Comparison across sensors: Reconstruction Accuracy (%s / %s)', conditions2plot, strrep(field,'_','-'));
% Format: ICC(3,1) = 0.XX*** [LB, UB]
% icc_subtitle = sprintf('Global ICC_{3,1} = %.2f^{%-3s} [95%% CI: %.2f, %.2f]', icc_val, icc_stars, icc_bnds(1), icc_bnds(2));
icc_subtitle = '';

% sgtitle({main_title, icc_subtitle}, ...
%         'FontSize', sgtitleFontSize, ...
%         'FontWeight', 'bold', ...
%         'Interpreter', 'tex'); 

for sc_idx = 1:n_sens_comb
    ax          = nexttile;
    ax.FontSize = tickLabelFontSize;
    hold(ax, 'on');  
    grid(ax, 'on');    
    grid(ax, 'minor'); 
    
    idx1 = sens_comb(sc_idx, 1);
    idx2 = sens_comb(sc_idx, 2);
    
    % Determine Limits 
    %-----------------
    x_all = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, idx1, :))); 
    y_all = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, idx2, :))); 
    
    local_min = min([x_all(:); y_all(:)], [], 'omitnan');
    local_max = max([x_all(:); y_all(:)], [], 'omitnan');
    
    pad        = (local_max - local_min) * 0.1; % Apply 10% extra
    local_lims = [local_min - pad, local_max + pad];
    
    % Plot Reference Line 
    %--------------------
    plot(ax, local_lims, local_lims, '--', 'Color', [0.7 0.7 0.7], ...
        'LineWidth', 1, 'HandleVisibility', 'off'); 

    x_lab = local_lims(1) + 0.90 * (local_lims(2) - local_lims(1));
    text(ax, x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
        'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
        'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'HandleVisibility', 'off');

    % Plot Regression Line based on all values
    %-----------------------------------------
    m  = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope(con_idx, sc_idx);
    b  = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.intercept(con_idx, sc_idx);
    se = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.slope_se(con_idx, sc_idx);
    
    y_fit = m * local_lims + b;
    plot(ax, local_lims, y_fit, 'k-', 'LineWidth', 2, 'DisplayName', 'Linear Fit');

    % Prepare legend lext (Monospace Method)
    %---------------------------------------
    label_width    = 9; 
    legend_content = {};
    
    % All Data (Global Stats)
    r_all = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.r(con_idx, sc_idx);
    % p_all = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.p_adj(con_idx, sc_idx);
    p_all = p_all_adj(1, sc_idx);
    stars = get_significance_stars(p_all);
    
    % Pad "All Data" to fixed width
    lbl_str_all       = sprintf('%-*s', label_width, 'All Data');
    legend_content{1} = sprintf('\\bf%s:\\rm \\rho =%5.2f^{%-3s}', lbl_str_all, r_all, stars);

    % SNRs (Loop)
    %------------
    for snr_idx = 1:n_snrs_max
       intelli_val = unique_intelli_values(snr_idx);
       
       label_str_plot = sprintf('%g%%', intelli_val);
       label_str_box  = sprintf('\\bf(%s) %g%%\\rm', markers_txt{snr_idx}, intelli_val);
       
       % Plot Scatter
       x_data    = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, idx1, snr_idx))); 
       y_data    = inv_fisher_z_func(squeeze(corr_vals.(field).mean(:, con_idx, idx2, snr_idx)));
       valid_idx = ~isnan(x_data) & ~isnan(y_data);
       
       scatter(ax, x_data(valid_idx), y_data(valid_idx), markerSize, ...
               'MarkerEdgeColor', cmap_snr(snr_idx, :), ... 
               'Marker', markers{snr_idx}, ...  
               'LineWidth', 1.5, ...
               'DisplayName', label_str_plot);   
       
       % Stats
       r_snr = stats_sensor_comparisons.(field).corr_vals.intell_all_scores.r(con_idx, sc_idx, snr_idx);
       % p_snr = stats_sensor_comparisons.(field).corr_vals.intell_all_scores.p_adj(con_idx, sc_idx, snr_idx);
       p_snr = p_snr_adj(1, sc_idx, snr_idx);
       stars = get_significance_stars(p_snr);
       
       % Color String
       rgb       = cmap_snr(snr_idx, :);
       color_cmd = sprintf('\\color[rgb]{%.2f,%.2f,%.2f}', rgb(1), rgb(2), rgb(3));
       
       % Pad label & Construct line
       padded_lbl            = sprintf('%-*s', label_width, label_str_box);
       legend_content{end+1} = sprintf('%s%s:\\color{black} \\rho =%5.2f^{%-3s}', ...
                                       color_cmd, padded_lbl, r_snr, stars);
    end

    % Add mean value for each snr
    %----------------------------
    label_str_gavg_box    = sprintf('\\bf(\\bullet)\\rm'); 
    padded_lbl_gavg       = sprintf('%-*s', label_width, label_str_gavg_box);
    legend_content{end+1} = sprintf('\\color{black}%s:\\color{black} gavg \\pm sem', padded_lbl_gavg);
    % Rearrange legend
    legend_content = legend_content([1, end, 2:end-1]);

    for snr_idx = 1:n_snrs_max
        % Transform to R-space
        % Note: Inverting SEM directly is a linear approximation of the 
        % asymmetric dispersion, valid for small SEM values (SEM << 1).
        x_data = inv_fisher_z_func(squeeze(corr_vals.(field).gavg(con_idx, idx1, snr_idx))); 
        y_data = inv_fisher_z_func(squeeze(corr_vals.(field).gavg(con_idx, idx2, snr_idx)));

        x_data_sem = inv_fisher_z_func(squeeze(corr_vals.(field).gavg_sem(con_idx, idx1, snr_idx))); 
        y_data_sem = inv_fisher_z_func(squeeze(corr_vals.(field).gavg_sem(con_idx, idx2, snr_idx)));

        % Plot Error Bars 
        errorbar(ax, x_data, y_data, y_data_sem, y_data_sem, x_data_sem , x_data_sem , ...
            'Color', 'k', ... 
            'LineStyle', 'none', ...
            'LineWidth', 1, ...
            'HandleVisibility', 'off'); % Keeps legend clean
            
        % Plot the Filled Marker
        scatter(ax, x_data, y_data, 2*markerSize, ...
               'Marker', markers{snr_idx}, ...              
               'MarkerEdgeColor', 'k', ...
               'MarkerFaceColor', 'k', ... 
               'LineWidth', 1.5, ...
               'DisplayName', label_str_plot);
    end
    
    % Add upper left textbox 
    %-----------------------
    x_pos_tl = local_lims(1) + 0.02 * (local_lims(2) - local_lims(1)); 
    y_pos_tl = local_lims(2) - 0.02 * (local_lims(2) - local_lims(1)); 
    % Slope
    % txt_str_slope = sprintf('Slope:   %.2f \\pm %.2f', m, se);
    % Pairwise ICC
    % icc_val  = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.r(con_idx, sc_idx); 
    % icc_bnds = squeeze(stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.r_bnds(con_idx, sc_idx, :));
    % icc_pval = stats_sensor_comparisons.(field).corr_vals.intell_comb_scores.icc.paired_sensors.p(con_idx, sc_idx); 
    % Get Stars for ICC
    % icc_stars = get_significance_stars(icc_pval);
    % ICC string with 95% CI
    % txt_str_icc = sprintf('ICC_{3,1}: %.2f^{%-3s} [%.2f, %.2f]', icc_val, icc_stars, icc_bnds(1), icc_bnds(2));

    % Combine into a cell array for multiple lines
    % txt_str_tl = {txt_str_slope; txt_str_icc};
    txt_str_tl = sprintf('Slope: %.2f \\pm %.2f', m, se);

    text(ax, x_pos_tl, y_pos_tl, txt_str_tl, ...
             'FontSize', textBoxFontSize, ...  
             'FontName', 'FixedWidth', ...     
             'FontWeight', 'bold', ...
             'BackgroundColor', 'w', ...   % 'none' or 'w' 
             'EdgeColor', 'k', ...             
             'VerticalAlignment', 'top', ...
             'HorizontalAlignment', 'left', ...
             'Interpreter', 'tex');    

    clear icc_val icc_bnds icc_pval
    % Add lower right textbox (Aligned Legend) 
    %-----------------------------------------
    x_pos_br = local_lims(2) - 0.02 * (local_lims(2) - local_lims(1)); 
    y_pos_br = local_lims(1) + 0.02 * (local_lims(2) - local_lims(1)); 
    
    text(ax, x_pos_br, y_pos_br, legend_content, ...
             'FontSize', textBoxFontSize, ...   
             'FontName', 'FixedWidth', ...     % Already Monospaced
             'FontWeight', 'bold', ...
             'BackgroundColor', 'w', ... % or 'w' 
             'EdgeColor', 'k', ...             
             'VerticalAlignment', 'bottom', ...
             'HorizontalAlignment', 'right', ...
             'Interpreter', 'tex'); 

    % Formatting 
    %-----------
    axis(ax, 'square');       
    xlim(ax, local_lims);     
    ylim(ax, local_lims); 
    tick_values = floor(local_lims(1)*10)/10 : 0.1 : ceil(local_lims(2)*10)/10;
    set(ax, 'XTick', tick_values, 'YTick', tick_values);
    box(ax, 'on'); 

    if apply_abs
        x_label_str = sprintf('|r_{%s}| (%s)', corr_metric, sensor_labels{idx1});
        y_label_str = sprintf('|r_{%s}| (%s)', corr_metric, sensor_labels{idx2});
    else
        x_label_str = sprintf('r_{%s} (%s)', corr_metric, sensor_labels{idx1});
        y_label_str = sprintf('r_{%s} (%s)', corr_metric, sensor_labels{idx2});
    end

    xlabel(ax, x_label_str, 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
    ylabel(ax, y_label_str, 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');

    % Flip title for convenience
    parts       = strsplit(sens_comb_labels{sc_idx}, ' - ');
    flipped_str = strjoin(flip(parts), ' vs. ');
    title(ax, flipped_str, 'FontSize', titleFontSize, 'Interpreter', 'none');
end

%% Scatter Plot Effect sizes across sensor combination (using subjet-level)
%--------------------------------------------------------------------------

% Choose condition
%-----------------
conditions2plot = 'ses-pooled';
con_idx         = find(ismember(conditions, conditions2plot));

% Select data
%------------
% individual level only available for 'sorted' field
field = 'sorted';

% P-Values will be combined - choose mcp-correction
%--------------------------------------------------
mcp_method4fig = 'fdr';
% mcp_method4fig = 'bonferroni-holm';
% mcp_method4fig = 'bonferroni';

% Font Configuration
%--------------------------------------------------------------------------
sgtitleFontSize   = 18; 
titleFontSize     = 18; 
axisLabelFontSize = 14; 
tickLabelFontSize = 14; 
textBoxFontSize   = 12; 

% Get all p-values and correct together
%--------------------------------------------------------------------------
% All Data
p_all_adj  = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p(con_idx, :);
p_diff_adj = stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p(con_idx, :, :); 

% Intellegibility Levels
p_combined = [p_all_adj(:); p_diff_adj(:)];
% Apply the correction globally
[p_combined_corr, ~] = apply_multiple_comparison_correction(p_combined, mcp_method4fig, 'all');
% Redistribute (Reshape) back to original dimensions
p_all_adj  = reshape(p_combined_corr(1:numel(p_all_adj)), size(p_all_adj));
p_diff_adj = reshape(p_combined_corr(numel(p_all_adj)+1:end), size(p_diff_adj));
clear p_combined

% Setup: Colors, Markers, Layout
%--------------------------------------------------------------------------
cmap_diffs = cool(n_intell_diffs); % Use 'cool' colormap

markers = {'+', '*', 'x', 'o', 's', 'd', 'v', '>', '<', '|', '_', '.'};
% Text equivalents (Unicode) for the text box
markers_txt = { ...
    '+', ...          % +
    '*', ...          % *
    'x', ...          % x
    'o', ...          % o
    char(9633), ...   % square (s)
    char(9674), ...   % diamond (d)
    'v', ...   % triangle down (v)
    '>', ...   % triangle right (>)
    '<', ...   % triangle left (<)
    '|', ...          % vertical line
    '_', ...          % horizontal line
    '.', ...       % point (.) - Bullet for better visibility
};

markerSize = 40;

figure('color','white','Name', sprintf('Comparison across sensors: Effect Size (subjects / %s / %s)', conditions2plot, field), 'WindowState', 'maximized');
tiledlayout(1, n_sens_comb, 'TileSpacing', 'normal', 'Padding', 'normal');

% Retrieve ICC for all three sensors
% icc_val  = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r(con_idx); 
% icc_bnds = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :);
% icc_pval = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.all_sensors.p(con_idx); 

% icc_stars    = get_significance_stars(icc_pval);
main_title   = sprintf('Comparison across sensors: Effect Size (subjects / %s / %s)', conditions2plot, strrep(field,'_','-'));
% icc_subtitle = sprintf('Global ICC_{3,1} = %.2f^{%-3s} [95%% CI: %.2f, %.2f]', icc_val, icc_stars, icc_bnds(1), icc_bnds(2));
icc_subtitle = '';

sgtitle({main_title, icc_subtitle}, ...
        'FontSize', sgtitleFontSize, ...
        'FontWeight', 'bold', ...
        'Interpreter', 'tex'); 

for sc_idx = 1:n_sens_comb
    ax          = nexttile;
    ax.FontSize = tickLabelFontSize;
    hold(ax, 'on');  
    grid(ax, 'on');    
    grid(ax, 'minor'); 
    
    idx1 = sens_comb(sc_idx, 1);
    idx2 = sens_comb(sc_idx, 2);
    
    % Prepare data
    %----------------------------------------------------------------------
    data1 = squeeze(stats_snr_contrasts.(field).effect_size.subjects(:, con_idx, idx1, :, :)); % subjects x snrs x snrs
    data2 = squeeze(stats_snr_contrasts.(field).effect_size.subjects(:, con_idx, idx2, :, :));

    % Map onto contrasts
    map_mat_data_all = repmat(reshape(map_mat_data, [1, n_snrs_max, n_snrs_max]), [n_subj, 1, 1]); % data

    % Flatten contrasts for easier handling
    data1            = reshape(data1, n_subj, []); % subjects x effectsizes
    data2            = reshape(data2, n_subj, []);
    map_mat_data_all = reshape(map_mat_data_all, n_subj, []);

    % Control_contrasts
    if include_control_contrast
        data3 = squeeze(stats_control_contrasts.(field).effect_size.subjects(:, con_idx, idx1, :)); % subjects x snrs
        data4 = squeeze(stats_control_contrasts.(field).effect_size.subjects(:, con_idx, idx2, :));
        % Map onto contrasts
        map_mat_noise_all = repmat(map_mat_noise, n_subj, 1); % noise-floor
       
        % Concatenate data and maps
        data1            = [data1, data3];
        data2            = [data2, data4];
        map_mat_data_all = [map_mat_data_all, map_mat_noise_all];
        clear data3 data4 map_mat_noise_all
    end  

    % Determine Limits 
    %-----------------
    local_min = min([data1(:); data2(:)], [], 'omitnan');
    local_max = max([data1(:); data2(:)], [], 'omitnan');
    
    pad        = (local_max - local_min) * 0.1; % Apply 10% extra
    local_lims = [local_min - pad, local_max + pad];

    % Plot Reference Line 
    %--------------------
    plot(ax, local_lims, local_lims, '--', 'Color', [0.7 0.7 0.7], ...
        'LineWidth', 1, 'HandleVisibility', 'off'); 

    x_lab = local_lims(1) + 0.90 * (local_lims(2) - local_lims(1));
    text(ax, x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
        'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
        'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

    % Plot Regression Line based on all values
    %-----------------------------------------
    m  = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope(con_idx, sc_idx);
    b  = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.intercept(con_idx, sc_idx);
    se = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.slope_se(con_idx, sc_idx);
    
    y_fit = m * local_lims + b;
    plot(ax, local_lims, y_fit, 'k-', 'LineWidth', 2, 'DisplayName', 'Linear Fit');

    % Prepare legend lext (Monospace Method)
    %---------------------------------------
    label_width    = 9; 
    legend_content = {};
    
    % All Data (Global Stats)
    r_all = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.r(con_idx, sc_idx);
    % p_all = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.p_adj(con_idx, sc_idx);
    p_all = p_all_adj(1, sc_idx);
    stars = get_significance_stars(p_all);
    
    % Pad "All Data" to fixed width
    lbl_str_all       = sprintf('%-*s', label_width, 'All Data');
    legend_content{1} = sprintf('\\bf%s:\\rm \\rho =%5.2f^{%-3s}', lbl_str_all, r_all, stars);
  
    % Contrast Loop
    %--------------
    % Compute grandaverage and sem
    effect_size_gavg     = nan(n_intell_diffs, 2);
    effect_size_gavg_sem = nan(n_intell_diffs, 2);

    for diff_idx = 1:n_intell_diffs
       diff_val  = intell_diffs(diff_idx);
       
       label_str_plot = sprintf('%g%%', diff_val);
       label_str_box  = sprintf('\\bf(%s) %g%%\\rm', markers_txt{diff_idx}, diff_val);
       
       % Plot Scatter
       %------------
       % combine
       valid_idx = ~isnan(data1) & ~isnan(data2) & (map_mat_data_all == diff_val);
       
       scatter(ax, data1(valid_idx), data2(valid_idx), markerSize, ...
               'MarkerEdgeColor', cmap_diffs(diff_idx, :), ... 
               'Marker', markers{diff_idx}, ...              
               'LineWidth', 1.5, ...
               'DisplayName', label_str_plot);   
       
       % Stats
       r_diff = stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.r(con_idx, sc_idx, diff_idx);
       % p_diff = stats_sensor_comparisons.(field).effect_size.subjects.intell_all_scores.p_adj(con_idx, sc_idx, diff_idx);
       p_diff = p_diff_adj(1, sc_idx, diff_idx);
       stars = get_significance_stars(p_diff);
       
       % Color String
       rgb       = cmap_diffs(diff_idx, :);
       color_cmd = sprintf('\\color[rgb]{%.2f,%.2f,%.2f}', rgb(1), rgb(2), rgb(3));
       
       % Pad label & Construct line
       padded_lbl            = sprintf('%-*s', label_width, label_str_box);
       legend_content{end+1} = sprintf('%s%s:\\color{black} \\rho =%5.2f^{%-3s}', ...
                                       color_cmd, padded_lbl, r_diff, stars);

       % Add grandaverage
       %-----------------
       effect_size_gavg(diff_idx, :)     = [mean(data1(valid_idx)), mean(data2(valid_idx))];
       effect_size_gavg_sem(diff_idx, :) = [std(data1(valid_idx)), std(data2(valid_idx))] / sqrt(sum(valid_idx, 'all', 'omitnan'));
    end

    % Add mean value for each snr
    %----------------------------
    label_str_gavg_box    = sprintf('\\bf(\\bullet)\\rm'); 
    padded_lbl_gavg       = sprintf('%-*s', label_width, label_str_gavg_box);
    legend_content{end+1} = sprintf('\\color{black}%s:\\color{black} gavg \\pm sem', padded_lbl_gavg);
    % Rearrange legend
    legend_content = legend_content([1, end, 2:end-1]);

    for diff_idx = 1:n_intell_diffs
        x_data = effect_size_gavg(diff_idx, 1);
        y_data = effect_size_gavg(diff_idx, 2);

        x_data_sem = effect_size_gavg_sem(diff_idx, 1);
        y_data_sem = effect_size_gavg_sem(diff_idx, 1);

        % Plot Error Bars 
        errorbar(ax, x_data, y_data, y_data_sem, y_data_sem, x_data_sem , x_data_sem , ...
            'Color', 'k', ... 
            'LineStyle', 'none', ...
            'LineWidth', 1, ...
            'HandleVisibility', 'off'); % Keeps legend clean

        % Plot the Filled Marker
        scatter(ax, x_data, y_data, 2*markerSize, ...
               'Marker', markers{diff_idx}, ...              
               'MarkerEdgeColor', 'k', ...
               'MarkerFaceColor', 'k', ... 
               'LineWidth', 1.5, ...
               'DisplayName', label_str_plot);
    end
    clear effect_size_gavg effect_size_gavg_sem
    
    % Add upper left textbox 
    %-----------------------
    x_pos_tl = local_lims(1) + 0.02 * (local_lims(2) - local_lims(1)); 
    y_pos_tl = local_lims(2) - 0.02 * (local_lims(2) - local_lims(1)); 
    % Slope
    % txt_str_slope = sprintf('Slope:   %.2f \\pm %.2f', m, se);
    % Pairwise ICC
    % icc_val  = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r(con_idx, sc_idx); 
    % icc_bnds = squeeze(stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.r_bnds(con_idx, sc_idx, :));
    % icc_pval = stats_sensor_comparisons.(field).effect_size.subjects.intell_comb_scores.icc.paired_sensors.p(con_idx, sc_idx); 
    % Get Stars for ICC
    % icc_stars = get_significance_stars(icc_pval);
    % ICC string with 95% CI
    % txt_str_icc = sprintf('ICC_{3,1}: %.2f^{%-3s} [%.2f, %.2f]', icc_val, icc_stars, icc_bnds(1), icc_bnds(2));
    
    % Combine into a cell array for multiple lines
    % txt_str_tl = {txt_str_slope; txt_str_icc};
    txt_str_tl = sprintf('Slope: %.2f \\pm %.2f', m, se);

    text(ax, x_pos_tl, y_pos_tl, txt_str_tl, ...
             'FontSize', textBoxFontSize, ...  
             'FontName', 'FixedWidth', ...     
             'FontWeight', 'bold', ...
             'BackgroundColor', 'w', ...   % 'none' or 'w' 
             'EdgeColor', 'k', ...             
             'VerticalAlignment', 'top', ...
             'HorizontalAlignment', 'left', ...
             'Interpreter', 'tex');    

    clear icc_val icc_bnds icc_pval
    % Add lower right textbox (Aligned Legend) 
    %-----------------------------------------
    x_pos_br = local_lims(2) - 0.02 * (local_lims(2) - local_lims(1)); 
    y_pos_br = local_lims(1) + 0.02 * (local_lims(2) - local_lims(1)); 
    
    text(ax, x_pos_br, y_pos_br, legend_content, ...
             'FontSize', textBoxFontSize, ...   
             'FontName', 'FixedWidth', ...     % Already Monospaced
             'BackgroundColor', 'w', ... % or 'w' 
             'EdgeColor', 'k', ...             
             'VerticalAlignment', 'bottom', ...
             'HorizontalAlignment', 'right', ...
             'Interpreter', 'tex'); 

    % Formatting 
    %-----------
    axis(ax, 'square');       
    xlim(ax, local_lims);     
    ylim(ax, local_lims); 
    box(ax, 'on'); 

    x_label_str = sprintf("Cohen's d_{s} (%s)", sensor_labels{idx1});
    y_label_str = sprintf("Cohen's d_{s} (%s)", sensor_labels{idx2}); 
    xlabel(ax, x_label_str, 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
    ylabel(ax, y_label_str, 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');

    % Flip title for convenience
    parts       = strsplit(sens_comb_labels{sc_idx}, ' - ');
    flipped_str = strjoin(flip(parts), ' vs. ');
    title(ax, flipped_str, 'FontSize', titleFontSize, 'Interpreter', 'none');
end

%% Scatter Plot Effect sizes across sensor combination (using group-level) - Single Plot
%--------------------------------------------------------------------------

% Choose condition
%-----------------
condition2plot = 'ses-pooled';
con_idx        = find(ismember(conditions, condition2plot));

% Select data
%------------
field = 'sorted_orig';
% field = 'sorted';

% Combination of snr and control level contrasts
%-----------------------------------------------
include_control_contrast4plot = true;
% include_control_contrast4plot = false;

% Define font sizes for plot elements
%------------------------------------
markerSize        = 200;
sgtitleFontSize   = 20; 
titleFontSize     = 20; 
axisLabelFontSize = 20; 
tickLabelFontSize = 20; 
legendFontSize    = 14; 
textBoxFontSize   = 16; 

markers       = {'o','s','d'};
txt_markers   = {'o', char(9633), char(9674)}; 
% latex_markers = containers.Map(markers, {'$\circ$','\framebox(4,4){}','$\diamond$'});
% Now create the Main Data Boxchart on top
sens_colors = [0.20, 0.40, 0.80;  % MEG
               0.80, 0.20, 0.20;  % EEG
               0.20, 0.80, 0.20]; % ear-EEG

% Global axis limits
%-------------------
data1 = stats_snr_contrasts.(field).effect_size.group(con_idx, :, :, :); 
% Flatten contrasts for easier handling
data1 = data1(:);
% Control_contrasts
if include_control_contrast4plot
    data2 = stats_control_contrasts.(field).effect_size.group(con_idx, :, :); 
    % Merge
    data1 = [data1; data2(:)];
    clear data2 
end   
x_full_range = data1;
global_min   = min(x_full_range(:), [], 'omitnan');
global_max   = max(x_full_range(:), [], 'omitnan');
% Add a uniform 10% buffer to the total range
buffer       = 0.1 * (global_max - global_min);
ax_limit_min = global_min - buffer;
ax_limit_max = global_max + buffer;
xlim_min     = ax_limit_min;
xlim_max     = ax_limit_max;
ylim_min     = ax_limit_min;
ylim_max     = ax_limit_max;

clear gca
figure('color','white','name', sprintf('Comparison across sensors: Effect Size (group / %s / %s)', condition2plot, field), 'WindowState', 'maximized')
tiledlayout(1, 3, 'TileSpacing', 'normal', 'Padding', 'normal');
% ax          = gca;
ax          = nexttile;
ax.FontSize = tickLabelFontSize;
hold(ax, 'on'); 

% Add Reference Identity Line and test-retest corridor
%-----------------------------------------------------
% Define the range for the lines based on plot limits
ref_lims = [min([xlim_min, ylim_min]), max([xlim_max, ylim_max])];

% Plot Identity Line (x == y)
plot(ref_lims, ref_lims, 'Color', [0.7 0.7 0.7], 'LineStyle', '-', 'LineWidth', 3, 'HandleVisibility', 'off');

% Add label
x_lab = ref_lims(1) + 0.90 * (ref_lims(2) - ref_lims(1));

text(x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
    'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
    'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

% Prepare legend 
legend_handles = [];
legend_labels  = {};

for sc_idx = 1:n_sens

    % Label
    parts       = strsplit(sens_comb_labels{sc_idx}, ' - ');
    flipped_str = strjoin(flip(parts), ' vs. ');

    idx1 = sens_comb(sc_idx, 1);
    idx2 = sens_comb(sc_idx, 2);

    % Prepare data
    %----------------------------------------------------------------------
    data1 = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, idx1, :, :)); % snrs x snrs
    data2 = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, idx2, :, :));

    % Flatten contrasts for easier handling
    data1 = data1(:);
    data2 = data2(:);

    % Control_contrasts
    if include_control_contrast
        data3 = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, idx1, :)); % 1 x snrs
        data4 = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, idx2, :));
      
        % Concatenate data and maps
        data1 = [data1(:); data3(:)];
        data2 = [data2(:); data4(:)];
        clear data3 data4 
    end 

    % Plot scatter 
    %-------------
    valid_idx = ~isnan(data1) & ~isnan(data2);
    
    h_name = scatter(ax, data1(valid_idx), data2(valid_idx), ...
           markerSize, ... 
           'MarkerFaceColor', sens_colors(sc_idx, :), ...
           'MarkerEdgeColor', 'k', ...
           'MarkerFaceAlpha', 1, ... 
           'MarkerEdgeAlpha', 1, ...
           'LineWidth', 1, ...
           'Marker', markers{sc_idx}, ...
           'DisplayName', flipped_str);

    % Line 2: Correlation (Invisible Icon)
    h_corr = plot(ax, nan, nan, 'Color', 'none'); 
    
    % Line 3: Slope (Invisible Icon)
    h_slope = plot(ax, nan, nan, 'Color', 'none');

    % Plot Regression Line 
    %---------------------
    m  = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope(con_idx, sc_idx);
    b  = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.intercept(con_idx, sc_idx);
    se = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.slope_se(con_idx, sc_idx);

    y_fit = m * ref_lims + b;
    plot(ax, ref_lims, y_fit, 'LineStyle', '-', 'LineWidth', 3, 'Color', sens_colors(sc_idx, :), 'DisplayName', 'Linear Fit', 'HandleVisibility', 'off');

    % Stats
    r_val = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.r(con_idx, sc_idx);
    p_val = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.p_adj(con_idx, sc_idx);
    stars = get_significance_stars(p_val);

    % Append to legend list
    %----------------------
    legend_handles = [legend_handles, h_name, h_corr, h_slope];
    % Define the color for this specific sensor
    rgb       = sens_colors(sc_idx, :);
    color_str = sprintf('\\color[rgb]{%.2f,%.2f,%.2f}', rgb(1), rgb(2), rgb(3));
    legend_labels{end+1} = sprintf('%s\\bf%s\\rm', color_str, flipped_str); 
    legend_labels{end+1} = sprintf('\\color{black}\\rho \\approx %.2f%s', r_val, stars); 
    legend_labels{end+1} = sprintf('\\color{black}Slope \\approx %.2f \\pm %.2f', m, se);

end % Loop over sensors

lgd = legend(legend_handles, legend_labels, ...
             'Location', 'southeast', ...
             'FontSize', legendFontSize, ...
             'Interpreter', 'tex', ...
             'EdgeColor', 'k');
lgd.ItemTokenSize = [15, 18];

hold(ax, 'off'); 
xlabel("Hedges' g_{av}", 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
ylabel("Hedges' g_{av}", 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
box on;
grid on;
grid minor;
axis square;
xlim(ref_lims);
ylim(ref_lims);
legend('Location', 'southeast', 'FontSize', legendFontSize);
% title(sprintf('Inter-Sensor Consistency: SRT_{neuro} (%s / %s)', condition2plot, field), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold', 'Interpreter', 'tex');

%% Heatmap Plot Effect sizes across sensors (using group-level)
%--------------------------------------------------------------------------

% Choose conditions for plotting
%-------------------------------
% conditions2plot = conditions;
conditions2plot = {'ses-pooled'};
% conditions2plot = {'ses-01','ses-02'};

% Select data
%------------
field = 'sorted_orig';
% field = 'sorted';

% Choose your style here: 'imagesc' or 'circles'
%-----------------------------------------------
% plot_style = 'circles'; 
plot_style = 'imagesc'; 

% Combination of snr and control level contrasts
%-----------------------------------------------
include_control_contrast4plot = true;
% include_control_contrast4plot = false;

% If p-values are combined - choose mcp-correction
%-------------------------------------------------
% mcp_method4fig = 'fdr';
mcp_method4fig = 'bonferroni-holm';
% mcp_method4fig = 'bonferroni';

% Other settings
%---------------
% Define font sizes for plot elements
sgtitleFontSize   = 28; 
titleFontSize     = 28; 
axisLabelFontSize = 24; 
tickLabelFontSize = 20; 

n_cond2plot = length(conditions2plot);
% my_colormap = cool(256);
my_colormap = parula(256);
nonsig_alpha_transparency = 1; % alpha level for non-significant voxels

% Visualize Effect Size masked by p-values
%--------------------------------------------------------------------------
cond_idxs = find(ismember(conditions, conditions2plot));

% Get all p-values and correct together
%--------------------------------------------------------------------------
% SNR contrasts
if include_control_contrast4plot
    p_values_snr     = stats_snr_contrasts.(field).p_values.group; % conditions x sensors x snrs x snrs
    p_values_control = stats_control_contrasts.(field).p_values.group; % conditions x sensors x snrs

    % Reshape Control to [3 x 3 x 6 x 1] to match SNR dimensions
    p_values_control_reshaped = reshape(p_values_control, [n_cond, n_sens, n_snrs_max, 1]);
    % Concatenate along the 4th dimension (the last '6' becomes '7')
    p_combined = cat(4, p_values_snr, p_values_control_reshaped); % is now [3 x 3 x 6 x 7]
    % Apply MCP-correction per condition: Inside each condition, all 3*6*7 = 126 values are treated as one family.
    [p_combined_adj, ~] = apply_multiple_comparison_correction(p_combined, mcp_method4fig, 'per-condition', 1);
    % Disentangle (Slice back into original shapes)
    p_values_snr_adj     = p_combined_adj(:, :, :, 1:n_snrs_max);
    p_values_control_adj = squeeze(p_combined_adj(:, :, :, end));
    clear p_values_snr p_values_control p_values_control_reshaped p_combined p_combined_adj
end

% Global axis limits
%-------------------
data1 = stats_snr_contrasts.(field).effect_size.group(cond_idxs, :, :, :); 
% Flatten contrasts for easier handling
data1 = data1(:);
% Control_contrasts
if include_control_contrast4plot
    data2 = stats_control_contrasts.(field).effect_size.group(cond_idxs, :, :); 
    % Merge
    data1 = [data1; data2(:)];
    clear data2 
end   
z_full_range = data1;
z_min        = min(z_full_range(:));
z_max        = max(z_full_range(:));
zlim_min     = z_min - 0.1 * (z_max - z_min);
zlim_max     = z_max + 0.1 * (z_max - z_min);
zlimits      = [zlim_min, zlim_max];
clear data1 z_full_range

figure('color', 'white', 'name', sprintf("Effect Size (Cohen's d / group-level / %s)", strrep(field,'_','-')), 'WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

% Retrieve ICC for all three sensors
icc_val  = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r(con_idx); 
icc_bnds = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.r_bnds(con_idx, :);
icc_pval = stats_sensor_comparisons.(field).effect_size.group.intell_comb_scores.icc.all_sensors.p_adj(con_idx); 

icc_stars    = get_significance_stars(icc_pval);
main_title   = sprintf("Effect Size (Cohen's d / group-level / %s)", strrep(field,'_','-'));
icc_subtitle = sprintf('Global ICC_{3,1} = %.2f^{%-3s} [95%% CI: %.2f, %.2f]', icc_val, icc_stars, icc_bnds(1), icc_bnds(2));

% sgtitle({main_title, icc_subtitle}, ...
%         'FontSize', sgtitleFontSize, ...
%         'FontWeight', 'bold', ...
%         'Interpreter', 'tex'); 

% Pre-allocate handles
ax_handles = gobjects(n_cond2plot, n_sens);

for con_idx2 = 1:n_cond2plot
    condition = conditions2plot{con_idx2};
    con_idx   = cond_idxs(con_idx2);
 
    for sens_idx = 1:n_sens
        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold(ax_handles(con_idx2, sens_idx), 'on');

        % Single call to the plotting function 
        %-------------------------------------
        effect_size_2d = squeeze(stats_snr_contrasts.(field).effect_size.group(con_idx, sens_idx, :, :)); 
 
        % Arrange data matrix for plotting
        %--------------------------------
        if ~include_control_contrast4plot 
            p_values_2d = squeeze(stats_snr_contrasts.(field).p_values_adj.group(con_idx, sens_idx, :, :));
            row_range   = 1:n_snrs_max; 
            col_range   = 1:n_snrs_max -1; 

            colrow_labels = unique_intelli_values;
        else
            % Add noise-floor contrast
            effect_size_1d = squeeze(stats_control_contrasts.(field).effect_size.group(con_idx, sens_idx, :)); 
 
            % Embed in larger frame
            effect_size_2d_large               = nan(n_snrs_max + 1);
            effect_size_2d_large(2:end, 2:end) = effect_size_2d;
            effect_size_2d_large(2:end, 1)     = effect_size_1d;

            % Merge adjusted p-values
            p_values_2d_large               = nan(n_snrs_max + 1);
            p_values_2d_large(2:end, 2:end) = squeeze(p_values_snr_adj(con_idx, sens_idx, :, :));
            p_values_2d_large(2:end, 1)     = squeeze(p_values_control_adj(con_idx, sens_idx, :));
            
            % Rename
            effect_size_2d = effect_size_2d_large;
            p_values_2d    = p_values_2d_large;
            clear effect_size_1d effect_size_2d_large p_values_2d_large

            % Remove rows / columns with nans
            row_range = 1:n_snrs_max + 1; 
            col_range = 1:n_snrs_max;
            % row_range = 2:n_snrs_max; 
            % col_range = 1:n_snrs_max-1; 

            colrow_labels = [0, unique_intelli_values];
            % Transform into a cell array of strings for custom labeling
            colrow_labels = arrayfun(@num2str, colrow_labels, 'UniformOutput', false);
            colrow_labels{1} = '(nd) 0'; % null distribtuion
            
        end

        alpha_level = 0.05;
        plot_2Dmatrix(ax_handles(con_idx2, sens_idx), ...
                      effect_size_2d, p_values_2d, alpha_level,... 
                      zlimits, my_colormap, plot_style, nonsig_alpha_transparency, [])

        % Layout-Specific Labels 
        %-----------------------
        xticks(1:length(col_range)); 
        yticks(1:length(row_range));
        xticklabels(colrow_labels(col_range)); 
        yticklabels(colrow_labels(row_range)); 

        % Force rotation to 0 (Horizontal)
        set(ax_handles(con_idx2, sens_idx), 'XTickLabelRotation', 0); % force not to rotate
        set(ax_handles(con_idx2, sens_idx), 'YDir', 'normal');
        colormap(ax_handles(con_idx2, sens_idx), my_colormap);
        axis square; 
        xlim([0.5, length(col_range) + 0.5]) 
        ylim([0.5, length(row_range) + 0.5]) 

        if strcmp(plot_style,'imagesc')
            set(ax_handles(con_idx2, sens_idx), 'Box', 'off'); 
            set(ax_handles(con_idx2, sens_idx), 'TickLength', [0 0]); 
            a = axis; %// get axis size
            plot([a(1) a(2)],[a(3) a(3)],'w', 'linewidth', 1.5);                             
            plot([a(1) a(1)],[a(3) a(4)],'w', 'linewidth', 1.5); 
        end

        hold(ax_handles(con_idx2, sens_idx), 'off');

        % Add modified labels for conditions and sensors
        %-----------------------------------------------
        if con_idx2==n_cond2plot
            xlabel('Intelligibility / %','Interpreter', 'none', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
        else
            xticklabels([]);
        end

        if sens_idx == 1
            ylabel('Intelligibility / %','Interpreter', 'none', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold')
        else
            yticklabels([]);
        end

        if con_idx2 == 1
            title(sensor_labels{sens_idx}, 'FontSize', titleFontSize)
        end

        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', titleFontSize); % serves as title
        end
    
    end % Loop over sensors
end % Loop over conditions

% Colorbar logic
%---------------
for i = 1:numel(ax_handles)
    clim(ax_handles(i), zlimits);
end

% Define target axis and connect with colorbar
target_ax         = ax_handles(1, n_sens);
cb                = colorbar(target_ax);
cb.FontSize       = tickLabelFontSize;  
cb.Label.String   = "Hedges' g_{av}";
cb.Label.FontSize = axisLabelFontSize;
cb.Label.FontWeight = 'bold';

%% Subject-Level-statistic: Amount of significant contrasts against noise-floor
%--------------------------------------------------------------------------
% Count number of significant test against noise-floor

% Select field
%-------------
field = 'sorted';
% field = 'sorted_orig';

% Select condition for visualization
%-----------------------------------
% data is pooled across sessions
conditions2plot = {'ses-pooled'};

% Significance level
alpha_level = 0.05; 

% Define font sizes for plot elements
sgtitleFontSize   = 18; % Super-title for the whole figure
titleFontSize     = 18; % Title for each individual subplot
axisLabelFontSize = 14; % X and Y axis labels (e.g., 'SNR / dB')
tickLabelFontSize = 12; % The numbers on the axes (e.g., -20, -10, 0)
textBoxFontSize   = 8; % numbers inside the heatmap

% Find indices of conditions to keep
cond_idxs = ismember(conditions, conditions2plot);

% Thresholding (Binarize)
%------------------------
binary_map                                                                   = nan(size(stats_control_contrasts.(field).p_values_adj.subjects));
binary_map(stats_control_contrasts.(field).p_values.subjects < alpha_level)  = 1;
binary_map(stats_control_contrasts.(field).p_values.subjects >= alpha_level) = 0;
binary_map                                                                   = binary_map(:,cond_idxs,:,:);

% Pooling to create 2D Views (Calculate Percentage)
%--------------------------------------------------
% Dimensions of p_subset are: 1:Subj, 2:Cond, 3:Sens, 4:SNR
calc_pct = @(x, dims) squeeze(mean(x, dims, 'omitnan')) * 100;

% View A: Subjects x Sensors (Pool over Conditions(2) and SNRs(4))
data_subj_sens = calc_pct(binary_map, [2, 4]); 

% View B: Sensors x SNRs (Pool over Subjects(1) and Conditions(2))
data_sens_snr  = calc_pct(binary_map, [1, 2]);

% View C: Subjects x SNRs (Pool over Conditions(2) and Sensors(3))
data_subj_snr  = calc_pct(binary_map, [2, 3]);

% Define Ticks
subj_ticks = 1:n_subj;
sens_ticks = 1:n_sens;
snr_ticks  = 1:n_snrs_max;

% Visualization
%--------------------------------------------------------------------------
% Shared settings
clims           = [0 100]; % Percentages always 0-100
cbar_label_text = 'Percentage / %';
% my_colormap     = cool(256);
my_colormap     = parula(256);

figure('Name', 'Statistic for control conditions', 'Color', 'w');
colormap(my_colormap); % Apply the custom colormap globally to the figure
t = tiledlayout(1, 3, 'TileSpacing', 'normal', 'Padding', 'normal');

% Apply sgtitleFontSize
sgtitle(sprintf('Percentage of Significant Tests (p < %.2f / %s / %s)', alpha_level, strrep(field,'_','-'), strjoin(conditions2plot, ', ')), ...
        'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Tile 1: Subjects x Sensors
%---------------------------
ax1 = nexttile(1);
imagesc(ax1, data_subj_sens);
title(ax1, 'Interaction: Subjects x Sensors (Pooled Intelligibilities)', 'FontSize', titleFontSize);
xlabel(ax1, 'Sensors', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold'); 
ylabel(ax1, 'Subjects', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');

xticks(ax1, 1:n_sens); 
xticklabels(ax1, sensor_labels);
yticks(ax1, 1:n_subj); 
yticklabels(ax1, subjectnames);

cb1 = colorbar(ax1); 
ylabel(cb1, cbar_label_text, 'FontSize', axisLabelFontSize); % Colorbar label matches axis label size
axis(ax1, 'square'); clim(ax1, clims);

% Add values
add_heatmap_values(ax1, data_subj_sens, textBoxFontSize);

% Manual grid 1
ax1.FontSize   = tickLabelFontSize; % Apply tick font size
ax1.TickLength = [0 0];
xline(ax1, 0.5 : 1 : (n_sens+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha', 1);
yline(ax1, 0.5 : 1 : (n_subj+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha', 1);

% Tile 2: Sensors x Intelligibility
%----------------------------------
ax2 = nexttile(2);
imagesc(ax2, data_sens_snr);
title(ax2, 'Interaction: Sensors x Intelligibility (Pooled Subjects)', 'FontSize', titleFontSize);
xlabel(ax2, 'Intelligibility / %', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold'); 
ylabel(ax2, 'Sensors', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');

xticks(ax2, 1:n_snrs_max); 
xticklabels(ax2, unique_intelli_values);
yticks(ax2, 1:n_sens); 
yticklabels(ax2, sensor_labels);

cb2 = colorbar(ax2); 
ylabel(cb2, cbar_label_text, 'FontSize', axisLabelFontSize);
axis(ax2, 'square'); clim(ax2, clims);

% Add values 
add_heatmap_values(ax2, data_sens_snr, textBoxFontSize);

% Manual grid 2
ax2.FontSize = tickLabelFontSize;
ax2.TickLength = [0 0];
xline(ax2, 0.5 : 1 : (n_snrs_max+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha', 1);
yline(ax2, 0.5 : 1 : (n_sens+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha',1);

% Tile 3: Subjects x Intelligibility
%-----------------------------------
ax3 = nexttile(3);
imagesc(ax3, data_subj_snr);
title(ax3, 'Interaction: Subjects x Intelligibility (Pooled Sensors)', 'FontSize', titleFontSize);
xlabel(ax3, 'Intelligibility / %', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold'); 
ylabel(ax3, 'Subjects', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');

xticks(ax3, 1:n_snrs_max); 
xticklabels(ax3, unique_intelli_values);
yticks(ax3, 1:n_subj); 
yticklabels(ax3, subjectnames);

cb3 = colorbar(ax3); 
ylabel(cb3, cbar_label_text, 'FontSize', axisLabelFontSize);
axis(ax3, 'square'); clim(ax3, clims);

% Add values
add_heatmap_values(ax3, data_subj_snr, textBoxFontSize);

% Manual grid 3
ax3.FontSize = tickLabelFontSize;
ax3.TickLength = [0 0];
xline(ax3, 0.5 : 1 : (n_snrs_max+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha', 1);
yline(ax3, 0.5 : 1 : (n_subj+0.5), 'Color', [0.2 0.2 0.2], 'LineWidth', 0.5, 'Alpha', 1);

%% Subject-Level-statistic: Amount of significant contrasts
%--------------------------------------------------------------------------
% Depict percentage of significant tests or mean effect size per
% participant

 alpha_level = 0.05;

% Choose condition
%-----------------
condition2plot = 'ses-pooled';
con_idx        = find(ismember(conditions, condition2plot));
condition      = conditions{con_idx};

% Select data
%------------
% distributions for comparison only availabe for 'sorted'
field = 'sorted'; 

plot_style = 'imagesc'; 

% Select scaling
%---------------
% scaling = 'percentage';
scaling = 'absolute';

% Combination of snr and control level contrasts
%-----------------------------------------------
include_control_contrast4plot = true;
% include_control_contrast4plot = false;

% If p-values are combined - choose mcp-correction
%-------------------------------------------------
% mcp_method4fig = 'fdr';
mcp_method4fig = 'bonferroni-holm';
% mcp_method4fig = 'bonferroni';

% Other settings
%---------------
% Define font sizes for plot elements
sgtitleFontSize   = 24; 
titleFontSize     = 20; 
axisLabelFontSize = 20; 
tickLabelFontSize = 20; 
textBoxFontSize   = 14;

% my_colormap = cool(256);
my_colormap = parula(256);
nonsig_alpha_transparency = 1; % alpha level for non-significant voxels

% Preprocess data - Compute amount of significant test across participants
%--------------------------------------------------------------------------

% Get all p-values and correct together
%--------------------------------------------------------------------------
% SNR contrasts
if ~include_control_contrast4plot
    data1 = stats_snr_contrasts.(field).p_values_adj.subjects; 
else
    p_values_snr     = stats_snr_contrasts.(field).p_values.subjects;  % subjects x conditions x sensors x snrs x snrs
    p_values_control = stats_control_contrasts.(field).p_values.subjects; % subjects x conditions x sensors x snrs

    % Reshape Control to [21 x 3 x 3 x 6 x 1] to match SNR dimensions
    p_values_control_reshaped = reshape(p_values_control, [n_subj, n_cond, n_sens, n_snrs_max, 1]);
    % Concatenate along the 4th dimension (the last '6' becomes '7')
    p_combined = cat(5, p_values_snr, p_values_control_reshaped); % is now [21 x 3 x 3 x 6 x 7]
    % Apply MCP-correction per condition: Inside each condition, all 3*6*7 = 126 values are treated as one family.
    [p_combined_adj, ~] = apply_multiple_comparison_correction(p_combined, mcp_method4fig, 'per-condition', 2);
    % Disentangle (Slice back into original shapes)
    data1 = p_combined_adj(:, :, :, :, 1:n_snrs_max);
    data2 = squeeze(p_combined_adj(:, :, :, :, end));
    clear p_values_snr p_values_control p_values_control_reshaped p_combined p_combined_adj
end

% Thresholding (Binarize)
%------------------------
data1 = data1(: ,con_idx, :, :, :); 

% Binary map
binary_map1                       = nan(size(data1));
binary_map1(data1 < alpha_level)  = 1;
binary_map1(data1 >= alpha_level) = 0;

if strcmp(scaling,'percentage')
    binary_map1     = squeeze(mean(binary_map1, 1, 'omitnan')) * 100; % sum over subjects
    clims           = [0 100]; % Percentages always 0-100
    cbar_label_text = 'Percentage significant / %';
elseif strcmp(scaling,'absolute') 
    binary_map1     = squeeze(sum(binary_map1, 1, 'omitnan')); % sum over subjects
    clims           = [0 n_subj]; 
    cbar_label_text = 'Subjects significant';
end

% Compute average for contrast between neighbouring conditions
% 0-20, 20-40 etc.
rows = [2, 3, 4, 5, 6];
cols = [1, 2, 3, 4, 5];
% Convert pairs to linear indices
linear_idx = sub2ind([n_snrs_max, n_snrs_max], rows, cols);
% Calculate the mean
data_2d_avg_diag = mean(squeeze(binary_map1(:,linear_idx)), 2, 'omitnan');

% Control_contrasts
if include_control_contrast4plot
    data2 = squeeze(data2(:, con_idx, :, :)); 
    % Binary map
    binary_map2                       = nan(size(data2));
    binary_map2(data2 < alpha_level)  = 1;
    binary_map2(data2 >= alpha_level) = 0;

    if strcmp(scaling,'percentage')
        binary_map2 = squeeze(mean(binary_map2, 1, 'omitnan')) * 100; % sum over subjects
    elseif strcmp(scaling,'absolute') 
        binary_map2 = squeeze(sum(binary_map2, 1, 'omitnan')); % sum over subjects
    end

    % Merge both and larger map
    binary_map                  = nan(n_sens, n_snrs_max+1, n_snrs_max+1);
    binary_map(:, 2:end, 2:end) = binary_map1;
    binary_map(:, 2:end, 1)     = binary_map2;
    clear data1 binary_map1 data2 binary_map2

    row_range = 1:n_snrs_max + 1; 
    col_range = 1:n_snrs_max;

    colrow_labels    = [0, unique_intelli_values];
    % Transform into a cell array of strings for custom labeling
    colrow_labels    = arrayfun(@num2str, colrow_labels, 'UniformOutput', false);
    colrow_labels{1} = '(nd) 0';
else
    binary_map = binary_map1;
    clear data1 binary_map1

    row_range     = 1:n_snrs_max; 
    col_range     = 1:n_snrs_max -1; 
    colrow_labels = unique_intelli_values;
end

% Visualization
%--------------------------------------------------------------------------
figure('color', 'white', 'name', 'Percentage of Significant Tests', 'WindowState', 'maximized');
tiledlayout(1, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

sgtitle(sprintf('Percentage of Significant Tests (p < %.2f / %s / %s)', alpha_level, strrep(field,'_','-'), condition), ...
        'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Pre-allocate handles
ax_handles = gobjects(1, n_sens);
 
for sens_idx = 1:n_sens
    ax_handles(1, sens_idx) = nexttile; 
    ax                      = ax_handles(1, sens_idx); 
    ax.FontSize             = tickLabelFontSize;
    hold(ax, 'on');

    % Prepare Data
    data_2d              = squeeze(binary_map(sens_idx, : , :)); 
    [num_rows, num_cols] = size(data_2d);

    % Optional: Set upper triangel to nan
    data_2d(logical(triu(ones(size(data_2d))))) = nan;

    % Add average percentage - remove diagnoal and noise- noise contrast
    % (should ideally be 0 and therefore decrease avg percentage)
    data_2d_avg                                  = data_2d;
    data_2d_avg(logical(eye(size(data_2d_avg)))) = nan; % diagnonal
    data_2d_avg(2,1)                             = nan; % remove noise-noise condition
    data_2d_avg                                  = mean(data_2d, 'all', 'omitnan');

    % Core Plotting
    h = imagesc(ax, data_2d, clims);
    % Transparency: Hide nans AND the diagonal (make it white)
    h.AlphaData = ~isnan(data_2d) & ~logical(eye(size(data_2d)));
    colormap(ax, my_colormap);

    % Grid overlay
    x_coords = 0.5:1:num_cols+0.5;
    xline(ax, x_coords, 'k', 'LineWidth', 1); 
    y_coords = 0.5:1:num_rows+0.5;
    yline(ax, y_coords, 'k', 'LineWidth', 1);

    % Overlay text values (forced black as requested)
    add_heatmap_values(ax, data_2d(:, 1:end-1), textBoxFontSize, 'k');

    % Axes Limits & Formatting
    axis(ax, 'square');
    xlim(ax, [0.5, num_cols + 0.5]);
    ylim(ax, [0.5, num_rows + 0.5]);

    % Layout-Specific Labels 
    xticks(ax, 1:num_cols); 
    yticks(ax, 1:num_rows);
    xticklabels(ax, colrow_labels(col_range)); 
    yticklabels(ax, colrow_labels(row_range));

    % Shared Axis Logic: Only show Y-label on the first tile
    xlabel(ax, 'Intelligibility / %', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
    if sens_idx == 1
        ylabel(ax, 'Intelligibility / %', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
    else
        yticklabels(ax, []); % Remove redundant labels for internal tiles
    end

    axis square; 
    xlim([0.5, length(col_range) + 0.5]) 
    ylim([0.5, length(row_range) + 0.5]) 
    % Force rotation to 0 (Horizontal)
    set(ax_handles(sens_idx), 'XTickLabelRotation', 0); % force not to rotate

    if strcmp(plot_style,'imagesc')
        set(ax_handles(sens_idx), 'Box', 'off'); 
        set(ax_handles(sens_idx), 'TickLength', [0 0]); 
        a = axis; %// get axis size
        plot([a(1) a(2)],[a(3) a(3)],'w', 'linewidth', 1.5);                             
        plot([a(1) a(1)],[a(3) a(4)],'w', 'linewidth', 1.5); 
    end

    hold(ax, 'off');

    % Add modified labels for conditions and sensors
    %-----------------------------------------------
    xlabel('Intelligibility / %','Interpreter', 'none', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold');
    if sens_idx == 1
        ylabel('Intelligibility / %','Interpreter', 'none', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold')
    else
        yticklabels([]);
    end
    title(sprintf('%s (avg_{all}: %.1f / avg_{diag}: %.1f)', sensor_labels{sens_idx}, data_2d_avg, data_2d_avg_diag(sens_idx)), 'FontSize', titleFontSize, 'Interpreter', 'tex')
    % title(sensor_labels{sens_idx}, 'FontSize', titleFontSize)

    % Add modified labels 
    %--------------------
    if sens_idx == 1
        text('Units', 'normalized', ...
             'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
             'String', condition, ...
             'Rotation', 90, ...
             'HorizontalAlignment', 'center', ...
             'VerticalAlignment', 'bottom', ...
             'FontWeight', 'bold', ...
             'Interpreter', 'none', ...
             'FontSize', titleFontSize); % serves as title
    end

end % Loop over sensors

% Single Shared Colorbar 
% Link the color limits of all axes
cb_ax               = ax_handles(1, end); % Attach colorbar to the last axis
cb                  = colorbar(cb_ax);
cb.FontSize         = tickLabelFontSize;
cb.Label.String     = cbar_label_text;
cb.Label.FontSize   = axisLabelFontSize;
cb.Label.FontWeight = 'bold';

% Ensure all plots use the same scale
for sens_idx = 1:n_sens
    clim(ax_handles(1, sens_idx), clims);
end

%% Plot fit results: R-squared or fitted thresholds
%--------------------------------------------------------------------------

% Choose fit
%-----------
fit2plot = 'orig'; 
% fit2plot = 'dist';
% fit2plot = 'subset';

% Select type
%------------
metric2plot = 'rsquared';
% metric2plot = 'threshold';

%--------------------------------------------------------------------------
% Select data
switch metric2plot
    case 'rsquared'
        data2plot_all = results_fit.(fit2plot).rsquared_final;
        label         = 'R^2';
        x_min         = min(data2plot_all(:), [], 'omitnan');
        x_max         = 1.05; % R-squared cannot exceed 1
    case 'threshold'
        data2plot_all = results_fit.(fit2plot).psyfunc_threshold(:,:,:,1);
        label         = 'SRT_{neuro}';
        x_min         = min(data2plot_all(:), [], 'omitnan')-1;
        x_max         = max(data2plot_all(:), [], 'omitnan')+1;
end

% Plot final rsquared values as histogram
figure('Name', sprintf('Comparison of Fit Quality Across Sensors (%s, %s)', fit2plot, label), 'color', 'w');
t = tiledlayout(1, n_sens, 'TileSpacing', 'compact', 'Padding', 'normal'); 

% Pre-calculate global limits to ensure identical scaling
bin_edges  = linspace(x_min, x_max, 25); 
ax_handles = gobjects(1, n_sens);

for sens_idx = 1:n_sens
    ax_handles(sens_idx) = nexttile;
    
    % Extract and flatten data
    data2plot = data2plot_all(:,:,sens_idx);
    data2plot = data2plot(:);  
    % Calculate statistics
    mu = mean(data2plot, 'omitnan');
    md = median(data2plot, 'omitnan');
    sd = std(data2plot, 'omitnan');
    
    % Create Histogram with fixed bin edges for consistency
    bin_edges = linspace(x_min, x_max, 25); 
    histogram(data2plot, bin_edges, 'FaceColor', [0.4, 0.6, 0.8], 'EdgeColor', 'w');
    grid on; 
    hold on;
    axis square;
    
    % Add vertical lines and capture handles for legend
    h_md = xline(md, 'r', 'LineWidth', 2);
    h_mu = xline(mu, 'k--', 'LineWidth', 1.5);
    h_sd = xline(mu + sd, 'Color', [0.5 0.5 0.5], 'LineStyle', ':', 'LineWidth', 1.2);
    xline(mu - sd, 'Color', [0.5 0.5 0.5], 'LineStyle', ':', 'LineWidth', 1.2); % No handle needed for second SD line
    
    % Construct legend strings with values
    lbl_md    = sprintf('Median: %.3f', md);
    lbl_mu_sd = sprintf('Mean: %.3f \\pm %.3f', mu, sd);
    
    % Add Legend to upper left
    legend([h_md, h_mu, h_sd], {lbl_md, lbl_mu_sd, 'Std Dev'}, ...
           'Location', 'northwest', 'FontSize', 8, 'AutoUpdate', 'off');
    
    % Formatting
    title(sensor_labels{sens_idx}, 'Interpreter', 'none');
    xlabel(label, 'Interpreter', 'tex');
    if sens_idx == 1
        ylabel('Frequency');
    end
   
end
% Link X and Y axes so they share the same scale
linkaxes(ax_handles, 'xy');
xlim(ax_handles, [x_min, x_max]);
title(t, sprintf('Comparison of Fit Quality Across Sensors (%s, %s)', fit2plot, label), 'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'tex');
clear data2plot_all data2plot

% Plot values for multiple plots if available
%--------------------------------------------------------------------------
% Select data
switch metric2plot
    case 'rsquared'
        data2plot_all = results_fit.(fit2plot).rsquared;
        label         = 'R^2';
        % Filter out both NaN and -Inf to find the true global minimum
        y_min = min(data2plot_all(isfinite(data2plot_all)), [], 'all');
        y_max = 1.5; 
    case 'threshold'
        data2plot_all = results_fit.(fit2plot).thresholds;
        label         = 'SRT_{neuro}';
        y_min = min(data2plot_all(isfinite(data2plot_all)), [], 'all');
        y_max = max(data2plot_all(isfinite(data2plot_all)), [], 'all');
end

figure('Name', sprintf('Fitting Stability across Iterations (%s, %s)', fit2plot, label), 'Color', 'w');
t = tiledlayout(1, n_sens, 'TileSpacing', 'compact', 'Padding', 'normal'); 

ax_handles = gobjects(1, n_sens);
x_vec = 1:n_fits;

for sens_idx = 1:n_sens
    ax_handles(sens_idx) = nexttile;
    
    % Extract data: [Subj*Cond, Fits]
    data2plot = squeeze(data2plot_all(:,:,sens_idx,:));
    data2plot = reshape(data2plot, [], n_fits);
    
    % Remove infite values
    data2plot(~isfinite(data2plot)) = nan;

    % Calculate Mean and STD across the first dimension (subjects/conditions)
    mu = mean(data2plot, 1, 'omitnan');
    sd = std(data2plot, 0, 1, 'omitnan');
    
    hold on;
    % Plot STD Canal (Shaded Area)
    % Create polygon coordinates for fill: [x, fliplr(x)], [upper, fliplr(lower)]
    h_patch = fill([x_vec, fliplr(x_vec)], [mu + sd, fliplr(mu - sd)], [0.5, 0.5, 0.5], ...
                   'FaceAlpha', 0.3, 'EdgeColor', 'none', 'DisplayName', '\pm 1 STD');

    % Plot individual lines 
    plot(x_vec, data2plot, 'LineWidth', 0.5);
    
    % Plot Mean Curve
    h_mean = plot(x_vec, mu, 'Color', 'k', 'LineWidth', 2, 'DisplayName', 'Mean R^2');
    
    % Formatting
    title(sensor_labels{sens_idx}, 'Interpreter', 'none');
    grid on;
    axis square;
    
    if sens_idx == 1
        ylabel('$R^2$ Value', 'Interpreter', 'latex');
        legend([h_mean, h_patch], 'Location', 'southwest', 'Orientation', 'horizontal');
    end
    xlabel('Iteration (n\_fit)');
end

% Synchronize all axes to the same range
linkaxes(ax_handles, 'xy');
ylim(ax_handles, [y_min, y_max]);
xlim(ax_handles, [1, n_fits]);

title(t, sprintf('Fitting Stability across Iterations (%s, %s)', fit2plot, label), 'FontSize', 14, 'FontWeight', 'bold', 'Interpreter', 'tex');
clear dat2aplot_all data2plot

%% Visualize final Fits - Final Psychometric curves
%--------------------------------------------------------------------------

% Choose fit
%-----------
fit2plot = 'orig'; 
% fit2plot = 'dist';
% fit2plot = 'subset';

% Choose condition
%-----------------
% conditions2plot = conditions;
conditions2plot = {'ses-pooled'};

% Generate fitted curves
%--------------------------------------------------------------------------
final_fits                    = struct();
final_fits.snrs4plot          = cell(n_subj,1);
final_fits.psyfunc.corrs4plot = cell(n_subj, n_cond, n_sens);
final_fits.tangent.corrs4plot = cell(n_subj, n_cond, n_sens);
for sub_idx = 1:n_subj
    snr_map   = sub_snr_indices(sub_idx, :);
    snrs4fit  = snrs(sub_idx, snr_map);
    snrs4plot = linspace(snrs4fit(1) - 5, snrs4fit(end) + 5, 100); % add +- 5dB window
    final_fits.snrs4plot{sub_idx} = snrs4plot;
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens
            % Psychometric function
            fitObj = results_fit.(fit2plot).fitObj{sub_idx, con_idx, sens_idx};
            final_fits.psyfunc.corrs4plot{sub_idx, con_idx, sens_idx} = fitObj(snrs4plot)';
            % Tangent
            fitObj = results_fit.(fit2plot).tangent_func{sub_idx, con_idx, sens_idx};
            final_fits.tangent.corrs4plot{sub_idx, con_idx, sens_idx} = fitObj(snrs4plot);
            clear fitObj
        end % sensors
    end % conditions
    clear snrs4plot 
end % subjects

% Find Data and Calculate Axis Limits 
%------------------------------------
cond_idxs   = find(ismember(conditions, conditions2plot));
n_cond2plot = length(conditions2plot);

xlim_min = -45;
xlim_max = 5; 
% Consolidate all Correlation values for Y-limits
corrs4plot = final_fits.psyfunc.corrs4plot(:, cond_idxs, :);
corrs4plot = [corrs4plot{:}];
y_min      = min(corrs4plot(:));
y_max      = max(corrs4plot(:));
ylim_min   = y_min - 0.1 * (y_max - y_min);
ylim_max   = y_max + 0.1 * (y_max - y_min);

% Plot data
%--------------------------------------------------------------------------

% Define font sizes for plot elements
titleFontSize     = 24; % Title for each individual subplot
axisLabelFontSize = 20; % X and Y axis labels (e.g., 'SNR / dB')
tickLabelFontSize = 20; % The numbers on the axes (e.g., -20, -10, 0)
legendFontSize    = 18; % Legend text
textBoxFontSize   = 18; % The Spearman correlation text box
markerSize        = 5;

figure('color', 'white', 'Name', sprintf('Fitted final psychometric functions (%s)', fit2plot), 'WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens);
ax_handles = gobjects(n_cond2plot, n_sens);

h_good   = []; 
h_bad    = [];
h_thresh = []; 

for con_idx2 = 1:n_cond2plot
    con_idx   = cond_idxs(con_idx2);
    condition = conditions{con_idx};
    
    for sens_idx = 1:n_sens
        ax_handles(con_idx2, sens_idx)                      = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize             = tickLabelFontSize;
        ax_handles(con_idx2, sens_idx).TickLabelInterpreter = 'latex';

        % Initialize counters for this specific tile
        is_good_data     = stats_srt_comparisons.(fit2plot).intra_sensor.mask;
        count_good       = sum(is_good_data(:, con_idx, sens_idx), "all");
        count_bad        = sum(~is_good_data(:, con_idx, sens_idx), "all");
        count_not_fitted = 0;

        hold on;
        for sub_idx = 1:n_subj
    
            snrs4plot  = final_fits.snrs4plot{sub_idx};
            corrs4plot = final_fits.psyfunc.corrs4plot{sub_idx, con_idx, sens_idx};

            if all(isnan(corrs4plot))
                count_not_fitted = count_not_fitted + 1;
            end
    
            threshold4plot      = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 1);
            threshold4plot_corr = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 2);
    
            if is_good_data(sub_idx, con_idx, sens_idx)
                p = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", "-", 'Color', 'k');
                % Capture handle for legend
                if isempty(h_good)
                    h_good = p; 
                end 
                p_thresh = plot(threshold4plot, threshold4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color',  'k', 'Marker', 'o', 'MarkerSize', markerSize, 'MarkerFaceColor', 'r');
                if isempty(h_thresh)
                    h_thresh = p_thresh; 
                end 
            else
                p = plot(snrs4plot, corrs4plot, 'LineWidth', 1, "LineStyle", "-", 'Color', [0.7 0.7 0.7], 'DisplayName', 'Bad fit');
                if isempty(h_bad)
                    h_bad = p; 
                end 
                plot(threshold4plot, threshold4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color',  [0.7 0.7 0.7], 'Marker', 'o', 'MarkerSize', markerSize, 'MarkerFaceColor', 'r');
                if isempty(h_thresh)
                    h_thresh = p_thresh; 
                end 
            end  
    
        end

        % Add text field in the lower right corner
        % Using 'normalized' units (0,0 is bottom-left, 1,1 is top-right)
        text_str = sprintf('Good: %d / Bad: %d / Not present: %d', count_good, count_bad, count_not_fitted);
        text(0.97, 0.01, text_str, ...
            'Units', 'normalized', ...
            'HorizontalAlignment', 'right', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', textBoxFontSize * 0.8, ... 
            'BackgroundColor', 'none', ... % Semi-transparent white box for readability [1 1 1 0.6]
            'EdgeColor', 'none', ...
            'Interpreter', 'latex');

        if con_idx2==n_cond2plot
            xlabel('SNR / dB', 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
        else
            xticklabels([]);
        end

        if sens_idx == 1
            if apply_abs
                ylabel(sprintf('$\\left|r_{%s}\\right|$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
            else
                ylabel(sprintf('$r_{%s}$', corr_metric), 'FontSize', axisLabelFontSize, 'FontWeight', 'bold', 'Interpreter', 'latex');
            end
        else
            yticklabels([]);
        end

        xlim([xlim_min, xlim_max]); 
        ylim([ylim_min, ylim_max]);

        hold off;
        box on;
        grid on;
        grid minor;
        if n_cond2plot == 1
            axis square;
        end

        if con_idx2 == 1
            title(sensor_labels{sens_idx}, 'FontSize', titleFontSize, 'Interpreter', 'latex')
        end

        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.17, 0.5], ... % X, Y position relative to the axes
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

% Final Global Legend 
% Check across all iterations what handles were actually created
legend_handles = [];
legend_labels  = {};
if ~isempty(h_good)
    legend_handles(end+1) = h_good;
    legend_labels{end+1}  = 'Psychometric Function';
end
if ~isempty(h_bad)
    legend_handles(end+1) = h_bad;
    legend_labels{end+1}  = 'Bad Fit';
end
if ~isempty(h_thresh)
    legend_handles(end+1) = h_thresh;
    legend_labels{end+1}  = '$SRT_{neuro}$';
end
if ~isempty(legend_handles)
    legend(ax_handles(1,1), legend_handles, legend_labels, 'FontSize', legendFontSize, 'location','northwest', 'Interpreter', 'latex');
end

% sgtitle(sprintf('Fitted final psychometric functions (%s)', fit2plot), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');
clear is_good_data

%% Visualize individual Fits - Fit Iterations
%--------------------------------------------------------------------------

% Choose fit
%-----------
fit2plot = 'orig'; 
% fit2plot = 'dist';
% fit2plot = 'subset';

% Choose condition
%-----------------
conditions2plot = conditions;
% conditions2plot = {'ses-pooled'};

% Define font sizes for plot elements
sgtitleFontSize   = 18; % Super-title for the whole figure
titleFontSize     = 18; % Title for each individual subplot
axisLabelFontSize = 14; % X and Y axis labels (e.g., 'SNR / dB')
tickLabelFontSize = 12; % The numbers on the axes (e.g., -20, -10, 0)
legendFontSize    = 8; % Legend text
textBoxFontSize   = 12; % The Spearman correlation text box

% Generate fitted curves
%--------------------------------------------------------------------------
for sub_idx = 1:n_subj

    subject   = subjectnames{sub_idx};
    snr_map   = sub_snr_indices(sub_idx, :);
    snrs4fit  = snrs(sub_idx, snr_map);
    snrs4plot = linspace(snrs4fit(1) - 5, snrs4fit(end) + 5, 100); % add +- 5dB window
    corrs4plot_all = cell(n_cond, n_sens);
    
    for con_idx = 1:n_cond
        for sens_idx = 1:n_sens
            % Extract fits
            params    = results_fit.(fit2plot).all_fits_params{sub_idx, con_idx, sens_idx};
            data2plot = nan(n_fits, length(snrs4plot));
            for fit_idx = 1:n_fits
                % Extract the coefficients for the first fit
                c = params.coeffs(fit_idx, :);
                % Compute the Y-values using the eval handle
                data2plot(fit_idx, :) = params.eval(c, snrs4plot);
            end
            corrs4plot_all{con_idx, sens_idx} = data2plot;
            clear params data2plot
        end % sensors
    end % conditions
    
    % Find Data and Calculate Axis Limits 
    %------------------------------------
    cond_idxs   = find(ismember(conditions, conditions2plot));
    n_cond2plot = length(conditions2plot);
    
    xlim_min = min(snrs4plot, [], 'all');
    xlim_max = max(snrs4plot, [], 'all');
    % Consolidate all Correlation values for Y-limits
    corrs4plot = corrs4plot_all(cond_idxs, :);
    corrs4plot = [corrs4plot{:}];
    y_min      = min(corrs4plot(:));
    y_max      = max(corrs4plot(:));
    ylim_min   = y_min - 0.1 * (y_max - y_min);
    ylim_max   = y_max + 0.1 * (y_max - y_min);
    
    % Plot data
    %--------------------------------------------------------------------------
    
    figure('color', 'white', 'Name', sprintf('Fitted psychometric functions (%s, %s)', subject, fit2plot), 'WindowState', 'maximized');
    tiledlayout(n_cond2plot, n_sens);
    ax_handles = gobjects(n_cond2plot, n_sens);
  
    for con_idx2 = 1:n_cond2plot
        con_idx   = cond_idxs(con_idx2);
        condition = conditions{con_idx};
        
        for sens_idx = 1:n_sens
            ax_handles(con_idx2, sens_idx) = nexttile; 
            ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;
    
            corrs4plot          = corrs4plot_all{con_idx, sens_idx};
            threshold4plot      = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 1);
            threshold4plot_corr = results_fit.(fit2plot).psyfunc_threshold(sub_idx, con_idx, sens_idx, 2);
        
            thresh_std = results_fit.(fit2plot).thresholds_std(sub_idx, con_idx, sens_idx);
    
            hold on;
            p_data   = plot(snrs4plot', corrs4plot', 'LineWidth', 1, "LineStyle", "-", 'Color', 'k');
            p_thresh = errorbar(threshold4plot, threshold4plot_corr, [], [], thresh_std, thresh_std, ...
                                'Color', 'r', ...              
                                'LineWidth', 1.5, ...
                                'CapSize', 6, ...
                                'Marker', 'o', ...             
                                'MarkerSize', 5, ...           
                                'MarkerFaceColor', 'r', ...    
                                'MarkerEdgeColor', 'k');       
    
            % p_std    = errorbar(threshold4plot, threshold4plot_corr, [], [], thresh_std, thresh_std, 'Color', 'r', 'LineWidth', 1.5, 'CapSize', 6);
            % p_thresh = plot(threshold4plot, threshold4plot_corr, 'LineWidth', 1, "LineStyle", "none", 'Color',  'k', 'Marker', 'o', 'MarkerSize', 2, 'MarkerFaceColor', 'r');
            % 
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
    
            xlim([xlim_min, xlim_max]); 
            ylim([ylim_min, ylim_max]);
    
            hold off;
            box on;
            grid on;
            grid minor;
            if n_cond2plot == 1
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
    
            % Add legend
            %-----------
            if sens_idx == 1 && con_idx2 == 1
                legend_handles = [];
                legend_labels  = {};
                
                % Use only the first handle of p_data for the legend
                if ~isempty(p_data)
                    legend_handles(end+1) = p_data(1); 
                    legend_labels{end+1}  = 'Psychometric Function Iterations';
                end
                
                if ~isempty(p_thresh)
                    legend_handles(end+1) = p_thresh;
                    legend_labels{end+1}  = 'Final Threshold Estimate';
                end
                
                if ~isempty(legend_handles)
                    % Added 'AutoUpdate', 'off' to prevent future plots from adding entries
                    legend(legend_handles, legend_labels, 'FontSize', legendFontSize, 'Location', 'northwest', 'AutoUpdate', 'off');
                end
            end
    
        end % sensors
    
    end % conditions
    linkaxes(ax_handles(:), 'xy');
    sgtitle(sprintf('Fitted psychometric functions (%s, %s)', subject, fit2plot), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

end % subjects

%% Compare estimated thresholds for SRTneuro (sorted vs. sorted-orig)
%--------------------------------------------------------------------------

% Choose condition
%-----------------
conditions2plot = {'ses-01','ses-02','ses-pooled'};
% conditions2plot = {'ses-pooled'};

% Choose whether difference should be computed using absolute value
%------------------------------------------------------------------
use_absolute_diff = false;

% Apply Goodness of Data
%-----------------------
% Correst first condition
is_good_data1 = stats_srt_comparisons.('orig').intra_sensor.mask; 
fprintf('Amount of good data for analysis: %.1f%%.\n', 100*sum(is_good_data1(:), "all")/n_tasks);
% Correct second condition
is_good_data2 = stats_srt_comparisons.('dist').intra_sensor.mask; 
fprintf('Amount of good data for analysis: %.1f%%.\n', 100*sum(is_good_data2(:), "all")/n_tasks);

% Define font sizes for plot elements
%------------------------------------
markerSize        = 10;
sgtitleFontSize   = 18; 
titleFontSize     = 18; 
axisLabelFontSize = 14; 
tickLabelFontSize = 14; 
legendFontSize    = 14; 
textBoxFontSize   = 12; 

marker_good_fit = 'x';
marker_bad_fit  = '*';

cond_idxs   = find(ismember(conditions, conditions2plot));
n_cond2plot = length(conditions2plot);
cmap        = distinguishable_colors(n_subj);

% Scatter Plot - Sorted-orig vs. Sorted condition 
%--------------------------------------------------------------------------
srts1_all = squeeze(results_fit.('orig').psyfunc_threshold(:, :, :, 1)); % subjects x conditions x sensors
srts2_all = squeeze(results_fit.('dist').psyfunc_threshold(:, :, :, 1));

% Global axis limits
%-------------------
% Include all data, also outliers
x_full_range = srts1_all(:,cond_idxs,:); 
y_full_range = srts2_all(:,cond_idxs,:); 
all_data     = [x_full_range(:); y_full_range(:)];
global_min   = min(all_data, [], 'omitnan');
global_max   = max(all_data, [], 'omitnan');
% Add a uniform 10% buffer to the total range
buffer       = 0.1 * (global_max - global_min);
ax_limit_min = global_min - buffer;
ax_limit_max = global_max + buffer;
xlim_min     = ax_limit_min;
xlim_max     = ax_limit_max;
ylim_min     = ax_limit_min;
ylim_max     = ax_limit_max;

figure('color','white','name','Comparison of fitted SRT_{neuro}','WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

% Pre-allocate handles
ax_handles        = gobjects(n_cond2plot, n_sens);
is_legend_created = false;

% Check for bad fits in legend
if any(~(is_good_data1(:, cond_idxs, sens_idx) & is_good_data2(:, cond_idxs, sens_idx)), 'all')
    add_bad_fit_label = true;
    legend_handles    = gobjects(n_subj + 1, 1);
    legend_names      = [subjectnames, {'bad fit'}];
else
    add_bad_fit_label = false;
    legend_handles    = gobjects(n_subj, 1);
    legend_names      = subjectnames;
end

for con_idx2 = 1:n_cond2plot
    condition = conditions2plot{con_idx2};
    con_idx   = cond_idxs(con_idx2);

    for sens_idx = 1:n_sens
        ax_handles(con_idx2, sens_idx)          = nexttile; 
        ax_handles(con_idx2, sens_idx).FontSize = tickLabelFontSize;

        hold on;

        % Add Reference Identity Line and test-retest corridor
        %-----------------------------------------------------
        % Define the range for the lines based on plot limits
        ref_lims = [min([xlim_min, ylim_min]), max([xlim_max, ylim_max])];
        
        std2plot        = mean(squeeze(results_fit.('subset').thresholds_std(:, con_idx, sens_idx)), 1); % Take maximum across 3 sensors
        trt_reliability = sqrt(2)*std2plot;

        plot(ref_lims, ref_lims + trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
        plot(ref_lims, ref_lims - trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
        
        % Plot Identity Line (x == y)
        plot(ref_lims, ref_lims, 'Color', [0.7 0.7 0.7], 'LineStyle', '-', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        
        % Add label
        vis_min = max(xlim_min, ylim_min);
        vis_max = min(xlim_max, ylim_max);
        x_lab   = vis_min + 0.90 * (vis_max - vis_min);
        
        text(x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize - 1, ...
            'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
            'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

        text(x_lab-trt_reliability, x_lab-2*trt_reliability, 'test-retest', 'Rotation', 45, 'FontSize', textBoxFontSize - 1, ...
            'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
            'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

        % Select mask
        %------------
        mask = squeeze(is_good_data1(:, con_idx, sens_idx) & is_good_data2(:, con_idx, sens_idx));

        % Create proxy plots for the legend on the very first subplot
        if ~is_legend_created
            for sub_idx_leg = 1:n_subj
                % Plot an invisible point styled like a "good fit"
                legend_handles(sub_idx_leg) = plot(NaN, NaN, ...
                    'LineWidth', 1.5, 'LineStyle', 'none', ...
                    'Color', cmap(sub_idx_leg,:), 'Marker', marker_good_fit, 'MarkerSize', markerSize);
            end
            % Check for bad fits in legend
            if add_bad_fit_label
                legend_handles(sub_idx_leg + 1) = plot(NaN, NaN, ...
                        'LineWidth', 1.5, 'LineStyle', 'none', ...
                        'Color', [0.5,0.5,0.5], 'Marker', marker_bad_fit, 'MarkerSize', markerSize);
            end
            is_legend_created = true; % Set flag so this doesn't run again
        end

        % Plot each subject in different color
        %-------------------------------------
        srts1 = srts1_all(:, con_idx, sens_idx);
        srts2 = srts2_all(:, con_idx, sens_idx);

        for sub_idx = 1:n_subj      
            if mask(sub_idx) % good   
                plot(srts1(sub_idx), srts2(sub_idx), 'LineWidth', 1.5, "LineStyle", "none", 'Color', cmap(sub_idx,:), 'Marker', marker_good_fit, 'MarkerSize', markerSize);
            else % bad
                plot(srts1(sub_idx), srts2(sub_idx), 'LineWidth', 1.5, "LineStyle", "none", 'Color', [0.5, 0.5, 0.5], 'Marker', marker_bad_fit, 'MarkerSize', markerSize);
            end
        end
                
        hold off;

        % Compute and display Correlation value
        %--------------------------------------
        n_samples = sum(mask);

        % Add correlation and p-value into plot 
        if n_samples > 1 % Check if there's enough data to correlate
            [r_val, p_val] = corr(srts1(mask), srts2(mask), 'Type', 'Pearson');
           
            if p_val < 0.001
                p_exp     = ceil(log10(p_val));
                p_val_str = sprintf('p < 10^{%d}', p_exp);
            else
                p_val_str = sprintf('p = %.3f', p_val);
            end

            stat_string = sprintf('Pearson (N=%d):\n$\\rho \\approx %.2f~(%s)$', n_samples, r_val, p_val_str);
        else
            stat_string = sprintf('Pearson (N=%d):\nN/A (insufficient data)', n_samples);
        end

        text(0.6, 0.1, stat_string, ...
             'Units', 'normalized', ... % Position relative to the axes
             'VerticalAlignment', 'top', ...
             'HorizontalAlignment', 'left', ...
             'BackgroundColor', 'white', ...
             'EdgeColor', 'black', ...
             'Interpreter', 'latex', ...
             'FontSize', textBoxFontSize);

        % Add modified labels for conditions and sensors
        %-----------------------------------------------
        if con_idx2==n_cond2plot
            xlabel('SRT_{neuro} (orig) / dB', 'Interpreter', 'tex');
        else
            xticklabels([]);
        end

        if sens_idx == 1
            ylabel('SRT_{neuro} (distr.) / dB', 'Interpreter', 'tex');
        else
            yticklabels([]);
        end

        box on;
        grid on;
        grid minor;
        axis square;
  
        ylim([ylim_min, ylim_max]);
        xlim([xlim_min, xlim_max]);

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
                 'FontSize', titleFontSize); % serves as title
        end

    end % Loop over sensors
end % Loop over conditions

% Add this line to link all axes
linkaxes(ax_handles(:), 'xy');

lgd             = legend(legend_handles, legend_names, 'FontSize', 12);
lgd.Layout.Tile = 'east'; 
lgd.NumColumns  = 1;

sgtitle('Comparison of fitted SRT_{neuro}', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold', 'Interpreter', 'tex');

% Difference - Sorted-orig vs. Sorted condition 
%--------------------------------------------------------------------------

% Global Axis Limits & Binning
%-----------------------------
raw_diff_all = srts1_all(:, cond_idxs, :) - srts2_all(:, cond_idxs , :);

if use_absolute_diff
    diff_all     = abs(raw_diff_all);
    x_min_global = 0;
    x_max_global = ceil(max(diff_all, [], 'all','omitnan'));
    x_label_str  = '|SRT_{orig} - SRT_{distr.}| / dB';
else
    % For raw diff, we center the bins and limits around the max spread
    diff_all     = raw_diff_all;
    limit_val    = ceil(max(abs(diff_all), [], 'all', 'omitnan'));
    x_min_global = -limit_val;
    x_max_global = limit_val;
    x_label_str  = '(SRT_{orig} - SRT_{distr.}) / dB';
end

bin_edges     = x_min_global:1:x_max_global;
bin_positions = bin_edges(1:end-1) + 0.5;

figure('color','white','name','Comparison of fitted SRT_{neuro} - Difference','WindowState', 'maximized');
tiledlayout(n_cond2plot, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');

ax_handles = gobjects(n_cond2plot, n_sens);
max_count  = 0; 

for con_idx2 = 1:n_cond2plot
    condition = conditions2plot{con_idx2};
    con_idx   = cond_idxs(con_idx2);

    for sens_idx = 1:n_sens
        ax = nexttile;
        ax_handles(con_idx2, sens_idx) = ax;
        ax.FontSize = tickLabelFontSize; 
        hold(ax, 'on');

        % Select mask
        %------------
        mask = squeeze(is_good_data1(:, con_idx, sens_idx) & is_good_data2(:, con_idx, sens_idx));

        % Data Selection
        %---------------
        srts1 = srts1_all(:, con_idx, sens_idx);
        srts2 = srts2_all(:, con_idx, sens_idx);

        if use_absolute_diff
            difference_good = abs(srts1(mask) - srts2(mask));
            difference_bad  = abs(srts1(~mask) - srts2(~mask));
        else
            difference_good = srts1(mask) - srts2(mask);
            difference_bad  = srts1(~mask) - srts2(~mask);
        end

        % Compute Statistics (only on good data)
        %---------------------------------------
        mean_diff   = mean(difference_good, 'omitnan');
        std_diff    = std(difference_good, 'omitnan');
        median_diff = median(difference_good, 'omitnan');
        % Taking abs or not doesnt matter cause it is squared anyway
        rmse_val = sqrt(mean(difference_good.^2, 'omitnan'));

        % Left Axis: Create Stacked Bar Chart 
        %------------------------------------
        yyaxis left
        % Calculate counts for both groups using the same bins
        counts_good = histcounts(difference_good, bin_edges);
        counts_bad  = histcounts(difference_bad, bin_edges);

        h_bar = bar(bin_positions, [counts_good(:), counts_bad(:)], 1, 'stacked', ...
                    'EdgeColor', [0.2 0.2 0.2], 'LineWidth', 0.8);
        % Set colors
        h_bar(1).FaceColor = [0.6 0.6 0.6];
        h_bar(2).FaceColor = [0.9 0.9 0.9];

        max_count = max([max_count, max(counts_good + counts_bad)]);

        % Plot Statistical Lines 
        %-----------------------
        % Plot Mean Line 
        xline(mean_diff, 'Color', [0, 0.2, 0.6], 'LineWidth', 2.5, 'LineStyle', '-', ...
              'Label', sprintf('Mean = %.1f \\pm %.1f', mean_diff, std_diff), ...
              'LabelVerticalAlignment', 'bottom', 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');
        
        % Mean SD boundaries
        lower_sd = mean_diff - std_diff;
        if use_absolute_diff % Only clip at zero if using absolute differences
            lower_sd = max(0, lower_sd); 
        end
        xline(mean_diff + std_diff, 'Color', [0, 0.2, 0.6], 'LineStyle', '--', 'LineWidth', 1.2, 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');
        xline(lower_sd, 'Color', [0, 0.2, 0.6], 'LineStyle', '--', 'LineWidth', 1.2, 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');

        % Plot Median Line 
        median_label = sprintf('Median = %.1f', median_diff);
        xline(median_diff, 'Color', [0, 0.5, 0], 'LineWidth', 2, 'LineStyle', '-', ...
              'Label', median_label, 'LabelVerticalAlignment', 'top', ...
              'FontSize', tickLabelFontSize, 'FontWeight', 'bold');

        gca.YAxis(1).Color = 'k';

        % Right Axis: Cumulative Distribution (only good data)
        %-----------------------------------------------------
        yyaxis right % Switch to right axis before plotting red line
        n_good      = sum(counts_good);
        cum_percent = [0, (cumsum(counts_good) / n_good) * 100];
        plot(bin_edges, cum_percent, 'r-o', 'LineWidth', 1.5, 'MarkerFaceColor', 'r', 'MarkerSize', 4);

        % Determine Position and Alignment based on Plot Type
        %----------------------------------------------------
        if use_absolute_diff
            % Absolute Difference: Position Top-Right
            txt_pos = [0.75, 0.9]; 
        else
            % Raw Difference: Position Top-Left
            txt_pos = [0.02, 0.95]; 
        end

        % Calculate subjects < 3dB (using only valid "good" data)
        n_less_3dB = sum(abs(difference_good) < 3);

        text(txt_pos(1), txt_pos(2), ...
            {'Incl. subjects:', ...
             sprintf('%d/%d (%.0f%%)', n_good, n_subj, n_good/n_subj*100), ...
            'diff. < \pm3 dB:', ...
             sprintf('%d/%d (%.0f%%)', n_less_3dB, n_good, n_less_3dB/n_good*100), ...
             sprintf('RMSE = %.1f dB', rmse_val)}, ...
             'Units', 'normalized', ...
             'HorizontalAlignment', 'left', ...
             'VerticalAlignment', 'top', ...
             'BackgroundColor', 'white', ...
             'EdgeColor', [0.5 0.5 0.5], ...
             'FontSize', textBoxFontSize, ...
             'FontWeight', 'normal', ...
             'Interpreter', 'tex'); 

        % Formatting
        %-----------
        title(sensor_labels{sens_idx}, 'FontWeight', 'bold', 'FontSize', titleFontSize);
        grid on; 
        grid minor;
        xlim([x_min_global, x_max_global])
        xticks(bin_edges);

        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.1, 0.5], ... 
                 'String', condition, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize', titleFontSize); 
        end
        
    end % Loop over sensors
end % Loop over conditions

% Uniform Formatting & Axis Linking
%----------------------------------
% Filter to ensure we only work with valid Cartesian Axes
valid_axes = ax_handles(isgraphics(ax_handles, 'axes'));
linkaxes(valid_axes, 'xy');

for i = 1:numel(valid_axes)
    ax = valid_axes(i);
    
    if n_cond2plot == 1
        axis(ax, 'square'); 
    end
    box(ax, 'on');     
    
    % Fix Left Axis (Count)
    yyaxis(ax, 'left');
    ylim(ax, [0, max_count + 0.8]);
    ax.YColor = 'k';
    ax.YAxis(1).FontWeight = 'bold';
    
    [row, col] = ind2sub([n_cond2plot, n_sens], i);
    
    if col > 1
        ax.YAxis(1).TickLabels = []; 
    else
        ylabel(ax, 'Count', 'FontWeight', 'bold', 'FontSize', axisLabelFontSize);
    end
    
    if row == n_cond2plot
        xlabel(ax, x_label_str, 'FontWeight', 'bold', 'FontSize', axisLabelFontSize);
    end
    
    % Fix Right Axis (Cumulative %)
    yyaxis(ax, 'right');
    ylim(ax, [0, 100]);
    ax.YAxis(2).TickValues = 0:10:100;
    ax.YAxis(2).Color      = 'r';
    ax.YAxis(2).FontWeight = 'bold';
    
    if col < n_sens
        ax.YAxis(2).TickLabels = []; 
    else
        ylabel(ax, 'Cumulative Percentage / %', 'FontWeight', 'bold', 'FontSize', axisLabelFontSize, 'Color', 'r');
    end
    
    ax.Layer = 'top'; 
    grid(ax, 'on');
end

% Add Global Legend at the Bottom 
%--------------------------------
lgd = legend(h_bar, {'Valid (Included in Statistic)', 'Rejected (Excluded from Statistic)'}, ...
    'Orientation', 'horizontal', ...
    'Location', 'southoutside', ...
    'FontSize', legendFontSize);
lgd.Layout.Tile = 'south'; 

sgtitle('Comparison of fitted SRT_{neuro} - Difference', 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

clear is_good_data1 is_good_data2

%% Summary Plot: SRTneuro vs. SRTbeh
%--------------------------------------------------------------------------

% Choose SRTneuro datatype for comparison
%----------------------------------------
field = 'orig';
% field = 'dist';
% field = 'subset';

% Choose condition
%-----------------
condition2plot = 'ses-pooled';

% Set test-retest reliability for plot
%-------------------------------------
% -> will be added to SRT_neuro std estimate (var(x + y) = var(x) + var(y) + 2 cov(x,y) / cov is omitted
% Check out:
% Ooster, Jasper, et al. "Speech audiometry at home: Automated listening tests
% via smart speakers with normal-hearing and hearing-impaired listeners." 
% Trends in Hearing 24 (2020): 2331216520970011.
trt_reliability_olsa = 1; % female natural olsa

% Define font sizes for plot elements
%------------------------------------
markerSize        = 200;
sgtitleFontSize   = 20; 
titleFontSize     = 20; 
axisLabelFontSize = 20; 
tickLabelFontSize = 18; 
legendFontSize    = 10; 
textBoxFontSize   = 14; 

cond_idx = find(ismember(conditions, condition2plot));

% (1) Correlatio SRTneuro vs. SRTbeh
%--------------------------------------------------------------------------
markers     = {'o','s','d'};
txt_markers = {'o', char(9633), char(9674)}; 
% Now create the Main Data Boxchart on top
sens_colors = [0.20, 0.40, 0.80;  % MEG
               0.80, 0.20, 0.20;  % EEG
               0.20, 0.80, 0.20]; % ear-EEG

srts1_all = squeeze(srts_beh(:, con_idx));
srts2_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, :, 1));

% Global axis limits
%-------------------
is_good_data = stats_srt_comparisons.(field).intra_sensor.mask;
% Apply mask
y_full_range = srts2_all(squeeze(is_good_data(:, con_idx, :)));
x_full_range = srts1_all; 
all_data     = [x_full_range(:); y_full_range(:)];
global_min   = min(all_data, [], 'omitnan');
global_max   = max(all_data, [], 'omitnan');
% Add a uniform 10% buffer to the total range
buffer       = 0.1 * (global_max - global_min);
ax_limit_min = global_min - buffer;
ax_limit_max = global_max + buffer;
xlim_min     = ax_limit_min;
xlim_max     = ax_limit_max;
ylim_min     = ax_limit_min;
ylim_max     = ax_limit_max;

% Prepare legend 
legend_handles = [];
legend_labels  = {};

clear gca
figure('color','white','name','Comparison of fitted SRT_{neuro} and SRT_{beh}','WindowState', 'maximized');
tiledlayout(1, 3, 'TileSpacing', 'normal', 'Padding', 'normal');
% ax          = gca;
ax          = nexttile;
ax.FontSize = tickLabelFontSize;
hold(ax, 'on'); 

% Add Reference Identity Line and test-retest corridor
%-----------------------------------------------------
% Define the range for the lines based on plot limits
ref_lims = [min([xlim_min, ylim_min]), max([xlim_max, ylim_max])];

std2plot        = max(mean(squeeze(results_fit.('subset').thresholds_std(:, con_idx, :)), 1), [], 'all'); % Take maximum across 3 sensors
trt_reliability = sqrt(std2plot^2 + trt_reliability_olsa^2);

plot(ref_lims, ref_lims + trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
plot(ref_lims, ref_lims - trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');

% Plot Identity Line (x == y)
plot(ref_lims, ref_lims, 'Color', [0.7 0.7 0.7], 'LineStyle', '-', 'LineWidth', 1.5, 'HandleVisibility', 'off');

% Add label
vis_min = max(xlim_min, ylim_min);
vis_max = min(xlim_max, ylim_max);
x_lab   = vis_min + 0.90 * (vis_max - vis_min);

text(x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
    'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
    'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

text(x_lab-trt_reliability, x_lab, 'test-retest', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
    'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
    'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

for sens_idx = 1:n_sens
   
    % Select mask
    %------------
    srts1 = srts1_all;
    srts2 = srts2_all(:, sens_idx);
    mask  = squeeze(is_good_data(:, con_idx, sens_idx));

    scatter(srts1(mask), srts2(mask), ...
            markerSize, ... 
            'MarkerFaceColor', sens_colors(sens_idx, :), ...
            'MarkerEdgeColor', 'k', ...
            'MarkerFaceAlpha', 1, ... 
            'MarkerEdgeAlpha', 1, ...
            'Marker', markers{sens_idx});

    if any(~mask)
        scatter(srts1(~mask), srts2(~mask), ...
                markerSize, ... 
                'MarkerFaceColor', [0.8, 0.8, 0.8], ...
                'MarkerEdgeColor', [0.4, 0.4, 0.4], ...
                'MarkerFaceAlpha', 0.3, ...
                'MarkerEdgeAlpha', 1, ...
                'Marker', markers{sens_idx}, ...
                'HandleVisibility', 'off');              
    end

    % Statistics 
    %-----------
    n_good = sum(mask);
    r_val  = stats_srt_comparisons.(field).intra_sensor.r(con_idx, sens_idx);
    p_val  = stats_srt_comparisons.(field).intra_sensor.p_adj(con_idx, sens_idx);
    stars  = get_significance_stars(p_val);

    % Dummy legend
    %-------------
    rgb       = sens_colors(sens_idx, :);
    color_str = sprintf('\\color[rgb]{%.2f,%.2f,%.2f}', rgb(1), rgb(2), rgb(3));

    h1 = scatter(ax, NaN, NaN, markerSize, ...
                 'MarkerFaceColor', sens_colors(sens_idx, :), ...
                 'MarkerEdgeColor', 'k', 'Marker', markers{sens_idx});
    h2 = plot(ax, NaN, NaN, 'Color', 'none'); 
 
    legend_handles = [legend_handles, h1, h2];
    
    % Line 1: Sensor Name
    legend_labels{end+1} = sprintf('%s\\bf%s\\rm', color_str, sensor_labels{sens_idx});
    % Line 2: Combined Rho and N (using \quad for spacing)
    legend_labels{end+1} = sprintf('\\color{black}\\rho \\approx %.2f%s (N_{valid} = %d)', ...
                                   r_val, stars, n_good);

end % Loop over sensors

% Add Invalid Data Entry (Optional) 
invalid_data_exists = any(~is_good_data(:, con_idx, :), 'all');
if invalid_data_exists
    h_inv = scatter(ax, NaN, NaN, markerSize, ...
                    'MarkerFaceColor', [0.8, 0.8, 0.8], ...
                    'MarkerEdgeColor', [0.4, 0.4, 0.4], ...
                    'MarkerFaceAlpha', 0.3, 'Marker', markers{end}); 
    legend_handles       = [legend_handles, h_inv];
    legend_labels{end+1} = '\color[rgb]{0.4,0.4,0.4}Invalid Data';
end

lgd = legend(ax, legend_handles, legend_labels, ...
             'Location', 'southeast', ...
             'FontSize', legendFontSize, ...
             'Interpreter', 'tex', ...
             'Box', 'on');
lgd.ItemTokenSize = [25, 18]; 

% Set 1 dB step size for ticks
ax.XTick = floor(xlim_min):1:floor(xlim_max);
ax.YTick = floor(ylim_min):1:floor(ylim_max);
% Force labels to be horizontal (0 degrees)
ax.XTickLabelRotation = 0;
ax.YTickLabelRotation = 0;
hold(ax, 'off'); 
xlabel('SRT_{beh} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
ylabel('SRT_{neuro} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
box on;
grid on;
grid minor;
axis square;
xlim([xlim_min, xlim_max]);
ylim([ylim_min, ylim_max]);
% title(sprintf('Comparison of fitted SRT_{neuro} and SRT_{beh} (%s / %s)', field, condition2plot), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold', 'Interpreter', 'tex');

% (2) Inter-Sensor Correlation SRTneuro
%--------------------------------------------------------------------------

markers     = {'o','s','d'};
txt_markers = {'o', char(9633), char(9674)}; 
% Now create the Main Data Boxchart on top
sens_colors = [0.20, 0.40, 0.80;  % MEG
               0.80, 0.20, 0.20;  % EEG
               0.20, 0.80, 0.20]; % ear-EEG

markerSize        = 200;
sgtitleFontSize   = 20; 
titleFontSize     = 20; 
axisLabelFontSize = 20; 
tickLabelFontSize = 18; 
legendFontSize    = 10; 
textBoxFontSize   = 16; 

% Standard deviation for plotting - take maximum
% Var = var(x) + var(x) = var(2x) -> std = sqrt(2) * std(x)
trt_reliability = sqrt(2)*max(mean(squeeze(results_fit.('subset').thresholds_std(:, con_idx, :)), 1), [], "all");

% Global Axis Limits
%-------------------
is_good_data = stats_srt_comparisons.(field).intra_sensor.mask;
x_full_range = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, :, 1));
x_full_range = x_full_range(is_good_data(:,con_idx, :));
global_min   = min(x_full_range, [], 'omitnan');
global_max   = max(x_full_range, [], 'omitnan');
% Add a uniform 10% buffer to the total range
buffer       = 0.1 * (global_max - global_min);
ax_limit_min = global_min - buffer;
ax_limit_max = global_max + buffer;
xlim_min     = ax_limit_min;
xlim_max     = ax_limit_max;
ylim_min     = ax_limit_min;
ylim_max     = ax_limit_max;

% Prepare legend 
legend_handles = [];
legend_labels  = {};

clear gca
figure('color','white','name', sprintf('Inter-Sensor Consistency: SRT_{neuro} (%s / %s)', condition2plot, field), 'WindowState', 'maximized')
tiledlayout(1, 3, 'TileSpacing', 'normal', 'Padding', 'normal');
% ax          = gca;
ax          = nexttile;
ax.FontSize = tickLabelFontSize;
hold(ax, 'on'); 

% Add Reference Identity Line and test-retest corridor
%-----------------------------------------------------
% Define the range for the lines based on plot limits
ref_lims = [min([xlim_min, ylim_min]), max([xlim_max, ylim_max])];

plot(ref_lims, ref_lims + trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
plot(ref_lims, ref_lims - trt_reliability, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');

% Plot Identity Line (x == y)
plot(ref_lims, ref_lims, 'Color', [0.7 0.7 0.7], 'LineStyle', '-', 'LineWidth', 1.5, 'HandleVisibility', 'off');

% Add label
vis_min = max(xlim_min, ylim_min);
vis_max = min(xlim_max, ylim_max);
x_lab   = vis_min + 0.90 * (vis_max - vis_min);

text(x_lab, x_lab, ' x=y', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
    'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
    'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

text(x_lab-trt_reliability, x_lab, 'test-retest', 'Rotation', 45, 'FontSize', textBoxFontSize, ...
    'Color', [0.7 0.7 0.7], 'VerticalAlignment', 'bottom', ...
    'HorizontalAlignment', 'center', 'HandleVisibility', 'off');

for sc_idx = 1:n_sens

    % Label
    parts       = strsplit(sens_comb_labels{sc_idx}, ' - ');
    flipped_str = strjoin(flip(parts), ' vs. ');

    idx1 = sens_comb(sc_idx, 1);
    idx2 = sens_comb(sc_idx, 2);
    
    % Data Selection & Masking
    %-------------------------
    x_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, idx1, 1));
    y_all = squeeze(results_fit.(field).psyfunc_threshold(:, con_idx, idx2, 1));
   
    % Select mask
    %------------
    mask = squeeze(stats_srt_comparisons.(field).inter_sensor.mask(:, con_idx, sc_idx));

    scatter(x_all(mask), y_all(mask), ...
            markerSize, ... 
            'MarkerFaceColor', sens_colors(sc_idx, :), ...
            'MarkerEdgeColor', 'k', ...
            'MarkerFaceAlpha', 1, ... 
            'MarkerEdgeAlpha', 1, ...
            'Marker', markers{sc_idx}, ...
            'DisplayName', flipped_str);

    if any(~mask)
        scatter(x_all(~mask), y_all(~mask), ...
                markerSize, ... 
                'MarkerFaceColor', [0.8, 0.8, 0.8], ...
                'MarkerEdgeColor', [0.4, 0.4, 0.4], ...
                'MarkerFaceAlpha', 0.3, ...
                'MarkerEdgeAlpha', 1, ...
                'Marker', markers{sc_idx}, ...
                'HandleVisibility', 'off');
    end

    % Plot Regression Line 
    %---------------------
    m  = stats_srt_comparisons.(field).inter_sensor.slope(con_idx, sc_idx);
    b  = stats_srt_comparisons.(field).inter_sensor.intercept(con_idx, sc_idx);
    se = stats_srt_comparisons.(field).inter_sensor.slope_se(con_idx, sc_idx);
    
    y_fit = m * [xlim_min, xlim_max] + b;
    plot(ax, [xlim_min, xlim_max], y_fit, 'LineStyle', '-', 'LineWidth', 2, 'Color', sens_colors(sc_idx, :), 'DisplayName', 'Linear Fit', 'HandleVisibility', 'off');

    % Statistics
    %-----------
    n_good = sum(mask);
    r_val  = stats_srt_comparisons.(field).inter_sensor.r(con_idx, sc_idx);
    p_val  = stats_srt_comparisons.(field).inter_sensor.p_adj(con_idx, sc_idx);
    stars  = get_significance_stars(p_val);

    % Dummy legend
    %-------------
    rgb       = sens_colors(sc_idx, :);
    color_str = sprintf('\\color[rgb]{%.2f,%.2f,%.2f}', rgb(1), rgb(2), rgb(3));

    h1 = scatter(ax, NaN, NaN, markerSize, ...
                 'MarkerFaceColor', sens_colors(sc_idx, :), ...
                 'MarkerEdgeColor', 'k', 'Marker', markers{sc_idx});
    
    % Dummy Handle 2: Stats line (No icon)
    h2 = plot(ax, NaN, NaN, 'Color', 'none'); 

    legend_handles = [legend_handles, h1, h2];
    
    % Line 1: Color-coded Sensor Comparison
    legend_labels{end+1} = sprintf('%s\\bf%s\\rm', color_str, flipped_str);
    % Line 2: Combined Rho and N 
    legend_labels{end+1} = sprintf('\\color{black}\\rho \\approx %.2f%s (N_{valid} = %d)', r_val, stars, n_good);
   
end % Loop over sensors

% Add Invalid Data Entry (Optional) 
invalid_data_exists = any(~stats_srt_comparisons.(field).inter_sensor.mask(:, con_idx, :), 'all');
if invalid_data_exists
    h_inv = scatter(ax, NaN, NaN, markerSize, ...
                    'MarkerFaceColor', [0.8, 0.8, 0.8], ...
                    'MarkerEdgeColor', [0.4, 0.4, 0.4], ...
                    'MarkerFaceAlpha', 0.3, 'Marker', markers{end}); 
    legend_handles       = [legend_handles, h_inv];
    legend_labels{end+1} = '\color[rgb]{0.4,0.4,0.4}Invalid Data';
end

lgd = legend(ax, legend_handles, legend_labels, ...
             'Location', 'northwest', ...
             'FontSize', legendFontSize, ...
             'Interpreter', 'tex', ...
             'Box', 'on');
lgd.ItemTokenSize = [25, 18]; % Boost icon size slightly

% Set 1 dB step size for ticks
ax.XTick = floor(xlim_min):1:ceil(xlim_max);
ax.YTick = floor(ylim_min):1:ceil(ylim_max);
% Force labels to be horizontal (0 degrees)
ax.XTickLabelRotation = 0;
ax.YTickLabelRotation = 0;
hold(ax, 'off'); 
xlabel('SRT_{neuro} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
ylabel('SRT_{neuro} / dB', 'Interpreter', 'tex', 'FontSize', axisLabelFontSize, 'Fontweight', 'bold');
box on;
grid on;
grid minor;
axis square;
xlim([xlim_min, xlim_max]);
ylim([ylim_min, ylim_max]);
% title(sprintf('Inter-Sensor Consistency: SRT_{neuro} (%s / %s)', condition2plot, field), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold', 'Interpreter', 'tex');

% Further computations
%---------------------
% Check range of fitted thresholds
% srts1_all = squeeze(srts_beh(:, con_idx));
% srts2_all = squeeze(results_fit.('orig').psyfunc_threshold(:, con_idx, :, 1));
% is_good_data = stats_srt_comparisons.('orig').intra_sensor.mask;
% 
% min(srts1_all,[],'all')
% max(srts1_all,[],'all')
% 
% sens_idx=3
% min(srts2_all(is_good_data(:,con_idx, sens_idx),sens_idx),[],'all')
% max(srts2_all(is_good_data(:,con_idx, sens_idx),sens_idx),[],'all')

%% Difference - SRTbeh and SRTneuro
%--------------------------------------------------------------------------

sgtitleFontSize   = 20; 
titleFontSize     = 20; 
axisLabelFontSize = 20; 
tickLabelFontSize = 20; 
legendFontSize    = 18; 
textBoxFontSize   = 18; 

% Global Axis Limits & Binning
%-----------------------------
is_good_data = stats_srt_comparisons.(field).intra_sensor.mask;
raw_diff_all = stats_srt_comparisons.(field).intra_sensor.difference(:, con_idx, :);
limit_val    = ceil(max(raw_diff_all(:), [], 'all', 'omitnan'));
x_min_global = -limit_val;
x_max_global = limit_val;

bin_edges     = x_min_global:1:x_max_global;
bin_positions = bin_edges(1:end-1) + 0.5;

ax_handles = gobjects(1, n_sens);
max_count  = 0; 

% for sens_idx = 1: n_sens
for sens_idx = n_sens:-1:1
    figure('color','white','name', sprintf('Comparison of fitted SRT_{neuro} and SRT_{beh} - Difference (%s / %s)', condition2plot, field),'WindowState', 'maximized');
    tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    ax = nexttile;
    ax_handles(sens_idx) = ax;
    hold(ax, 'on');

    % Select mask
    %------------
    mask = squeeze(is_good_data(:, con_idx, sens_idx));

    % Data Selection
    %---------------
    difference      = squeeze(stats_srt_comparisons.(field).intra_sensor.difference(:, con_idx, sens_idx));
    difference_good = difference(mask);
    difference_bad  = difference(~mask);

    mean_diff   = stats_srt_comparisons.(field).intra_sensor.mean(con_idx, sens_idx);
    median_diff = stats_srt_comparisons.(field).intra_sensor.median(con_idx, sens_idx);
    rmse_diff   = stats_srt_comparisons.(field).intra_sensor.rmse(con_idx, sens_idx);
    std_diff    = stats_srt_comparisons.(field).intra_sensor.std(con_idx, sens_idx);

    % Create Stacked Bar Chart 
    %-------------------------
    % Calculate counts for both groups using the same bins
    counts_good = histcounts(difference_good, bin_edges);
    counts_bad  = histcounts(difference_bad, bin_edges);
    n_good      = sum(counts_good);

    h_bar = bar(bin_positions, [counts_good(:), counts_bad(:)], 1, 'stacked', ...
                'EdgeColor', [0.2 0.2 0.2], 'LineWidth', 0.8);
    % Set colors
    h_bar(1).FaceColor = [0.6 0.6 0.6];
    h_bar(2).FaceColor = [0.9 0.9 0.9];

    max_count = max([max_count, max(counts_good + counts_bad)]);

    % Plot Statistical Lines 
    %-----------------------
    % Plot Mean Line 
    % mean_label = sprintf('Mean = %.1f \\pm %.1f', mean_diff, std_diff);
    mean_label = '';
    xline(mean_diff, 'Color', [0, 0.2, 0.6], 'LineWidth', 4, 'LineStyle', '-', ...
          'Label', mean_label, 'LabelVerticalAlignment', 'bottom', 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');
    
    % Mean SD boundaries
    lower_sd = mean_diff - std_diff;
    xline(mean_diff + std_diff, 'Color', [0, 0.2, 0.6], 'LineStyle', '--', 'LineWidth', 4, 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');
    xline(lower_sd, 'Color', [0, 0.2, 0.6], 'LineStyle', '--', 'LineWidth', 4, 'FontSize', tickLabelFontSize, 'FontWeight', 'bold');

    % Plot Median Line 
    % median_label = sprintf('Median = %.1f', median_diff);
    median_label = '';
    xline(median_diff, 'Color', [0, 0.5, 0], 'LineWidth', 4, 'LineStyle', '-', ...
          'Label', median_label, 'LabelVerticalAlignment', 'top', ...
          'FontSize', tickLabelFontSize, 'FontWeight', 'bold');

    % Determine Position and Alignment based on Plot Type
    %----------------------------------------------------
    text(0.97, 0.97, ...
        sprintf('N_{valid}: %d', n_good), ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'right', ...
        'VerticalAlignment', 'top', ...
        'BackgroundColor', 'white', ...
        'EdgeColor', [0.5 0.5 0.5], ...
        'FontSize', textBoxFontSize, ...
        'FontWeight', 'normal', ...
        'Interpreter', 'tex'); 

    % Formatting
    %-----------
    title(sensor_labels{sens_idx}, 'FontWeight', 'bold', 'FontSize', titleFontSize);
    grid on; 
    grid minor;
    axis square;
    box on;
    xlim([x_min_global, x_max_global])
    xticks(bin_edges);
end % Loop over sensors

% Uniform Formatting & Axis Linking
%----------------------------------
% Filter to ensure we only work with valid Cartesian Axes
valid_axes = ax_handles(isgraphics(ax_handles, 'axes'));
linkaxes(valid_axes, 'xy');

for i = 1:numel(valid_axes)
    ax = valid_axes(i);
    ax.FontSize = tickLabelFontSize; 
    ax.XAxis.TickLabelRotation = 0; 

    if ismember(i, [1,2,3])
        ylabel(ax, 'Count', 'FontWeight', 'bold', 'FontSize', axisLabelFontSize);
    end
    
    if ismember(i, [1,2,3])
        xlabel(ax, 'SRT_{beh} - SRT_{neuro} / dB', 'FontWeight', 'bold', 'FontSize', axisLabelFontSize);
    end

    % if i==1
    %     ax.XAxis.TickLabels = []; 
    % end

    % if i==2
    %     ax.YAxis.TickLabels = []; 
    % end
end

% Add Global Legend at the Bottom 
%--------------------------------
hold on;
h_mean   = plot(NaN, NaN, '-',  'Color', [0, 0.2, 0.6], 'LineWidth', 2.5);
h_median = plot(NaN, NaN, '-',  'Color', [0, 0.5, 0],   'LineWidth', 2.5);
h_std    = plot(NaN, NaN, '--', 'Color', [0, 0.2, 0.6], 'LineWidth', 1.5);

% Consolidate handles and labels
% h_bar(1) = Valid, h_bar(2) = Invalid
all_h      = [h_bar(1), h_bar(2), h_mean, h_median, h_std];
all_labels = {'Valid Subj.', 'Invalid Subj.', 'Mean', 'Median', '\pm1 Std. Dev.'};

% Universal formatting
linkaxes(ax_handles, 'xy');

% Add Global Legend
lgd = legend(all_h, all_labels, ...
             'Orientation', 'vertical', ...
             'FontSize', legendFontSize, ...
             'Location', 'northeast'); % Floating location makes it moveable

% sgtitle(sprintf('Comparison of fitted SRT_{neuro} and SRT_{beh} - Difference (%s / %s)', condition2plot, field), 'FontSize', sgtitleFontSize, 'FontWeight', 'bold');

% Add table with metrics
%--------------------------------------------------------------------------

% Initialize the matrix
stats_matrix = zeros(n_sens, 6);

for sens_idx = 1:n_sens
  
    % Data Selection
    %---------------
    mask            = squeeze(is_good_data(:, con_idx, sens_idx));
    difference      = squeeze(stats_srt_comparisons.(field).intra_sensor.difference(:, con_idx, sens_idx));
    difference_good = difference(mask);

    % Fill the matrix rows using defined columns
    stats_matrix(sens_idx, 1) = sum(mask);
    stats_matrix(sens_idx, 2) = sum(abs(difference_good) <= 3);
    stats_matrix(sens_idx, 3) = stats_srt_comparisons.(field).intra_sensor.mean(con_idx, sens_idx);
    stats_matrix(sens_idx, 4) = stats_srt_comparisons.(field).intra_sensor.median(con_idx, sens_idx);
    stats_matrix(sens_idx, 5) = stats_srt_comparisons.(field).intra_sensor.std(con_idx, sens_idx);
    stats_matrix(sens_idx, 6) = stats_srt_comparisons.(field).intra_sensor.rmse(con_idx, sens_idx);
    clear difference difference_good
end
% Round the entire matrix to 1 decimal places
stats_matrix = round(stats_matrix, 1);
% Convert the matrix to a table 
stats_table = array2table(stats_matrix, ...
    'VariableNames', {sprintf('N_Valid / %d', n_subj), sprintf('N_le_3dB / %d', n_subj), 'Mean / dB', 'Median / dB', 'Std / dB', 'RMSE / dB'}, ...
    'RowNames', sensor_labels);

clear is_good_data stats_matrix

%% Most stable thresholds across all sensors
%--------------------------------------------------------------------------
field = 'orig';

std_thres = 2;

figure('color', 'white', 'name', sprintf('Most stable thresholds across sensors (%s)', field))
tiledlayout(n_cond, n_sens, 'TileSpacing', 'compact', 'Padding', 'compact');
ax_handles = gobjects(n_cond2plot, n_sens);

% Limits
srt_neuro = squeeze(results_fit.(field).psyfunc_threshold(:, :, :, 1));
xlim_min  = min(srts_beh, [], "all") -1;
xlim_max  = max(srts_beh, [], "all") +1;
ylim_min  = min(srt_neuro, [], "all") -1;
ylim_max  = max(srt_neuro, [], "all") -1;

for con_idx = 1:n_cond

    % Search for most consistens thresholds across all sensors
    srt_neuro_stds = std(squeeze(srt_neuro(:, con_idx, :)), [], 2);

    % Sort stds
    [vals, idx1] = sort(srt_neuro_stds, 'ascend');

    % figure
    % plot(vals, 'x')
    % xlabel('order')
    % ylabel('std')

    % Apply threshold
    mask             = false(n_subj,1);
    idx2             = vals <= std_thres;
    mask(idx1(idx2)) = true;
    n_samples        = length(mask);

    % Correlate data if std below threshold
    for sens_idx = 1:n_sens
        x_data = srts_beh(:, con_idx);
        y_data = srt_neuro(:, con_idx, sens_idx);

        ax_handles(con_idx, sens_idx) = nexttile; 
        hold on
        % Add Reference Identity Line and corridor
        %-----------------------------------------
        % Define the range for the lines based on plot limits
        ref_lims = [min([xlim_min, ylim_min]), max([xlim_max, ylim_max])];
        
        plot(ref_lims, ref_lims + std_thres, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
        plot(ref_lims, ref_lims - std_thres, 'Color', [0.7 0.7 0.7], 'LineStyle', '--', 'LineWidth', 1, 'HandleVisibility', 'off');
        
        % Plot Identity Line (x == y)
        plot(ref_lims, ref_lims, 'Color', [0.7 0.7 0.7], 'LineStyle', '-', 'LineWidth', 1.5, 'HandleVisibility', 'off');
        
        % Plot data
        %----------
        % Selection
        plot(x_data(mask), y_data(mask), 'bx', 'DisplayName', sprintf('std \\leq %d', std_thres) , 'MarkerSize', 10, 'LineWidth', 2)
        plot(x_data(~mask), y_data(~mask), 'r', 'Marker', '*', 'LineStyle', 'None', 'DisplayName', sprintf('std > %d', std_thres))
        hold off

        grid on; 
        grid minor;
        box on;
        ylim([ylim_min, ylim_max]);
        xlim([xlim_min, xlim_max]);
    
        if con_idx == 1 && sens_idx == 1
            legend('Location', 'best');
        end

        % Add modified labels for conditions and sensors
        %-----------------------------------------------
        if con_idx==n_cond2plot
            xlabel('SRT_{beh} / dB', 'Interpreter', 'tex');
        else
            xticklabels([]);
        end

        if sens_idx == 1
            ylabel('SRT_{neuro} / dB', 'Interpreter', 'tex');
        else
            yticklabels([]);
        end

        % Compute and display Correlation value
        %--------------------------------------
        n_samples = sum(mask);

        % Add correlation and p-value into plot 
        if n_samples > 1 % Check if there's enough data to correlate
            [r_pearson, p_pearson] = corr(x_data(mask), y_data(mask), 'Type', 'Pearson');
            
            if p_pearson < 0.001
                p_exp     = ceil(log10(p_pearson));
                p_val_str = sprintf('p < 10^{%d}', p_exp);
            else
                p_val_str = sprintf('p = %.3f', p_pearson);
            end

            stat_string = sprintf('Pearson (N=%d):\n$\\rho \\approx %.2f$ (%s)', n_samples, r_pearson, p_val_str);
        else
            stat_string = sprintf('Pearson (N=%d):\nN/A (insufficient data)', n_samples);
        end

        text(0.05, 0.15, stat_string, ...
             'Units', 'normalized', ... % Position relative to the axes
             'VerticalAlignment', 'top', ...
             'HorizontalAlignment', 'left', ...
             'BackgroundColor', 'white', ...
             'EdgeColor', 'black', ...
             'Interpreter', 'latex');

        if con_idx == 1
            title(sensor_labels{sens_idx})
        end

        % Add modified labels 
        %--------------------
        if sens_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.1, 0.5], ... % X, Y position relative to the axes
                 'String', conditions{con_idx}, ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none'); % serves as title
        end

    end % sensors
end % conditions
% Add this line to link all axes
linkaxes(ax_handles(:), 'xy');

sgtitle(sprintf('Most stable thresholds across sensors (%s)', field), 'FontWeight', 'bold');

%% Additional functions
%--------------------------------------------------------------------------

function [fitObj, gof, rsq_store, threshold_store, all_fits_params] = fit_psychometric_function(cfg, snrs_in, corrs_in)
%--------------------------------------------------------------------------
% Till Habersetzer, 30.01.2025 
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% fit_psychometric_function - Robust Neural SRT Estimation
%
% DESCRIPTION:
%   Fits a 4-parameter logistic sigmoid to SNR vs. MEG/EEG reconstruction data
%   to estimate SRT_neuro. Following Borges et al. (2025), the function 
%   performs n_fits with random initializations and/or subsampling, averages 
%   the coefficients of the n_best models, and returns the averaged model.
%
% MATHEMATICAL MODEL:
%   f(x) = g + (p - g) / (1 + exp(4 * s * (m - x) / (p - g)))
%
%   Parameters:
%       g : Guess rate (floor) | p : Peak (ceiling) 
%       m : Midpoint (SRT)     | s : Slope
%
% INPUTS:
%   cfg              : Struct with fields:
%       .guess_rate  : Scalar (fixed) or [min, start, max] (fitted). Use NaN to skip.
%       .peak        : Scalar (fixed) or [min, start, max] (fitted). Use NaN to skip.
%       .midpoint    : Initial midpoint start value (empty = shuffled)
%       .n_fits      : Total iterations (Default: 1)
%       .n_best      : Top fits to average (Default: 1)
%       .subsampling : Boolean, enable column-wise shuffling
%       .subsampling_subsetsize : subset size to draw per SNR
%   snrs_in         : [N_perms x N_snrs] Matrix of SNRs
%   corrs_in        : [N_perms x N_snrs] Matrix of correlations
% 
% OUTPUTS:
%   fitObj          : cfit object of the averaged model
%   gof             : Struct with GoF statistics for the averaged model
%   rsq_store       : [n_fits x 1] R-squared values for all iterations
%   threshold_store : [n_fits x 1] Estimated midpoints (m) per iteration
%   all_fits_params : Struct containing:
%       .coeffs     : [n_fits x n_params] Matrix of all coefficients
%       .eval       : Anonymous function handle @(coeffs, x) for plotting
%       .labels     : Cell array of parameter names (e.g., {'g','p','m','s'})
%--------------------------------------------------------------------------

% Configuration & Input Handling
%--------------------------------------------------------------------------
if ~isfield(cfg, 'n_fits') || isempty(cfg.n_fits)
    cfg.n_fits = 1; 
end
if ~isfield(cfg, 'n_best') || isempty(cfg.n_best)
    cfg.n_best = 1; 
end
if ~isfield(cfg, 'subsampling')
    cfg.subsampling = false; 
end
if ~isfield(cfg, 'subsampling_subsetsize')
    cfg.subsampling_subsetsize = []; 
end
n_fits = cfg.n_fits;
n_best = cfg.n_best;

if n_best > n_fits
    warning('n_best cannot be greater than n_fits. Setting n_best = n_fits.');
    n_best = n_fits;
end

% Inputs: [n_perms x n_snrs]
[n_perms, n_snrs] = size(corrs_in);

if any(size(corrs_in) ~= size(snrs_in))
    error('Dimension Mismatch: snrs_in and corrs_in must have identical dimensions.');
end

% Flatten full data for final metrics and smart defaults
x_data_all = snrs_in(:);
y_data_all = corrs_in(:);

% Handle Guess Rate Logic
%--------------------------------------------------------------------------
if isscalar(cfg.guess_rate) && ~isnan(cfg.guess_rate)
    guess_rate_type = 'fixed';
    g_val_fixed     = cfg.guess_rate;
elseif numel(cfg.guess_rate) == 3
    guess_rate_type = 'fitted';
    % Ensure [min, start, max] order

    g_min_in   = cfg.guess_rate(1);
    g_start_in = cfg.guess_rate(2);
    g_max_in   = cfg.guess_rate(3);

    % Smart data-driven fallbacks for NaNs
    if isnan(g_min_in)
        g_min_in   = -1; end % Lowest possible correlation
    if isnan(g_start_in)
        % Note: b (starting point) is typically the median/original middle value.
        g_start_in = min(y_data_all); 
    end
    if isnan(g_max_in)
        g_max_in   = max(y_data_all); 
    end

    g_bnds  = [g_min_in, g_max_in];
    g_start = g_start_in;
    
    if g_bnds(1) > g_bnds(2)
        error('Guess rate lower bound cannot be greater than upper bound.');
    end
else
    error('cfg.guess_rate must be a scalar or a 1x3 vector. Use NaN to skip bounds.');
end

% Handle Midpoint (m) Initialization
%--------------------------------------------------------------------------
if ~isfield(cfg, 'midpoint') || isempty(cfg.midpoint)
    m_base_start = []; 
else
    m_base_start = cfg.midpoint;
end

m_bnds = [-40, 10];
if isempty(m_base_start)
    m_startinterval = -9.8 + [-10, 10]; 
    m_startpoints = m_startinterval(1) + diff(m_startinterval) * rand(n_fits, 1);
else
    m_startpoints = m_base_start * ones(n_fits, 1);
end

% Handle Peak (p) boundaries
%--------------------------------------------------------------------------
def_p_start = max(y_data_all, [], 'all'); % maximum value in data
def_p_max   = 1.05 * def_p_start;         % add headroom

if strcmp(guess_rate_type, 'fixed')
    def_p_min = g_val_fixed;
else
    def_p_min = g_bnds(1);
end

if isfield(cfg, 'peak') && ~isempty(cfg.peak)
    if isscalar(cfg.peak) && ~isnan(cfg.peak)
        peak_type   = 'fixed';
        p_val_fixed = cfg.peak;
    elseif numel(cfg.peak) == 3
        peak_type = 'fitted';
        
        p_min_in   = cfg.peak(1);
        p_start_in = cfg.peak(2);
        p_max_in   = cfg.peak(3);
        
        if isnan(p_min_in)
            p_min_in = def_p_min;   
        end
        if isnan(p_start_in)
            p_start_in = def_p_start;
        end
        if isnan(p_max_in)
            p_max_in = def_p_max;   
        end
        
        p_start = p_start_in;
        p_bnds  = [p_min_in, p_max_in];
        
        if p_bnds(1) > p_bnds(2)
            error('Peak lower bound cannot be greater than upper bound.');
        end
    else
        error('cfg.peak must be a scalar or a 1x3 vector. Use NaN to skip bounds.');
    end
else
    % Legacy fallback
    peak_type = 'fitted';
    p_start   = def_p_start;
    p_bnds    = [def_p_min, def_p_max];
end

% Set up fitting function 
%--------------------------------------------------------------------------
% Define the equation string using the following parameterization
psychometric_eq = 'g + (p - g) / (1 + exp(4 * s * (m - x) / (p - g)))';

% Pre-calculate Subsampling Indices
%--------------------------------------------------------------------------
% Create a 3D index map: [samples per SNR x number of SNRs x number of fits]
if cfg.subsampling && ~isempty(cfg.subsampling_subsetsize)
    n_subset = cfg.subsampling_subsetsize;
    if n_subset > n_perms
        error('subsampling_subsetsize (%d) cannot exceed available perms (%d).', n_subset, n_perms);
    end
    
    % Vectorized index generation
    % Generate n_sub random indices for every SNR column, for every fit iteration
    subset_idxs_all = zeros(n_subset, n_snrs, n_fits);
    for fit_idx = 1:n_fits
        for snr_idx = 1:n_snrs
            subset_idxs_all(:, snr_idx, fit_idx) = randperm(n_perms, n_subset);
        end
    end
end

% Fit configuration
%--------------------------------------------------------------------------
if strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fixed')
    fitType    = fittype(psychometric_eq, 'independent', 'x', 'problem', {'g', 'p'}, 'coefficients', {'m', 's'});
    num_coeffs = 2;
    lower_bnds = [m_bnds(1), 0];
    upper_bnds = [m_bnds(2), Inf];
    thres_idx  = 1;
elseif strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fitted')
    fitType    = fittype(psychometric_eq, 'independent', 'x', 'problem', 'g', 'coefficients', {'p', 'm', 's'});
    num_coeffs = 3;
    lower_bnds = [p_bnds(1), m_bnds(1), 0];
    upper_bnds = [p_bnds(2), m_bnds(2), Inf];
    thres_idx  = 2;
elseif strcmp(guess_rate_type, 'fitted') && strcmp(peak_type, 'fixed')
    fitType    = fittype(psychometric_eq, 'independent', 'x', 'problem', 'p', 'coefficients', {'g', 'm', 's'});
    num_coeffs = 3;
    lower_bnds = [g_bnds(1), m_bnds(1), 0];
    upper_bnds = [g_bnds(2), m_bnds(2), Inf];
    thres_idx  = 2;
else
    fitType    = fittype(psychometric_eq, 'independent', 'x', 'coefficients', {'g', 'p', 'm', 's'});
    num_coeffs = 4;
    lower_bnds = [g_bnds(1), p_bnds(1), m_bnds(1), 0];
    upper_bnds = [g_bnds(2), p_bnds(2), m_bnds(2), Inf];
    thres_idx  = 3;
end

% Iterative Fitting
%--------------------------------------------------------------------------
coeff_store = nan(n_fits, num_coeffs); 
rsq_store   = nan(n_fits, 1);

% Prepare fit options once to update inside loop
opts         = fitoptions(fitType);
opts.Lower   = lower_bnds;
opts.Upper   = upper_bnds;
opts.Display = 'notify'; % displays output only if the fit does not converge

% Progress counter setup
% milestone_step = max(1, round(n_fits * 0.2)); % every 20%

for fit_idx = 1:n_fits
   
    % Subsampling via pre-calculated indexing
    %----------------------------------------
    if cfg.subsampling && ~isempty(cfg.subsampling_subsetsize)
        % Pull pre-calculated indices for this fit
        subset_idxs = subset_idxs_all(:, :, fit_idx);
        
        % Convert matrix indices to linear indices to pull data efficiently
        % Offset each column's indices by the number of permutations
        col_offsets     = (0:n_snrs-1) * n_perms;
        lin_subset_idxs = subset_idxs + col_offsets;
        
        x_fit = snrs_in(lin_subset_idxs(:));
        y_fit = corrs_in(lin_subset_idxs(:));
    else
        x_fit = x_data_all;
        y_fit = y_data_all;
    end

    try
        if strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fixed')
            opts.StartPoint = [m_startpoints(fit_idx), 0.01];
            [tFit, tGof]    = fit(x_fit, y_fit, fitType, opts, 'problem', {g_val_fixed, p_val_fixed});
        elseif strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fitted')
            opts.StartPoint = [p_start, m_startpoints(fit_idx), 0.01];
            [tFit, tGof]    = fit(x_fit, y_fit, fitType, opts, 'problem', g_val_fixed);
        elseif strcmp(guess_rate_type, 'fitted') && strcmp(peak_type, 'fixed')
            opts.StartPoint = [g_start, m_startpoints(fit_idx), 0.01];
            [tFit, tGof] = fit(x_fit, y_fit, fitType, opts, 'problem', p_val_fixed);
        else
            opts.StartPoint = [g_start, p_start, m_startpoints(fit_idx), 0.01];
            [tFit, tGof] = fit(x_fit, y_fit, fitType, opts);
        end

        coeff_store(fit_idx, :) = coeffvalues(tFit);
        rsq_store(fit_idx)      = tGof.rsquare;
    catch ME
        rsq_store(fit_idx) = -Inf; 
    end
end

threshold_store = coeff_store(:, thres_idx);

% Prepare Reconstruction Struct
%--------------------------------------------------------------------------
% Define the universal model formula
sigmoid_formula = @(g, p, m, s, x) g + (p - g) ./ (1 + exp(4 * s * (m - x) ./ (p - g)));

all_fits_params        = struct();
all_fits_params.coeffs = coeff_store; % [n_fits x num_coeffs]
all_fits_params.g_type = guess_rate_type;      
all_fits_params.p_type = peak_type;

if strcmp(guess_rate_type, 'fixed')
    all_fits_params.g_fixed = g_val_fixed;
end
if strcmp(peak_type, 'fixed')
    all_fits_params.p_fixed = p_val_fixed;
end

if strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fixed')
    all_fits_params.labels = {'m', 's'};
    all_fits_params.eval   = @(c, x) sigmoid_formula(g_val_fixed, p_val_fixed, c(1), c(2), x);
elseif strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fitted')
    all_fits_params.labels = {'p', 'm', 's'};
    all_fits_params.eval   = @(c, x) sigmoid_formula(g_val_fixed, c(1), c(2), c(3), x);
elseif strcmp(guess_rate_type, 'fitted') && strcmp(peak_type, 'fixed')
    all_fits_params.labels = {'g', 'm', 's'};
    all_fits_params.eval   = @(c, x) sigmoid_formula(c(1), p_val_fixed, c(2), c(3), x);
else
    all_fits_params.labels = {'g', 'p', 'm', 's'};
    all_fits_params.eval   = @(c, x) sigmoid_formula(c(1), c(2), c(3), c(4), x);
end

% Averaging and Final Output
%--------------------------------------------------------------------------
if n_fits == 1
    fitObj = tFit;
    gof    = tGof;
else
    % Process the top n_best fits to find final parameters 
    %-----------------------------------------------------
    [sorted_rsq, sorted_idx] = sort(rsq_store, 'descend');

    % Check if we actually have valid fits to average
    n_valid = sum(~isinf(sorted_rsq));
    if n_valid == 0
        error('None of the fit iterations converged. Check the data.');
    end

    actual_n_best = min(n_best, n_valid);
    final_coeffs  = mean(coeff_store(sorted_idx(1:actual_n_best), :), 1); 
    
    % Build final cfit object using averaged coefficients
    if strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fixed')
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), g_val_fixed, p_val_fixed);
    elseif strcmp(guess_rate_type, 'fixed') && strcmp(peak_type, 'fitted')
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), final_coeffs(3), g_val_fixed);
    elseif strcmp(guess_rate_type, 'fitted') && strcmp(peak_type, 'fixed')
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), final_coeffs(3), p_val_fixed);
    else
        fitObj = cfit(fitType, final_coeffs(1), final_coeffs(2), final_coeffs(3), final_coeffs(4));
    end

    % Final GoF stats for the averaged model
    y_pred    = fitObj(x_data_all);
    residuals = y_data_all - y_pred;
    sse       = sum(residuals.^2);
    sst       = sum((y_data_all - mean(y_data_all)).^2);
    
    % Compute actual GoF stats for the final averaged model against raw data
    %-----------------------------------------------------------------------
    gof            = struct();
    gof.sse        = sse;
    gof.rsquare    = 1 - (sse / sst);
    gof.rmse       = sqrt(mean(residuals.^2));
    gof.adjrsquare = 1 - ((sse/(length(y_data_all)-length(final_coeffs))) / (sst/(length(y_data_all)-1)));
end

% fprintf('All computations finished.\n');
end
    
%--------------------------------------------------------------------------

function [zerocrossing, tangent_func] = fit_tangent(fitObj)
% -------------------------------------------------------------------------
% Till Habersetzer, 30.01.2026 (Updated)
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
% 
% Description:
%   Calculates the tangent line at the inflection point (midpoint m)
%   for a 4-parameter logistic psychometric function.
%
%   Returns the analytical zero-crossing (x-intercept) of the tangent and 
%   a function handle for the tangent line to minimize storage space.
%
% Mathematical Basis:
%   Sigmoid: f(x) = g + (p - g) / (1 + exp(4 * s * (m - x) / (p - g)))
%   Inflection Point: (m, (p + g) / 2)
%   Slope at Inflection: s
%   Tangent Eq: y = s * (x - m) + (p + g) / 2
%
% INPUTS:
%   fitObj       : cfit object from fit_psychometric_function
%
% OUTPUTS:
%   zerocrossing : Analytical SNR value where the tangent hits y = 0
%   tangent_func : Function handle @(x) to evaluate tangent y-values
% -------------------------------------------------------------------------

% Extract standard coefficients
m = fitObj.m; % Midpoint / Threshold (SRT_neuro)
s = fitObj.s; % Slope at the midpoint
p = fitObj.p; % Peak / Upper asymptote

% Robustly handle 'g' (Guess Rate)
% Check if 'g' is in the list of fitted coefficients
if ismember('g', coeffnames(fitObj))
    g = fitObj.g;
else
    % If not a coefficient, it must be a 'problem' parameter (fixed)
    p_vals = probvalues(fitObj);
    % In fit_psychometric_function, 'g' is the only problem parameter
    g = p_vals(1); 
end

% 3. Midpoint y-coordinate (Inflection Point)
y0 = (p + g) / 2;

% Analytical formula for the zero-crossing of the tangent
% Derived from: 0 = s * (x - m) + y0  =>  -y0/s = x - m  => x = m - y0/s
zerocrossing = m - y0 / s;

% Return a function handle for storage efficiency
% This stores the logic without the overhead of large arrays.
tangent_func = @(x) s * (x - m) + y0;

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

function set_bar_ylim(ax, data, y_lim_padding)
    % Helper function to set y-axis limits for bar plots
    if isnumeric(y_lim_padding)
        % Use fixed padding (e.g., [0 110] for percentages)
        ylim(ax, y_lim_padding);
    else
        % Use automatic padding (e.g., for 'auto' metrics)
        minVal = min([0, min(data)]);
        maxVal = max(data);
        % Add 10% padding or at least 0.1
        padding = max(0.1 * (maxVal - minVal), 0.1); 
        
        % Set limits
        ylim(ax, [minVal - padding, maxVal + padding]);
    end
end

%--------------------------------------------------------------------------

function plot_2Dmatrix(ax, data_2d, p_values, alpha_level, clrLim, my_colormap, plot_style, nonsig_alpha_transparency, diamLim)
%--------------------------------------------------------------------------
% Till Habersetzer, 11.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   Visualizes 2D matrix data. It calculates significance based on p-values
%   and adds asterisks for significance levels (* p<0.05, ** p<0.01, *** p<0.001).
%   Non-significant values are rendered semi-transparently.
%
%   Syntax:
%   plot_2Dmatrix(ax, data_2d, p_values, alpha_level, clrLim, my_colormap, plot_style, nonsig_alpha_transparency, diamLim)
%
%   Inputs:
%   ax (axes handle):       Target axes.
%   data_2d (matrix):       Data values (color mapped).
%   p_values (matrix):      P-values matching dimensions of data_2d.
%   alpha_level (scalar):   Threshold for significance (e.g., 0.05).
%                           Values > this are transparent.
%   clrLim (1x2 vector):    Color limits [min max].
%   my_colormap (matrix):   Colormap.
%   plot_style (string):    'imagesc' or 'circles'.
%   nonsig_alpha_transparency (scalar): Transparency (0-1) for non-significant cells (default 0.3).
%   diamLim (1x2 vector):   Min/max diameter for 'circles' (default [0.1 1]).
%--------------------------------------------------------------------------

% Set defaults
if nargin < 9 || isempty(diamLim)
    diamLim = [0.1, 1]; 
end
if nargin < 8 || isempty(nonsig_alpha_transparency)
    nonsig_alpha_transparency = 0.3; % Transparency for non-significant items
end

% Create Binary Mask based on Threshold
%--------------------------------------
% mask_sig is TRUE if significant, FALSE if not
mask_sig = p_values <= alpha_level;

% Handle NaNs in p-values (treat as non-significant/invisible)
mask_sig(isnan(p_values)) = false;

% Prepare Alpha Matrix (Transparency)
%------------------------------------
alpha_matrix                 = ones(size(p_values));
alpha_matrix(~mask_sig)      = nonsig_alpha_transparency; % Fade non-significant
alpha_matrix(isnan(data_2d)) = 0;                         % Hide NaNs completely

% Select the plotting style 
%--------------------------
switch lower(plot_style)
    case 'imagesc'
        % Style 1: Imagesc with Grid Lines 
        %---------------------------------
        h           = imagesc(ax, data_2d, clrLim);
        h.AlphaData = alpha_matrix;
        colormap(ax, my_colormap);
        
        [num_rows, num_cols] = size(data_2d);
        
        % Draw grid lines
        hold(ax, 'on');
        % Optimized Grid
        x_coords = 0.5:1:num_cols+0.5;
        xline(ax, x_coords, 'k', 'LineWidth', 0.5); % Much faster
        y_coords = 0.5:1:num_rows+0.5;
        yline(ax, y_coords, 'k', 'LineWidth', 0.5); % Much faster
        
    case 'circles'
        % Style 2: Manual Circle Plot (Correlogram) 
        %------------------------------------------
        [num_rows, num_cols] = size(data_2d);
        [xAll, yAll]         = meshgrid(1:num_cols, 1:num_rows);
        
        % Map data to color
        data_scaled = (data_2d - clrLim(1)) / range(clrLim);
        % Ensure indices stay within bounds [1, size(cmap)]
        nColors = size(my_colormap, 1);
        colIdx  = discretize(data_scaled, linspace(0, 1, nColors+1));
        % Handle edge case where value is exactly the max limit
        colIdx(data_scaled == 1) = nColors;
        
        % Map data to size
        abs_data_scaled = abs(data_2d) / max(abs(clrLim)); 
        diamSize        = abs_data_scaled * range(diamLim) + diamLim(1);
        
        % Find valid (non-NaN) indices to plot
        valid_idx = find(~isnan(colIdx) & ~isnan(data_2d));
        
        hold(ax, 'on');
        % Draw circles
        theta = linspace(0, 2*pi, 30); % reduced points for speed
        arrayfun(@(i) fill(ax, diamSize(i)/2 * cos(theta) + xAll(i), ...
                               diamSize(i)/2 * sin(theta) + yAll(i), ...
                               my_colormap(colIdx(i),:), ...
                               'LineStyle', 'none', ...
                               'FaceAlpha', alpha_matrix(i)), ... 
                               valid_idx);
        colormap(ax, my_colormap);
        
    otherwise
        error("Invalid plot_style. Choose 'imagesc' or 'circles'.");
end

% Add Significance Asterisks (Common to both styles)
%---------------------------------------------------
[rows, cols] = size(p_values);

for r = 1:rows
    for c = 1:cols
        pval = p_values(r, c);
        
        % Check if valid and significant
        if ~isnan(pval) && pval <= alpha_level
            
            % Determine number of asterisks
            stars = get_significance_stars(pval);
            
            % Plot text
            text(ax, c, r, stars, ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'middle', ...
                'Color', 'k', ... % Black asterisks
                'FontSize', 12, ... 
                'FontWeight', 'bold');
        end
    end
end

end

%--------------------------------------------------------------------------

function add_heatmap_values(ax, data, fontSize, forceColor)
%--------------------------------------------------------------------------
% Till Habersetzer, 11.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   Overlays numeric values as text onto a heatmap. It automatically adjusts
%   text color (black or white) to ensure readability against the background
%   colormap (optimized for percentage data 0-100).
%
%   Key Steps:
%   1.  Iterates through the data matrix, skipping NaNs.
%   2.  Sets text color to 'white' for values < 60 and 'black' otherwise.
%   3.  Renders formatted text ('%.1f') at the center of each cell.
%
%   Syntax:
%   add_heatmap_values(ax, data, fontSize)
%
%   Inputs:
%   ax (axes handle):   Target axes.
%   data (matrix):      Data matrix (values approx 0-100).
%   fontSize (scalar):  Font size for labels.
%   forceColor (char):  (Optional) Force a specific color (e.g., 'k', 'w').
%                       Pass [] or '' to use automatic contrast.
%
%--------------------------------------------------------------------------

if nargin < 4
    forceColor = []; % Default to automatic contrast
end

% Loop through matrix to print values
[rows, cols] = size(data);
for r = 1:rows
    for c = 1:cols
        val = data(r, c);
        
        % Skip NaNs
        if ~isnan(val)
            % Set text color based on background intensity for readability
            % Parula: Low values are dark blue (need white text), 
            % High values are yellow (need black text).
            % Threshold set at 60% for optimal contrast.
            % Determine color
            if ~isempty(forceColor)
                textColor = forceColor;
            else
                % Automatic contrast logic
                if val < 60
                    textColor = 'w';
                else
                    textColor = 'k';
                end
            end
            
            text(ax, c, r, sprintf('%.0f', val), ...
                'HorizontalAlignment', 'center', ...
                'VerticalAlignment', 'middle', ...
                'FontSize', fontSize, ...
                'FontWeight', 'normal', ... % normal or bold
                'Color', textColor);
        end
    end
end

end

%--------------------------------------------------------------------------

function [stats_corrected, n_corrected] = apply_multiple_comparison_correction(p_values_full, method, scope, dim_idx, subset_mask)
%--------------------------------------------------------------------------
% Till Habersetzer, 11.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   Adjusts p-values for multiple comparisons using conservative FWER 
%   controls (Bonferroni, Bonferroni-Holm) or the False Discovery Rate 
%   (Benjamini-Hochberg). Designed for multi-dimensional neural data to 
%   define the "statistical family" across flexible dimensions.
%
%   Correction Methods:
%   'bonferroni'      - Controls FWER. Conservative.
%                       Formula: p_adj = min(p_raw * n, 1.0)
%   'bonferroni-holm' - Controls FWER. Sequentially rejective (step-down).
%                       More power than Bonferroni. Calls: bonf_holm().
%   'fdr'             - Controls FDR. 
%                       Procedure: Benjamini-Hochberg (requires mafdr).
%
%   Operation Scopes:
%   'all'           - Global: Pools all non-NaN values in the matrix 
%                     into a single correction family.
%   'per-condition' - Independent: Iterates through dim_idx, correcting 
%                     each slice separately.
%   'subset'        - Targeted: Applies correction only to indices 
%                     specified by 'subset_mask' along 'dim_idx'.
%
%   Syntax:
%   [p_adj, n] = apply_multiple_comparison_correction(p_mat, 'fdr', 'all')
%   [p_adj, n] = apply_multiple_comparison_correction(p_mat, 'bonferroni-holm', ...
%                                                      'per-condition', 2)
%
%   Inputs:
%   p_values_full   - [matrix] Array of raw p-values (handles NaNs).
%   method          - [string] 'bonferroni', 'bonferroni-holm', or 'fdr'.
%   scope           - [string] 'all', 'per-condition', or 'subset'.
%   dim_idx         - [scalar] The dimension representing conditions.
%   subset_mask     - [logical] Vector used only for 'subset' scope.
%
%   Outputs:
%   stats_corrected - [matrix] Corrected p-values (same shape as input).
%   n_corrected     - [vector/scalar] Number of valid tests per family.
%--------------------------------------------------------------------------

stats_corrected = p_values_full;
n_corrected     = 0;

% Validate Method and Toolbox
is_fdr  = strcmpi(method, 'fdr');
is_bonf = strcmpi(method, 'bonferroni');
is_holm = strcmpi(method, 'bonferroni-holm');

if ~is_fdr && ~is_bonf && ~is_holm
    error('Invalid method: Use ''bonferroni'', ''bonferroni-holm'', or ''fdr''.');
end

% Check for Bioinformatics Toolbox if FDR is requested
if strcmpi(method, 'fdr') && ~exist('mafdr', 'file')
    error('Bioinformatics Toolbox missing. Cannot perform FDR correction.');
end

% 1. Global correction: Everything that isn't NaN
%------------------------------------------------
if strcmpi(scope, 'all')
    valid_mask  = ~isnan(p_values_full);
    p_valid     = p_values_full(valid_mask);
    n_tests     = numel(p_valid);
    n_corrected = n_tests;
    
    if n_tests > 0
        if is_bonf
            stats_corrected(valid_mask) = min(p_valid .* n_tests, 1.0);
        elseif is_holm
            [stats_corrected(valid_mask), ~] = bonf_holm(p_valid);
        else
            stats_corrected(valid_mask) = mafdr(p_valid, 'BHFDR', true);
        end
    end
    fprintf('%s applied globally (n = %d).\n', method, n_corrected);

% 2. Per-condition correction: Loop through the specified dimension
%------------------------------------------------------------------
elseif strcmpi(scope, 'per-condition')
    n_slices    = size(p_values_full, dim_idx);
    indexer     = repmat({':'}, 1, ndims(p_values_full));
    n_corrected = zeros(n_slices, 1);
    
    for i = 1:n_slices
        indexer{dim_idx} = i;
        p_slice          = p_values_full(indexer{:});
        
        valid_mask     = ~isnan(p_slice);
        p_valid        = p_slice(valid_mask);
        n_tests        = numel(p_valid);
        n_corrected(i) = n_tests;
        
        if n_tests > 0
            if is_bonf
                p_slice(valid_mask) = min(p_valid .* n_tests, 1.0);
            elseif is_holm
                [p_slice(valid_mask), ~] = bonf_holm(p_valid);
            else
                p_slice(valid_mask) = mafdr(p_valid, 'BHFDR', true);
            end
            stats_corrected(indexer{:}) = p_slice;
        end

        fprintf('%s applied per index along dim %d (n = %d).\n', method, dim_idx, n_tests);
    end

% 3. Subset correction: Correct only specific indices on dim_idx
%---------------------------------------------------------------
elseif strcmpi(scope, 'subset')
    indexer          = repmat({':'}, 1, ndims(p_values_full));
    indexer{dim_idx} = subset_mask;
    p_subset         = p_values_full(indexer{:});
    
    valid_mask  = ~isnan(p_subset);
    p_valid     = p_subset(valid_mask);
    n_tests     = numel(p_valid);
    n_corrected = n_tests;
    
    if n_tests > 0
        if is_bonf
            p_subset(valid_mask) = min(p_valid .* n_tests, 1.0);
        elseif is_holm
            [p_subset(valid_mask), ~] = bonf_holm(p_valid);
        else
            p_subset(valid_mask) = mafdr(p_valid, 'BHFDR', true);
        end
        stats_corrected(indexer{:}) = p_subset;
    end
    fprintf('%s applied to subset (n = %d).\n', method, n_corrected);

% 4. Error handling for unrecognized scope
%-----------------------------------------
else
    error('Unrecognized scope: ''%s''. Use ''all'', ''per-condition'', or ''subset''.', scope);
end

end

%--------------------------------------------------------------------------

function stars = get_significance_stars(p)
%--------------------------------------------------------------------------
% Till Habersetzer, 09.12.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   Converts a numeric p-value into a character string of asterisks 
%   representing standard statistical significance levels.
%
%   WORKFLOW:
%   1.  Receives a single p-value.
%   2.  Compares it against standard thresholds:
%       - p < 0.001 -> '***'
%       - p < 0.01  -> '**'
%       - p < 0.05  -> '*'
%       - otherwise -> ''
%
%   INPUTS:
%   -   p:     Scalar numeric value (the p-value to check).
%
%   OUTPUTS:
%   -   stars: String/Char array containing the asterisks.
%--------------------------------------------------------------------------

    if p < 0.001
        stars = '***';
    elseif p < 0.01
        stars = '**';
    elseif p < 0.05
        stars = '*';
    else
        stars = '';
    end
end

%--------------------------------------------------------------------------

function out = apply_fisher_z_transform(x)
%--------------------------------------------------------------------------
% Till Habersetzer, 25.02.2026
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   Applies the Fisher Z-transformation (atanh) to correlation coefficients
%   to stabilize variance and normalize the sampling distribution.
%
%   WORKFLOW:
%   1.  Identifies non-NaN indices to preserve data structure.
%   2.  Clips values to [-0.999, 0.999] to prevent infinite results at |r|=1.
%   3.  Computes atanh for valid numeric entries.
%   4.  Ensures r = 0 remains z = 0 and NaNs remain NaNs.
%
%   INPUTS:
%   -   x:     Scalar, vector, or matrix of correlation coefficients (r).
%
%   OUTPUTS:
%   -   out:   Transformed values in Z-space.
%--------------------------------------------------------------------------

    % Initialize output with NaNs to match input shape
    out = nan(size(x));
    
    % Create a logical mask for valid numbers
    % This prevents the '0/0' or 'max(NaN)' logic errors
    idx = ~isnan(x);
    
    if any(idx, 'all')
        % 1. Clip values to avoid atanh(1) = Inf
        % 2. Apply atanh only to non-NaN elements
        clipped_vals = max(min(x(idx), 0.999), -0.999);
        out(idx)     = atanh(clipped_vals);
    end

end

function out = apply_inverse_fisher_z_transform(z)
%--------------------------------------------------------------------------
% Till Habersetzer, 26.02.2026
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   Applies the inverse Fisher Z-transformation (tanh) to Z-scores
%   to return them to the correlation coefficient (r) space.
%
%   WORKFLOW:
%   1.  Identifies non-NaN indices to preserve data structure.
%   2.  Computes tanh for valid numeric entries.
%   3.  Ensures z = 0 remains r = 0 and NaNs remain NaNs.
%
%   INPUTS:
%   -   z:     Scalar, vector, or matrix of Fisher Z-scores.
%
%   OUTPUTS:
%   -   out:   Transformed values in Correlation space (r).
%--------------------------------------------------------------------------
    % Initialize output with NaNs to match input shape
    out = nan(size(z));
    
    % Create a logical mask for valid numbers
    idx = ~isnan(z);
    
    if any(idx, 'all')
        % Apply tanh to non-NaN elements to transform back to [-1, 1]
        out(idx) = tanh(z(idx));
    end
end