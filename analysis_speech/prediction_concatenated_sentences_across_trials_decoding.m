function prediction_concatenated_sentences_across_trials_decoding(settings, subject, condition)
%--------------------------------------------------------------------------
% Till Habersetzer, 15.01.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   DESCRIPTION:
%   This function serves as the core analysis pipeline for quantifying 
%   neural speech tracking accuracy (correlation) using a pre-trained 
%   decoder on OLSA sentence data. It evaluates how reconstruction 
%   performance grows as trials are cumulatively concatenated, stratified 
%   by Signal-to-Noise Ratio (SNR).
%
%   STATISTICAL FRAMEWORK:
%   The function computes performance growth curves and validates them 
%   against two null distributions (mismatched trials and time-shifted 
%   mismatched trials). It further evaluates the statistical significance 
%   of performance differences between SNR levels using pairwise 
%   permutation tests.
%
%   WORKFLOW:
%   1.  **Init & Config:** Loads sensor lists, frequency bands, and 
%       integration windows from the 'settings' struct.
%   2.  **Data Loading & Pooling:** Imports preprocessed M/EEG and audio 
%       features. If 'ses-pooled' is selected, it concatenates Ses-01 and 
%       Ses-02 data using 'ft_appenddata' while preserving event metadata.
%   3.  **Decoder Import:** Loads the pre-trained mTRF model specific to 
%       the subject, sensor type, and frequency band.
%   4.  **Differentiated Normalization:** 
%       -   **Neuro Data:** Applies global z-scoring per channel group to 
%           preserve topographic amplitude relationships.
%       -   **Audio Data:** Applies Max-Abs scaling to preserve the 
%           relative power of envelope features.
%   5.  **Neural Reconstruction:** Generates predicted speech envelopes 
%       via 'mTRFpredict' using the loaded decoder.
%   6.  **SNR-Stratified Evaluation:** For each unique SNR level:
%       -   Subsets trials and applies speech-detection windows.
%       -   **Sorted (Real):** Computes $r$ growth curves using trial 
%           bootstrapping (with/without replacement).
%       -   **Shuffled (Null):** Estimates chance level by mismatched 
%           reconstruction (deranged trials).
%       -   **CircShift Shuffled (Strict Null):** Estimates chance level 
%           via mismatched trials combined with random circular shifts.
%   7.  **Pairwise Significance:** Executes 'compare_conditions_permutation_test' 
%       to determine if reconstruction accuracy differs significantly 
%       between SNR levels.
%   8.  **Aggregation:** Saves a 'results' struct containing growth 
%       statistics, SNR metadata, and execution timing.
%
%   INPUTS:
%   - settings (struct): Configuration struct with paths and decoder params.
%   - subject (string): BIDS subject identifier (e.g., 'sub-01').
%   - condition (string): Session ID ('ses-01') or 'ses-pooled'.
%
%   OUTPUTS:
%   - results.mat: Saved in derivatives/decoding-testing. Includes:
%       - .stats_olsa: SNR-specific growth curves and permutation results.
%       - .event_description: Trial metadata (SNR and intelligibility).
%--------------------------------------------------------------------------

%% Script settings 
%--------------------------------------------------------------------------

% Get selected sensors
sensors4analysis = settings.analysis.sensors;
n_sens           = length(sensors4analysis);

% Apply zscoring of all trials
apply_normalization = settings.decoding.apply_normalization;

% Computational parameters
bpfreq           = settings.decoding.bpfreq;
decoder_intgrwin = sort(settings.decoding.decoder.intgrwin,'ascend');

%% Loop over sensors
%--------------------------------------------------------------------------

% Store timing
master_tic = tic;

for sens_idx = 1:n_sens % Loop over sensors / channels

    sensor = sensors4analysis{sens_idx};

    % Timing
    sensor_tic = tic;
     
    %% Import olsa data
    %----------------------------------------------------------------------
    switch condition
        case {'ses-01','ses-02'}
            session                     = condition;
            % Olsa
            fname                       = sprintf(settings.fnames.preprocessed_olsa,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));
            data                        = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));   
            epochs_audio_olsa           = data.epochs_audio;
            epochs_neuro_olsa           = data.epochs_neuro;
            epochs_audio_detection_olsa = data.epochs_audio_detection;
            event_description           = data.event_description;
            clear data

            % Audiobook - only to check for matching channels
            fname                        = sprintf(settings.fnames.preprocessed_audiobooks,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));  
            data                         = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));   
            epochs_neuro_audiobook_label = data.epochs_neuro.label;
            clear data

        case {'ses-03','ses-pooled'}
            condition                   = 'ses-pooled'; % rename condition
            n_ses                       = 2; 
            epochs_audio_olsa           = cell(1,n_ses);
            epochs_neuro_olsa           = cell(1,n_ses);
            epochs_audio_detection_olsa = cell(1,n_ses);
            event_descriptions          = cell(1,n_ses);

            for ses_idx = 1:2
                session = sprintf('ses-0%d',ses_idx);
       
                % Olsa
                fname                                = sprintf(settings.fnames.preprocessed_olsa,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));
                data                                 = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));   
                epochs_audio_olsa{ses_idx}           = data.epochs_audio;
                epochs_neuro_olsa{ses_idx}           = data.epochs_neuro;
                epochs_audio_detection_olsa{ses_idx} = data.epochs_audio_detection;
                event_descriptions{ses_idx}          = data.event_description;
                clear data 
                
                % Audiobook - only to check for matching channels
                fname = sprintf(settings.fnames.preprocessed_audiobooks,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));  
                data  = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));  
                if ses_idx==2
                    [chanidx1,chanidx2] = match_str(epochs_neuro_audiobook_label,data.epochs_neuro.label);
                    if ~isequal(chanidx1,chanidx2)
                        error('Channel labels have different order across sessions!')
                    end
                    clear chanidx1 chanidx2
                end
                epochs_neuro_audiobook_label = data.epochs_neuro.label;
                clear data
            end

            % Concatenate data over both sessions for z-score and
            % further analysis
            %----------------------------------------------------------
            % Neuro
            cfg                = [];
            cfg.keepsampleinfo = 'no'; 
            epochs_neuro_olsa  = ft_appenddata(cfg, epochs_neuro_olsa{:});
            % Audio
            epochs_audio_olsa           = [epochs_audio_olsa{:}];
            epochs_audio_detection_olsa = [epochs_audio_detection_olsa{:}];

            % Event_description
            event_description                = event_descriptions{1};
            event_description.snr_data       = vertcat(event_descriptions{1}.snr_data,event_descriptions{2}.snr_data);
            event_description.intelli_data   = vertcat(event_descriptions{1}.intelli_data,event_descriptions{2}.intelli_data);
            event_description.playlist_data  = vertcat(event_descriptions{1}.playlist_data,event_descriptions{2}.playlist_data);
            event_description.mapping_epochs = vertcat(event_descriptions{1}.mapping_epochs,event_descriptions{2}.mapping_epochs+event_descriptions{1}.mapping_epochs(end)); % add offset
            event_description.mapping_labels = vertcat(event_descriptions{1}.mapping_labels',event_descriptions{2}.mapping_labels');

            % Sanity check: snr + intelligibility
            if ~isequal(event_description.snr_data,epochs_neuro_olsa.trialinfo(:,3)); error('%s: Unexpected snr_data!', subject); end
            if ~isequal(event_description.intelli_data,epochs_neuro_olsa.trialinfo(:,4)); error('%s: Unexpected intelli_data!', subject); end

        otherwise
            error('%s: Unexpected condition requested (condition)!',condition)
    end
 
    fprintf("Audiobook and olsa data from %s/%s/%s is loaded.\n",subject,condition,sensor);

    %% Import trained model 
    %----------------------------------------------------------------------
    % Trained model
    fname = sprintf(settings.fnames.training_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin));
    data  = importdata(fullfile(settings.path2decoding_training(subject),fname));   
    model = data.model;
    clear data

    %% Apply normalization
    %----------------------------------------------------------------------
    % Z-scoring is applied using a single mean and standard deviation
    % calculated from all data points across all trials combined. This ensures
    % a consistent normalization across the entire dataset.
    
    % For neuro data, this global approach preserves the relative amplitude
    % differences (i.e., the topography) between channels, which would be
    % lost if each channel were z-scored independently.
    % For the audio data, the relative power across features is preserved.
    
    % Note: Magnetometers and gradiometers are normalized separately before 
    % being combined for the analysis, due to their different physical units 
    % and scales.

    if apply_normalization
        % Z-score
        %--------
        % only on neuro data
        epochs_neuro_olsa = apply_zscore_epochs(epochs_neuro_olsa,sensor);
        % epochs_audio_olsa = apply_zscore_epochs(epochs_audio_olsa,'audio');
       
        % Max-abs-scaling
        %----------------
        % only on audio data
        % epochs_neuro_olsa = apply_scaling_epochs(epochs_neuro_olsa,sensor);
        epochs_audio_olsa = apply_scaling_epochs(epochs_audio_olsa,'audio');

        fprintf('Normalization to neuro and audio data applied.\n')
    end

    %% Compute prediction scores - Preparations
    %----------------------------------------------------------------------
    
    % Check if channel order is identical in olsa and audiobook meg recordings
    %--------------------------------------------------------------------------
    [chanidx1,chanidx2] = match_str(epochs_neuro_audiobook_label,epochs_neuro_olsa.label);
    if ~isequal(chanidx1,chanidx2)
        error('Channel labels have different order!')
    end
    clear chanidx1 chanidx2

    % Compute prediction for each sentence
    %----------------------------------------------------------------------
    % Includes speech, but also post stimulus timewindow, cause it is 
    % needed for temporal integration of decoder
    [pred_olsa,~] = mTRFpredict(epochs_audio_olsa, ...
                                epochs_neuro_olsa.trial, ...
                                model,...
                                'zeropad', settings.decoding.decoder.zeropad, ...
                                'dim', settings.decoding.decoder.dim, ...
                                'corr', settings.decoding.decoder.corr_metric); 

    % Transpose olsa predictions for conformity
    pred_olsa = cellfun(@transpose, pred_olsa, 'UniformOutput', false)';

    % Prepare snrs to loop over it
    %----------------------------------------------------------------------
    
    % Group according to SNR  
    snr_data         = event_description.snr_data;
    [n_trials, snrs] = groupcounts(snr_data);
    [snrs, sort_idx] = sort(snrs,'ascend');
    n_trials         = n_trials(sort_idx);
    n_snrs           = length(snrs);
    % Intelligibilities
    intelli_data     = event_description.intelli_data;
    [~, intellis]    = groupcounts(intelli_data);
    intellis         = sort(intellis,'ascend');
    n_intellis       = length(intellis);

    if n_snrs ~= n_intellis
        error('Number of snrs (%d) and intelligibilities (%d) are not the same!', n_snrs, n_intellis)
    end

    %% Compute predication scores - Loop over snrs
    %----------------------------------------------------------------------

    % Initialize data
    %----------------
    n_perms                  = 1000; % Number of permutations for null distribution
    stats_sorted             = struct();
    stats_shuffled           = struct();
    stats_shuffled_circshift = struct();

    % Timing statistic
    timing_stats = struct('sorted', nan(1, n_snrs), 'shuffled', nan(1, n_snrs), 'shuffled_circshift', nan(1, n_snrs));
    
    for snr_idx = 1:n_snrs

        % Get subselection of trials for each snr
        %------------------------------------------------------------------
        snr          = snrs(snr_idx);
        idx4snr      = snr_data==snr;
        n_trials_snr = sum(idx4snr);
        if ~ismember(n_trials_snr,[40,80,100,200]) 
            error('Unexpected number of sentences for %s (%d)!',subject, n_trials_snr)
        end

         % Subselect snr trials and apply speech detection window
        epochs_audio = cellfun(@(x,y) x(:,logical(y)), epochs_audio_olsa(idx4snr), epochs_audio_detection_olsa(idx4snr), 'UniformOutput', false);
        pred_audio   = cellfun(@(x,y) x(:,logical(y)), pred_olsa(idx4snr), epochs_audio_detection_olsa(idx4snr), 'UniformOutput', false);

        % Compute vector for subset size to make it computationally less
        % expensive
        %------------------------------------------------------------------
        % Define the building blocks for the sequence
        part1 = 1:50;               % Spacing of 1
        part2 = 52:2:100;           % Spacing of 2
        part3 = 105:5:n_trials_snr; % Spacing of 5 (this part is self-trimming)
        
        % Combine the parts into one long vector
        full_vector = [part1, part2, part3];
        
        % Trim the vector to only include values up to n_trials_snr
        trimmed_vector = full_vector(full_vector <= n_trials_snr);
        
        % Ensure the final n_trials_snr value is always included
        subset_sizes = union(trimmed_vector, n_trials_snr);

        % (0) Compute Correlations on sorted sentences
        %------------------------------------------------------------------
        
        % Settings
        %---------
        % draw_with_replacement = false;
        % circ_shift            = false;
        % tic;
        % stats_snr_sorted_without_replacement = compute_statistic_across_trials(epochs_audio, ...
        %                                                                        pred_audio, ...
        %                                                                        n_perms, ...
        %                                                                        settings.decoding.decoder.dim, ...
        %                                                                        settings.decoding.decoder.corr_metric, ...
        %                                                                        subset_sizes, ...
        %                                                                        draw_with_replacement, ...
        %                                                                        circ_shift, ...
        %                                                                        fs_audio);
        % t1 = toc;

        % Settings
        %---------
        draw_with_replacement = true;
        circ_shift            = false;
        tic;
        stats_snr_sorted_with_replacement = compute_statistic_across_trials(epochs_audio, ...
                                                                            pred_audio, ...
                                                                            n_perms, ...
                                                                            settings.decoding.decoder.dim, ...
                                                                            settings.decoding.decoder.corr_metric, ...
                                                                            subset_sizes, ...
                                                                            draw_with_replacement, ...
                                                                            circ_shift, ...
                                                                            []); % fs_audio
        
        % Settings
        %---------
        draw_with_replacement = true;
        circ_shift            = true;
        stats_snr_sorted_with_replacement_circshift = compute_statistic_across_trials(epochs_audio, ...
                                                                                      pred_audio, ...
                                                                                      n_perms, ...
                                                                                      settings.decoding.decoder.dim, ...
                                                                                      settings.decoding.decoder.corr_metric, ...
                                                                                      subset_sizes, ...
                                                                                      draw_with_replacement, ...
                                                                                      circ_shift, ...
                                                                                      []); % fs_audio


        timing_stats.sorted(1,snr_idx) = toc; 
        stats_sorted.('with_replacement').(sprintf('snr%d',snr_idx))           = stats_snr_sorted_with_replacement;
        stats_sorted.('with_replacement_circshift').(sprintf('snr%d',snr_idx)) = stats_snr_sorted_with_replacement_circshift;

        clear stats_snr_sorted_with_replacement stats_snr_sorted_with_replacement_circshift

        % (1) Correlation with shuffled (deranged) data
        %------------------------------------------------------------------
        % Settings
        %---------
        circ_shift = false;
        tic;
        stats_snr_shuffled = compute_statistic_across_trials_deranged(epochs_audio, ...
                                                                      pred_audio, ...
                                                                      n_perms, ...
                                                                      settings.decoding.decoder.dim, ...
                                                                      settings.decoding.decoder.corr_metric, ...
                                                                      circ_shift, ...
                                                                      [], ... % fs_audio
                                                                      subset_sizes); 

        timing_stats.shuffled(1,snr_idx) = toc; 
        stats_shuffled.(sprintf('snr%d',snr_idx)) = stats_snr_shuffled;                
        clear stats_snr_shuffled

        % (2) Correlation with shuffled (deranged) and circular shifted data
        %-------------------------------------------------------------------
        % Settings
        %---------
        circ_shift = true;
        tic;
        stats_snr_shuffled_circshift = compute_statistic_across_trials_deranged(epochs_audio, ...
                                                                                pred_audio, ...
                                                                                n_perms, ...
                                                                                settings.decoding.decoder.dim, ...
                                                                                settings.decoding.decoder.corr_metric, ...
                                                                                circ_shift, ...
                                                                                [], ... % fs_audio
                                                                                subset_sizes); 
        timing_stats.shuffled_circshift(1,snr_idx) = toc;
        stats_shuffled_circshift.(sprintf('snr%d',snr_idx)) = stats_snr_shuffled_circshift;                
        clear stats_snr_shuffled_circshift

        clear subset_sizes epochs_audio pred_audio

    end % Loop over snrs

    % Compute pairwise comparisons between snr-levels of permutation distributions
    %-----------------------------------------------------------------------------
    % NOTE (Statistical Validity): Do not run `compare_conditions_permutation_test`
    % on bootstrap distributions (`stats_sorted.with_replacement`). The `n_perms`
    % bootstrap replicates are not independent observations; permutation-testing
    % their means treats `n_perms` as the sample size, artificially inflating power
    % and yielding arbitrarily small p-values as `n_perms` increases.
    % Valid alternatives:
    %   1) Compute the bootstrap difference distribution directly (r_snr2 - r_snr1)
    %      and check whether 0 falls outside its 95% CI, OR
    %   2) Permute the original sentence trials between SNR conditions *before*
    %      concatenation and correlation computation.
    permutation_distr = struct();

    tail      = 'right'; % 'right': snr2 > snr1 etc.
    n_perms2  = 1000;
    apply_fdr = true;

    % Without replacement
    % stats_perm_distr                          = compare_conditions_permutation_test(stats_sorted.without_replacement, n_perms2, tail, apply_fdr);
    % permutation_distr.('without_replacement') = stats_perm_distr;

    % With replacement
    stats_perm_distr                       = compare_conditions_permutation_test(stats_sorted.with_replacement, n_perms2, tail, apply_fdr);
    permutation_distr.('with_replacement') = stats_perm_distr;

    % With replacement and circshift
    stats_perm_distr                                 = compare_conditions_permutation_test(stats_sorted.with_replacement_circshift, n_perms2, tail, apply_fdr);
    permutation_distr.('with_replacement_circshift') = stats_perm_distr;

    % Add to stats
    stats_sorted.permutation_distr = permutation_distr;
    clear stats_perm_distr permutation_distr

    % Store computed statistics
    %--------------------------
    stats_olsa                    = struct;
    stats_olsa.sorted             = stats_sorted;
    stats_olsa.shuffled           = stats_shuffled;
    stats_olsa.shuffled_circshift = stats_shuffled_circshift;
    stats_olsa.snrs               = snrs;
    stats_olsa.intelligibilities  = intellis;
    stats_olsa.n_trials_per_snr   = n_trials;
    stats_olsa.timing_seconds     = timing_stats;
    stats_olsa.timing_all         = toc(sensor_tic);
  
    %% Save results
    %----------------------------------------------------------------------
    dir2save = settings.path2decoding_testing(subject);
    if ~exist(dir2save,'dir')
        mkdir(dir2save)
    end
    fname = sprintf(settings.fnames.prediction_decoder_across_trials,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin));

    results                   = struct();
    results.event_description = event_description;
    results.stats_olsa        = stats_olsa;
    save(fullfile(dir2save,fname),'results','-v7.3'); 
    fprintf("\n%s from %s saved.\n",fname,subject)
    
end % Loop over sensors 

total_time = toc(master_tic);
fprintf('\n----------------------------------------------------------\n');
fprintf('Total script execution time: %.2f minutes.\n', total_time / 60);
fprintf('----------------------------------------------------------\n');

end % end of function