function prediction_single_sentences_decoding(settings, subject, condition)
%--------------------------------------------------------------------------
% Till Habersetzer, 29.08.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   This function tests the generalization of a pre-trained neural decoding
%   model (backward TRF). It loads a model previously trained on continuous
%   audiobook data and evaluates its performance on the Oldenburg Sentence
%   Test (OLSA) dataset on a trial-by-trial basis.
%
%   The analysis is performed separately for each signal-to-noise ratio
%   (SNR) present in the OLSA data. For each SNR, it computes the model's
%   prediction accuracy against the true sentence envelope and compares it to
%   several robust baselines.
%
%   Key Steps:
%   1.  Loads preprocessed OLSA data and the corresponding pre-trained
%       audiobook TRF model.
%   2.  Applies normalization (z-scoring and scaling) to the neural and
%       audio data, respectively.
%   3.  Uses the loaded model to predict the speech envelope for each
%       individual OLSA sentence trial.
%   4.  Iterates through each unique SNR level found in the data.
%   5.  For each SNR, it computes and stores four distinct performance metrics:
%       a.  Standard Performance: Trial-wise correlation between the true
%           and predicted envelope for each sentence.
%       b.  Shuffled Baseline: A null distribution from correlating
%           mismatched (deranged) true and predicted trials.
%       c.  Time-Shifted Shuffled Baseline: A stricter null distribution
%           using mismatched trials that are also randomly time-shifted.
%       d.  Mean Sentence Baseline: Correlation of each prediction against the
%           average OLSA sentence envelope to test for stimulus specificity.
%   6.  Saves all computed statistics, organized by SNR, into a single .mat file.
%
%   Syntax:
%   prediction_single_sentences_decoding(settings, subject, condition)
%
%   Inputs:
%   settings (struct):      A structure with all necessary paths and parameters.
%   subject (char/string):  The subject identifier (e.g., 'sub-01').
%   condition (char/string):The session to process ('ses-01', 'ses-02') or
%                           pool ('ses-pooled').
%
%   Outputs:
%   This function does not return any variables to the workspace but saves
%   a .mat file to the directory specified in 'settings.path2decoding'.
%   The saved file contains a 'results' struct with the computed
%   'stats_olsa' and 'event_description'.
%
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

for sens_idx = 1:n_sens % Loop over sensors / channels

    sensor = sensors4analysis{sens_idx};
     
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
    clear data
    fprintf("Audiobook and olsa data from %s/%s/%s is loaded.\n",subject,condition,sensor);

    %% Import trained model and mean sentence
    %----------------------------------------------------------------------
    % Trained Model
    fname = sprintf(settings.fnames.training_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin));
    data  = importdata(fullfile(settings.path2decoding_training(subject),fname));   
    model = data.model;
    clear data

    % Mean sentence
    fname             = sprintf(settings.fnames.audio_olsa, settings.helper.formatFreqBand(bpfreq));    
    audio_envelopes   = importdata(fullfile(settings.path2derivatives,'stimuli',fname));
    mean_envelope     = audio_envelopes.envelope_avg;
    mean_envelope_idx = audio_envelopes.audio_detection_avg;
    clear audio_envelopes

    %% Apply z-scoring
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
        % mean_envelope = (mean_envelope-mean(mean_envelope,'all'))/std(mean_envelope,0,'all');

        % Max-abs-scaling
        %----------------
        % only on audio data
        % epochs_neuro_olsa = apply_scaling_epochs(epochs_neuro_olsa,sensor);
        epochs_audio_olsa = apply_scaling_epochs(epochs_audio_olsa,'audio');
        mean_envelope     = mean_envelope ./ max(abs(mean_envelope), [], 2);

        fprintf('Normalization to neuro and audio data applied.\n')
    end

    %% Compute predication scores - Preparations
    %----------------------------------------------------------------------
    
    % Check if channel order is identical in olsa and audiobook meg recordings
    %--------------------------------------------------------------------------
    [chanidx1,chanidx2] = match_str(epochs_neuro_audiobook_label,epochs_neuro_olsa.label);
    if ~isequal(chanidx1,chanidx2)
        error('Channel labels have different order!')
    end
    clear chanidx1 chanidx2
    
    % Compute predictions and Correlations
    %-------------------------------------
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
    n_max                      = max(n_trials); % max of sentences across conditions
    stats_sorted               = struct();
    stats_sorted.r             = nan(n_snrs,n_max);

    stats_shuffled             = struct(); % returns full permutation matrix without fix points
    stats_shuffled.r           = nan(n_snrs,n_max^2-n_max);
 
    stats_shuffled_circshift   = struct(); % returns full permutation matrix without fix points
    stats_shuffled_circshift.r = nan(n_snrs,n_max^2-n_max);

    stats_mean_sentence        = struct();
    stats_mean_sentence.r      = nan(n_snrs,max(n_trials));

    mean_envelope_cropped      = mean_envelope(mean_envelope_idx);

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
        
        % (0) Compute Correlations on sorted sentences
        %------------------------------------------------------------------
        r = nan(1,n_trials_snr);
   
        % Loop over sentences
        for trl_idx = 1:n_trials_snr
            [r(trl_idx), ~] = mTRFevaluate(epochs_audio{trl_idx},pred_audio{trl_idx},...
                                           'dim', settings.decoding.decoder.dim,...
                                           'corr', settings.decoding.decoder.corr_metric);
        end
    
        stats_sorted.r(snr_idx,1:n_trials_snr) = r;
        clear r 

        % (1) Correlation with shuffled data
        %------------------------------------------------------------------
        % sentences not circularly shifted 
        circ_shift = false;

        stats_shuffled_snr = compute_null_distribution_single_trials(epochs_audio, ...
                                                                     pred_audio, ...
                                                                     settings.decoding.decoder.dim, ...
                                                                     settings.decoding.decoder.corr_metric, ...
                                                                     circ_shift, ...
                                                                     []); % fs_audio

        n_sentences                             = numel(stats_shuffled_snr.r);
        stats_shuffled.r(snr_idx,1:n_sentences) = stats_shuffled_snr.r;
        clear stats_shuffled_snr   

        % (2) Correlation with shuffled and circular shifted data
        %------------------------------------------------------------------
        % fs_audio = epochs_neuro_olsa.fsample; % at least 1s shift
        % sentences circularly shifted 
        circ_shift = true;

        stats_shuffled_circshift_snr = compute_null_distribution_single_trials(epochs_audio, ...
                                                                               pred_audio, ...
                                                                               settings.decoding.decoder.dim, ...
                                                                               settings.decoding.decoder.corr_metric, ...
                                                                               circ_shift, ...
                                                                               []); % fs_audio

        n_sentences                                       = numel(stats_shuffled_circshift_snr.r);
        stats_shuffled_circshift.r(snr_idx,1:n_sentences) = stats_shuffled_circshift_snr.r;
 
        clear stats_shuffled_circshift_snr

        % (3) Correlation with mean sentence
        %------------------------------------------------------------------
        r = nan(1,n_trials_snr);
   
        % Loop over sentences
        for trl_idx = 1:n_trials_snr

            % Adjust mean envelope and envelope prediction to same length
            min_dur = min(length(mean_envelope_cropped),length(pred_audio{trl_idx}));

            [r(trl_idx), ~] = mTRFevaluate(mean_envelope_cropped(1:min_dur),pred_audio{trl_idx}(1:min_dur),...
                                                      'dim', settings.decoding.decoder.dim,...
                                                      'corr', settings.decoding.decoder.corr_metric);
        end
    
        stats_mean_sentence.r(snr_idx,1:n_trials_snr) = r;
        clear r 

    end % Loop over snrs

    % Store computed statistics
    %--------------------------
    stats_olsa                    = struct;
    stats_olsa.sorted             = stats_sorted;
    stats_olsa.shuffled           = stats_shuffled;
    stats_olsa.shuffled_circshift = stats_shuffled_circshift;
    stats_olsa.mean_sentence      = stats_mean_sentence;
    stats_olsa.snrs               = snrs;
    stats_olsa.intelligibilities  = intellis;
    stats_olsa.n_trials_per_snr   = n_trials;

    %% Save results
    %----------------------------------------------------------------------
    dir2save = settings.path2decoding_testing(subject);
    if ~exist(dir2save,'dir')
        mkdir(dir2save)
    end
    fname = sprintf(settings.fnames.prediction_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin),'single_sentences');

    results                   = struct();
    results.event_description = event_description;
    results.stats_olsa        = stats_olsa;
    save(fullfile(dir2save,fname),'results','-v7.3'); 
    fprintf("\n%s from %s saved.\n",fname,subject)

end % Loop over sensors 

end % end of function