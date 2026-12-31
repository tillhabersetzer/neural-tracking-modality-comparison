function training_decoding(settings, subject, condition)
%--------------------------------------------------------------------------
% Till Habersetzer, 27.01.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   This function implements a complete subject-level training and testing
%   pipeline for a neural decoding model. It uses the mTRF Toolbox to train
%   a backward Temporal Response Function (TRF) that reconstructs a speech
%   envelope from multichannel M/EEG data recorded during a continuous
%   audiobook listening task.
%
%   The pipeline handles data from single or multiple pooled sessions. It
%   optimizes the model's regularization parameter (lambda), trains a final
%   model on a portion of the data, and evaluates its predictive performance
%   on held-out test data. The entire process is executed independently for
%   each specified sensor type (e.g., 'meg', 'eeg', 'ear_eeg').
%
%   Key Steps:
%   1.  **Load Data:** Loads preprocessed, epoched neural and audio data for
%       the specified subject, condition, and sensor type.
%   2.  **Normalize Data:** Applies z-score normalization to neural data and
%       max-absolute scaling to the audio envelope to standardize inputs.
%   3.  **Partition Data:** Randomly splits trials into a training set
%       (e.g., 80%) and a held-out test set (e.g., 20%).
%   4.  **Optimize Lambda:** Performs leave-one-out cross-validation on the
%       training data (`mTRFcrossval`) to identify the optimal L2
%       regularization parameter (`lambda`) that maximizes prediction accuracy.
%   5.  **Train Final Model:** Trains the final TRF model on the entire
%       training set (`mTRFtrain`) using the optimal `lambda`.
%   6.  **Evaluate Performance:** Tests the trained model's ability to
%       reconstruct the speech envelope from the held-out neural data
%       (`mTRFpredict`). Performance is benchmarked against a null
%       distribution generated from shuffled stimulus-response pairings.
%   7.  **Save Results:** Saves the trained model, cross-validation metrics,
%       performance statistics, and key parameters into a single `.mat` file.
%
%   Syntax:
%   training_decoding(settings, subject, condition)
%
%   Inputs:
%   settings (struct):      Configuration struct containing all necessary
%                           paths, filenames, and parameters for the decoding
%                           analysis (e.g., mTRF time lags, lambda range).
%   subject (string/char):  Subject identifier (e.g., 'sub-01').
%   condition (string/char):Specifies the dataset to use. Can be a single
%                           session ('ses-01', 'ses-02') or pooled across all
%                           sessions ('ses-pooled').
%
%   Outputs:
%   This function does not return variables to the workspace. It saves a
%   `.mat` file to the directory specified in `settings.path2decoding_training`.
%   The file contains a `results` struct with the following fields:
%   -   cv (struct):        Cross-validation results from `mTRFcrossval`,
%                           containing prediction accuracy (`r`) and error (`err`)
%                           for each lambda value and fold.
%   -   lambda (double):    The optimal regularization parameter chosen from
%                           cross-validation.
%   -   model (struct):     The final trained TRF model from `mTRFtrain`,
%                           containing model weights (`w`), bias (`b`), and time lags.
%   -   stats_test (struct):Prediction statistics on the held-out test data,
%                           with subfields for `sorted` (correctly paired)
%                           and `shuffled` (null distribution) trials.
%   -   stats_all (struct): Prediction statistics on the full dataset (train + test),
%                           also containing `sorted` and `shuffled` subfields.
%   -   n_trials* (double): Trial counts for the total, training, and test sets.
%--------------------------------------------------------------------------

%% Script settings 
%--------------------------------------------------------------------------

% Get selected sensors
sensors4analysis = settings.analysis.sensors;
n_sens           = length(sensors4analysis);

% Apply zscoring of all trials
apply_normalization = settings.decoding.apply_normalization;

% Sanity check plots
plot_results = false;

% Computational parameters
bpfreq           = settings.decoding.bpfreq;
decoder_intgrwin = sort(settings.decoding.decoder.intgrwin,'ascend');

%% Loop over sensors
%--------------------------------------------------------------------------

for sens_idx = 1:n_sens % Loop over sensors / channels

    sensor = sensors4analysis{sens_idx};
 
    %% Import audiobook data 
    %----------------------------------------------------------------------
    switch condition
        case {'ses-01','ses-02'}
            session                = condition;
            % Audiobook
            fname                  = sprintf(settings.fnames.preprocessed_audiobooks,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));  
            data                   = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));   
            epochs_audio_audiobook = data.epochs_audio;
            epochs_neuro_audiobook = data.epochs_neuro;
            n_trials               = length(epochs_audio_audiobook);
            clear data

        case {'ses-03','ses-pooled'} % after first run it is renamed to ses-pooled
            condition              = 'ses-pooled'; % rename condition
            n_ses                  = 2;
            epochs_audio_audiobook = cell(1,n_ses);
            epochs_neuro_audiobook = cell(1,n_ses);

            for ses_idx = 1:2
                session                         = sprintf('ses-0%d',ses_idx);
                % Audiobook
                fname                           = sprintf(settings.fnames.preprocessed_audiobooks,subject,session,sensor,settings.helper.formatFreqBand(bpfreq));  
                data                            = importdata(fullfile(settings.path2decoding_preprocessing(subject),fname));   
                epochs_audio_audiobook{ses_idx} = data.epochs_audio;
                epochs_neuro_audiobook{ses_idx} = data.epochs_neuro;
                clear data
            end

            % Concatenate data over both sessions for z-score and
            % further analysis
            %----------------------------------------------------------
            % Neuro
            cfg                    = [];
            cfg.keepsampleinfo     = 'no'; 
            epochs_neuro_audiobook = ft_appenddata(cfg, epochs_neuro_audiobook{:});
            % Audio
            epochs_audio_audiobook = [epochs_audio_audiobook{:}];
            n_trials               = length(epochs_audio_audiobook);

        otherwise
            error('%s: Unexpected condition requested (condition)!',condition)
    end
    clear data
    fprintf("Audiobook data from %s/%s/%s is loaded.\n",subject,condition,sensor);

    %% Apply normalization: z-scoring & amplitude scaling
    %------------------------------------------------------------------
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
        epochs_neuro_audiobook = apply_zscore_epochs(epochs_neuro_audiobook,sensor);
        % epochs_audio_audiobook = apply_zscore_epochs(epochs_audio_audiobook,'audio');

        % Max-abs-scaling
        %----------------
        % only on audio data
        % epochs_neuro_audiobook = apply_scaling_epochs(epochs_neuro_audiobook,sensor);
        epochs_audio_audiobook = apply_scaling_epochs(epochs_audio_audiobook,'audio');

        fprintf('Normalization to neuro and audio data applied.\n')
    end
    
    %% Train decoder on audio books
    %----------------------------------------------------------------------
    % Performes (nested) cross-validation but outer loop = 1 (simply a
    % single loop on test data) -> can't be updated: stats =
    % mTRFnestedcrossval(stim,resp,fs,Dir,tmin,tmax,lambdas) is broken
    
    n_trials_train = ceil(settings.decoding.decoder.n_portion_training*n_trials); % number of training trials
    n_trials_test  = n_trials - n_trials_train; % number of test trials
    
    % Cross-validation for optimization
    %----------------------------------
    % To optimize the decoders ability to predict stimulus features from new 
    % MEG/EEG data, we tune the regularization parameter using an efficient 
    % leave-one-out cross-validation (CV) procedure.
    
    % take random trials for training and test
    rng("shuffle")
    p = randperm(n_trials);
    
    % lambda_exp = -6:2:6;
    lambda_exp = settings.decoding.decoder.lambda_exp;
    lambdas    = 10.^(lambda_exp );
    
    % Run fast cross-validation
    cv = mTRFcrossval(epochs_audio_audiobook(p(1:n_trials_train)), ... % stimulus
                      epochs_neuro_audiobook.trial(p(1:n_trials_train)), ... % response
                      epochs_neuro_audiobook.fsample, ... % sampling rate (Hz)
                      settings.decoding.decoder.drct, ... % direction
                      decoder_intgrwin(1), ... % minimum time lag (ms)
                      decoder_intgrwin(2), ... % maximum time lag (ms)
                      lambdas, ... % regularization values
                      'dim',settings.decoding.decoder.dim,... % work along the rows, observations in columns
                      'zeropad',settings.decoding.decoder.zeropad, ... % zero-pad the outer rows of the design matrix or delete them
                      'fast',settings.decoding.decoder.fast, ... % use the fast cross-validation method (requires more memory)
                      'corr', settings.decoding.decoder.corr_metric, ... % Spearman's rank correlation coefficient
                      'type', settings.decoding.decoder.type); % use all lags simultaneously to fit a multi-lag model
    
    if plot_results
        % Plot CV accuracy 
        %-----------------
        nlambda = length(lambdas);
        nfold   = n_trials_train;
        figure
        subplot(1,2,1), errorbar(1:numel(lambdas),mean(cv.r),std(cv.r)/sqrt(nfold-1),'linewidth',2)
        set(gca,'xtick',1:nlambda,'xticklabel',lambda_exp), xlim([0,numel(lambdas)+1]), axis square, grid on
        title('CV Accuracy'), xlabel('Regularization (1\times10^\lambda)'), ylabel('Correlation')
        % Plot CV error
        %--------------
        subplot(1,2,2), errorbar(1:numel(lambdas),mean(cv.err),std(cv.err)/sqrt(nfold-1),'linewidth',2)
        set(gca,'xtick',1:nlambda,'xticklabel',lambda_exp), xlim([0,numel(lambdas)+1]), axis square, grid on
        title('CV Error'), xlabel('Regularization (1\times10^\lambda)'), ylabel('MSE')
    end
    
    % Get optimal  regularization hyperparameter
    % (nfold-by-nlambda-by-yvar) == (20x7lambdas)
    [rmax,idx] = max(mean(cv.r,1));
    lambda     = lambdas(idx);
    
    % Train backword model on training data
    %--------------------------------------
    model = mTRFtrain(epochs_audio_audiobook(p(1:n_trials_train)), ...
                      epochs_neuro_audiobook.trial(p(1:n_trials_train)), ...
                      epochs_neuro_audiobook.fsample, ...
                      settings.decoding.decoder.drct, ... 
                      decoder_intgrwin(1), ...
                      decoder_intgrwin(2), ...
                      lambda, ...
                      'dim',settings.decoding.decoder.dim, ...
                      'zeropad',settings.decoding.decoder.zeropad, ...
                      'type', settings.decoding.decoder.type);


    % Add forward model
    %----------------------------------------------------------------------

    fmodel_orig = mTRFtrain(epochs_audio_audiobook(p(1:n_trials_train)), ...
                            epochs_neuro_audiobook.trial(p(1:n_trials_train)), ...
                            epochs_neuro_audiobook.fsample, ...
                            1, ... % direction
                            decoder_intgrwin(1), ...
                            decoder_intgrwin(2), ...
                            lambda, ...
                            'dim',settings.decoding.decoder.dim, ...
                            'zeropad',settings.decoding.decoder.zeropad, ...
                            'type', settings.decoding.decoder.type);


    % Transform backward into forward model: Interpreting model weights
    %------------------------------------------------------------------
    fmodel_transformed = mTRFtransform(model, ...
                                       epochs_neuro_audiobook.trial(p(1:n_trials_train)), ...
                                       'dim',settings.decoding.decoder.dim, ...
                                       'zeropad',settings.decoding.decoder.zeropad);

    % Save models
    %------------
    fmodel                    = struct;
    fmodel.fmodel_orig        = fmodel_orig;
    fmodel.fmodel_transformed = fmodel_transformed;
    fmodel.label              = epochs_neuro_audiobook.label;
    if isfield(epochs_neuro_audiobook,'grad')
        fmodel.grad = epochs_neuro_audiobook.grad;
    end
    if isfield(epochs_neuro_audiobook,'elec')
        fmodel.elec = epochs_neuro_audiobook.elec;
    end

    clear fmodel_orig fmodel_transformed

    %% Evaluate trained decoder model
    %----------------------------------------------------------------------

    % Include Control Condition - Null distribution of shuffled data
    %----------------------------------------------------------------------
    % As long as the number of trials is "small" enough, all possible
    % combinations of pairs can be computed. 
    % Small needs to be defined... computationally...
    
    % (1) Test trials
    %----------------------------------------------------------------------

    % Predict sorted data
    %--------------------
    epochs_audio_test             = epochs_audio_audiobook(p(n_trials_train+1:end));
    [pred_test,stats_test_sorted] = mTRFpredict(epochs_audio_test, ...
                                                epochs_neuro_audiobook.trial(p(n_trials_train+1:end)), ...
                                                model, ...
                                                'zeropad', settings.decoding.decoder.zeropad, ...
                                                'dim', settings.decoding.decoder.dim, ...
                                                'corr', settings.decoding.decoder.corr_metric);

    % Correlation shuffled data
    %--------------------------
    pred_test  = cellfun(@transpose, pred_test, 'UniformOutput', false)';
    % trials not circularly shifted 
    circ_shift = false;

    stats_test_shuffled = compute_null_distribution_single_trials(epochs_audio_test, ...
                                                                  pred_test, ...
                                                                  settings.decoding.decoder.dim, ...
                                                                  settings.decoding.decoder.corr_metric, ...
                                                                  circ_shift, ...
                                                                  []); % fs_audio


    stats_test          = struct;
    stats_test.sorted   = stats_test_sorted;
    stats_test.shuffled = stats_test_shuffled;

    % (2) All trials
    %----------------------------------------------------------------------

    % Predict sorted data
    %--------------------
    [pred_all,stats_all_sorted] = mTRFpredict(epochs_audio_audiobook, ...
                                              epochs_neuro_audiobook.trial, ...
                                              model, ...
                                              'zeropad', settings.decoding.decoder.zeropad, ...
                                              'dim', settings.decoding.decoder.dim, ...
                                              'corr', settings.decoding.decoder.corr_metric);

    % Correlation shuffled data
    %--------------------------
    pred_all = cellfun(@transpose, pred_all, 'UniformOutput', false)';
    % trials not circularly shifted 
    circ_shift = false;

    stats_all_shuffled = compute_null_distribution_single_trials(epochs_audio_audiobook, ...
                                                                 pred_all, ...
                                                                 settings.decoding.decoder.dim, ...
                                                                 settings.decoding.decoder.corr_metric, ...
                                                                 circ_shift, ...
                                                                 []); % fs_audio
    
    stats_all          = struct;
    stats_all.sorted   = stats_all_sorted;
    stats_all.shuffled = stats_all_shuffled;

    % Plot reconstruction 
    %--------------------
    if plot_results
        fs       = epochs_neuro_audiobook.fsample;
        xlim_max = settings.decoding.trialdur;
        figure
        subplot(2,1,1)
        plot((1:length(epochs_audio_test{1}))/fs,epochs_audio_test{1},'linewidth',2), hold on % envelope 1
        plot((1:length(epochs_audio_test{2}))/fs,epochs_audio_test{2},'linewidth',2),  % envelope 2
        plot((1:length(pred_test{1}))/fs,pred_test{1},'linewidth',2), hold off, xlim([0,xlim_max]), grid on % predicted envelope 1
        title('Reconstruction'), xlabel('Time (s)'), ylabel('Amplitude (a.u.)'), legend('Orig sorted','Orig shuffled','Pred sorted')
        
        % Plot test accuracy
        subplot(2,1,2), bar(1,rmax), hold on, bar(2,mean(stats_test_sorted.r)), bar(3,mean(stats_test_shuffled.r)), hold off
        set(gca,'xtick',1:3,'xticklabel',{'Val.','Test sorted','Test shuffled'}), grid on
        title('Model Performance'), xlabel('Dataset'), ylabel('Correlation')
    end
    clear epochs_audio_test pred_test pred_all
    
    %% Save results
    %----------------------------------------------------------------------
    dir2save = settings.path2decoding_training(subject);
    if ~exist(dir2save,'dir')
        mkdir(dir2save)
    end
    fname = sprintf(settings.fnames.training_decoder,subject,condition,sensor,settings.helper.formatFreqBand(bpfreq),settings.helper.formatIntgrWin(decoder_intgrwin));

    results                = struct();
    results.cv             = cv; % cross-validation
    results.lambda         = lambda; % regularization value
    results.n_trials       = n_trials;
    results.n_trials_train = n_trials_train;
    results.n_trials_test  = n_trials_test;
    results.model          = model;
    results.stats_test     = stats_test;
    results.stats_all      = stats_all;
    results.fmodel         = fmodel;

    save(fullfile(dir2save,fname),'results','-v7.3'); 
    fprintf("\n%s from %s saved.\n",fname,subject)

end % Loop over sensors

end % end of function