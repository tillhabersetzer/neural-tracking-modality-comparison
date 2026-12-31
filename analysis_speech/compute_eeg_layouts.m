%--------------------------------------------------------------------------
% Till Habersetzer, 30.09.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% DESCRIPTION:
% This script generates 2D plotting layouts for EEG sensors using the
% FieldTrip toolbox. It iterates through specified subjects and sessions,
% reads EEG sensor locations from (preprocessed) FIF data, and creates two
% separate layouts: one for all EEG channels and another for a specific
% subset of ear-EEG channels.
%
% INPUT:
% - Preprocessed MEG/EEG data in BIDS format (.fif files). The script can
%   be configured to use raw, maxfiltered, or ICA-corrected data.
% - A 'settings_decoding.m' file defining paths and parameters.
%
% OUTPUT:
% - Saves two layout files (.mat) per subject in the specified derivatives
%   directory for use in FieldTrip plotting functions (e.g., ft_topoplotER).
%
% NOTE:
% The script uses the 'olsa' task from the first run as a reference to
% extract sensor information, as this file contains the reference head
% position from MaxFilter (ses-01).
%--------------------------------------------------------------------------

close all;
clearvars;
clc;

%% Settings
%--------------------------------------------------------------------------

subjects = 0:20;     % Subject IDs to process
sessions = 1:2;      % Session numbers

% Import main settings from an external file
settings_decoding;

% Preprocessing settings
%-----------------------
use_maxfilter = settings.use_maxfilter; % check whether maxfiltered data should be analyzed
use_ica       = settings.use_ica; % check whether ica preprocessed data should be analyzed

% Reference task
task = 'olsa';
run  = 'run-01';

% Channels
ear_eeg_channels = settings.cfg_sensors.ear_eeg.both;

%% Compute Layouts
%--------------------------------------------------------------------------
n_subj = length(subjects);

for sub_idx = 1:n_subj
    subject = sprintf('sub-%02d', subjects(sub_idx));

    for ses_idx = sessions
        session = sprintf('ses-0%d', ses_idx);

        % Define datapath
        %----------------
        if use_maxfilter && use_ica
            rawdata_path = fullfile(settings.path2ica(subject));
            filename     = sprintf('%s_%s_task-%s_%s_proc-ica_meg.fif',subject,session,task,run);
            data_path    = fullfile(rawdata_path,filename);

        elseif use_maxfilter && ~use_ica
            rawdata_path = fullfile(settings.path2derivatives,subject,'maxfilter');
            % Use movement-corrected data first if available
            if strcmp(subject,'sub-00')
                filename = sprintf('%s_%s_task-%s_%s_proc-tsss_meg.fif',subject,session,task,run); 
            else  
                filename = sprintf('%s_%s_task-%s_%s_proc-tsss-mc_meg.fif',subject,session,task,run); 
            end
            data_path    = fullfile(rawdata_path,filename);
    
        else
            rawdata_path = fullfile(settings.path2bids,subject,session,'meg');
            filename     = sprintf('%s_%s_task-%s_%s_meg.fif',subject,session,task,run);
            data_path    = fullfile(rawdata_path,filename);
            % badchannels  = settings.badchannels; 
           
        end

        % dont check -> must be true
        % if isfile(data_path)
        % end

        % Load data
        %------------------------------------------------------------------
        elec = ft_read_sens(data_path,'senstype','eeg');

        % Show 3D
        % figure
        % ft_plot_sens(elec, 'elecshape', 'disc','label','on');

        % EEG - all channels
        %-------------------
        elec        = ft_read_sens(data_path,'senstype','eeg'); 
        cfg         = [];
        cfg.elec    = elec;
        cfg.channel = 'EEG';
        layout_eeg = ft_prepare_layout(cfg);

        % Visualize layout
        % cfg        = [];
        % cfg.layout = layout_eeg;
        % ft_layoutplot(cfg) 

        % EEG - ear eeg channels
        %-----------------------
        elec           = ft_read_sens(data_path,'senstype','eeg'); 
        cfg            = [];
        cfg.elec       = elec;
        cfg.channel    = ear_eeg_channels;
        layout_ear_eeg = ft_prepare_layout(cfg);

        % Visualize layout
        % cfg        = [];
        % cfg.layout = layout_ear_eeg;
        % ft_layoutplot(cfg) 

        % Save results
        %------------------------------------------------------------------
        dir2save = settings.path2layout(subject);
        if ~exist(dir2save,'dir')
            mkdir(dir2save)
        end

        % eeg-all
        fname = sprintf(settings.fnames.layout,subject,session,'eeg');
        save(fullfile(dir2save,fname),'layout_eeg','-v7.3'); 
        fprintf("\n%s from %s saved.\n",fname,subject)
        % ear-eeg
        fname = sprintf(settings.fnames.layout,subject,session,'ear_eeg');
        save(fullfile(dir2save,fname),'layout_ear_eeg','-v7.3'); 
        fprintf("\n%s from %s saved.\n",fname,subject)

    end  % sessions
end % subjects
