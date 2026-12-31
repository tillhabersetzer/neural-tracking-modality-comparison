%--------------------------------------------------------------------------
% Till Habersetzer, 26.08.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% SCRIPT DESCRIPTION:
% This script loads pre-computed metadata from JSON files for a list of 
% subjects who participated in two experimental sessions. The metadata 
% contains information about the number of EOG artifacts and the proportion 
% of epochs dropped during ICA preprocessing.
%
% The script generates two figures to visualize this data:
% 1. A 2x1 plot showing the absolute count of EOG artifacts for each 
%    subject and recording file, separated by session.
% 2. A 2x1 plot showing the percentage of dropped epochs for each 
%    subject and recording file, also separated by session.
%
% The y-axes of the subplots within each figure are linked to ensure 
% consistent scaling for direct comparison between sessions.
%--------------------------------------------------------------------------

close all
clearvars
clc 

%% Import main settings 
%--------------------------------------------------------------------------
run('../settings_decoding.m'); 

%% Script settings
%--------------------------------------------------------------------------

% Select subjects
subjects = 0:20;
n_subj   = length(subjects);

% Select sessions
sessions = 1:2;
n_ses    = length(sessions);

% Select filenames 
fnames_all            = struct();
fnames_all.('ses_01') = {'olsa_run_01','olsa_run_02','olsa_run_03','audiobook1_run_01','audiobook1_run_02'};
fnames_all.('ses_02') = {'olsa_run_01','olsa_run_02','olsa_run_03','audiobook2_run_01','audiobook2_run_02'};
n_fnames   = length(fnames_all.('ses_01'));

% Ear-EEG-channels
ear_eeg_channels = settings.cfg_sensors.ear_eeg.both;

%% Import data
%--------------------------------------------------------------------------
n_artifacts_eog               = zeros(n_subj,n_ses,n_fnames); % subjects x sessions x n_files
subjectnames                  = cell(1,n_subj);
prop_dropped_epochs           = zeros(n_subj,n_ses,n_fnames); % proportion of dropped epochs
n_bad_channels_eeg            = zeros(n_subj,n_ses,n_fnames); % number of bad channels
n_bad_channels_ear_eeg        = zeros(n_subj,n_ses,n_fnames); 
n_bad_channels_eeg_pooled     = zeros(n_subj,n_ses); % number of bad channels pooled across all recordings
n_bad_channels_ear_eeg_pooled = zeros(n_subj,n_ses); 

for sub_idx = 1:n_subj % Loop over subjects

    subject = sprintf('sub-%02d',subjects(sub_idx));
    subjectnames{sub_idx} = subject;

    fname2load = fullfile(settings.path2ica(subject),sprintf('%s_metadata_proc-ica_meg.json',subject));
    jsonText   = fileread(fname2load);
    data       = jsondecode(jsonText);

    for ses_idx = 1:n_ses % Loop over sessions
    
        session = sprintf('ses-%02d',ses_idx);

        bad_channels_pooled = {};
        for f_idx = 1:n_fnames
            % EOG
            n_artifacts_eog(sub_idx,ses_idx,f_idx)     = data.(strrep(session,'-','_')).eog_events.(fnames_all.(strrep(session,'-','_')){f_idx});
            % Dropped epochs
            n_epochs  = data.(strrep(session,'-','_')).epochs_dropped.(fnames_all.(strrep(session,'-','_')){f_idx}).all;
            n_dropped = data.(strrep(session,'-','_')).epochs_dropped.(fnames_all.(strrep(session,'-','_')){f_idx}).dropped;
            prop_dropped_epochs(sub_idx,ses_idx,f_idx) = n_dropped/n_epochs*100;
            % Bad channels
            bad_channels                              = data.(strrep(session,'-','_')).bad_channels.(fnames_all.(strrep(session,'-','_')){f_idx});
            bad_channels_pooled                       = [bad_channels_pooled; bad_channels(:)];                    
            n_bad_channels_eeg(sub_idx,ses_idx,f_idx) = numel(bad_channels);
            if ~isempty(bad_channels)
                n_bad_channels_ear_eeg(sub_idx,ses_idx,f_idx) = sum(ismember(bad_channels, ear_eeg_channels));
            else
                n_bad_channels_ear_eeg(sub_idx,ses_idx,f_idx) = 0;
            end  
            clear bad_channels
        end
        % keep only unique channels
        bad_channels_pooled                            = unique(bad_channels_pooled);
        n_bad_channels_eeg_pooled(sub_idx,ses_idx)     = numel(bad_channels_pooled);
        n_bad_channels_ear_eeg_pooled(sub_idx,ses_idx) = sum(ismember(bad_channels_pooled, ear_eeg_channels));
        clear bad_channels_pooled
    end 
    clear data bad_channels
end
disp('Data loaded and processed.')

%% Visualiuze amount of EOG-artifacts
%--------------------------------------------------------------------------

% Create a figure that fills the screen for better visibility
figure('color','white','name','Amount of EOG artifacts','WindowState', 'maximized');
tiledlayout(2, 1);

% Plot for Ses-01
%--------------------------------------------------------------------------
ax1 = nexttile; 

% Extract data for ses-01, squeezing it from 3D to 2D
data_ses1 = squeeze(n_artifacts_eog(:, 1, :));

% Create the grouped bar plot
bar(data_ses1);

title('Ses-01: EOG Artifacts per Subject and File');
ylabel('Number of EOG Artifacts');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend, replacing underscores for readability
legend(strrep(fnames_all.ses_01, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% Plot for Ses-02
%--------------------------------------------------------------------------
ax2 = nexttile;

data_ses2 = squeeze(n_artifacts_eog(:, 2, :));

bar(data_ses2);

% Add title and labels
title('Ses-02: EOG Artifacts per Subject and File');
ylabel('Number of EOG Artifacts');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend
legend(strrep(fnames_all.ses_02, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% This ensures they share the same limits for direct comparison.
linkaxes([ax1, ax2], 'y');

%% Visualiuze amount of dropped epochs for ICA
%--------------------------------------------------------------------------

% Create a figure that fills the screen for better visibility
figure('color','white','name','Amount of dropped epochs for ICA','WindowState', 'maximized');
tiledlayout(2, 1);

% Plot for Ses-01
%--------------------------------------------------------------------------
ax1 = nexttile; 

% Extract data for ses-01, squeezing it from 3D to 2D
data_ses1 = squeeze(prop_dropped_epochs(:, 1, :));

% Create the grouped bar plot
bar(data_ses1);

title('Ses-01: Percentage of dropped epochs per Subject and File');
ylabel('Percentage of dropped epochs');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend, replacing underscores for readability
legend(strrep(fnames_all.ses_01, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% Plot for Ses-02
%--------------------------------------------------------------------------
ax2 = nexttile;

data_ses2 = squeeze(prop_dropped_epochs(:, 2, :));

bar(data_ses2);

% Add title and labels
title('Ses-02: Percentage of dropped epochs per Subject and File');
ylabel('Percentage of dropped epochs');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend
legend(strrep(fnames_all.ses_02, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% This ensures they share the same limits for direct comparison.
linkaxes([ax1, ax2], 'y');

%% Visualiuze amount of bad EEG channels
%--------------------------------------------------------------------------

% Select channels
% chan2plot = 'EEG';
chan2plot = 'ear-EEG';

switch chan2plot
    case 'EEG'
        data2plot = n_bad_channels_eeg;
    case 'ear-EEG'
        data2plot = n_bad_channels_ear_eeg;
end

% Create a figure that fills the screen for better visibility
figure('color','white','name','Amount of bad EEG channels','WindowState', 'maximized');
tiledlayout(2, 1);
sgtitle(chan2plot)

% Plot for Ses-01
%--------------------------------------------------------------------------
ax1 = nexttile; 

% Extract data for ses-01, squeezing it from 3D to 2D
data_ses1 = squeeze(data2plot(:, 1, :));

% Create the grouped bar plot
bar(data_ses1);

title('Ses-01: Total number of bad channels per Subject and File');
ylabel('Number of bad channels');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend, replacing underscores for readability
legend(strrep(fnames_all.ses_01, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% Plot for Ses-02
%--------------------------------------------------------------------------
ax2 = nexttile;

data_ses2 = squeeze(data2plot(:, 2, :));

bar(data_ses2);

% Add title and labels
title('Ses-02: Total number of bad channels per Subject and File');
ylabel('Number of bad channels');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

% Add a legend
legend(strrep(fnames_all.ses_02, '_', '-'), 'Location', 'northwest');
grid on; 
grid minor;

% This ensures they share the same limits for direct comparison.
linkaxes([ax1, ax2], 'y');

%% Visualiuze amount of bad EEG channels pooled over recordings
%--------------------------------------------------------------------------

% Select channels
chan2plot = 'EEG';
% chan2plot = 'ear-EEG';

switch chan2plot
    case 'EEG'
        data2plot = n_bad_channels_eeg_pooled;
    case 'ear-EEG'
        data2plot = n_bad_channels_ear_eeg_pooled;
end

% Create a figure that fills the screen for better visibility
figure('color','white','name','Amount of bad EEG channels pooled over recordings','WindowState', 'maximized');
tiledlayout(2, 1);
sgtitle(chan2plot)

% Plot for Ses-01
%--------------------------------------------------------------------------
ax1 = nexttile; 

% Extract data for ses-01, squeezing it from 3D to 2D
data_ses1 = squeeze(data2plot(:, 1));

% Create the grouped bar plot
bar(data_ses1);

title('Ses-01: Total number of bad channels per Subject');
ylabel('Number of bad channels');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

grid on; 
grid minor;

% Plot for Ses-02
%--------------------------------------------------------------------------
ax2 = nexttile;

data_ses2 = squeeze(data2plot(:, 2));

bar(data_ses2);

% Add title and labels
title('Ses-02: Total number of bad channels per Subject');
ylabel('Number of bad channels');
xlabel('Subjects');

xticks(1:n_subj);
xticklabels(subjectnames);
xtickangle(45);

grid on; 
grid minor;

% This ensures they share the same limits for direct comparison.
linkaxes([ax1, ax2], 'y');


