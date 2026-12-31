%--------------------------------------------------------------------------
% Till Habersetzer, 02.10.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   A comprehensive analysis and visualization script for decoding results.
%   This script processes pre-computed monotonicity data to identify optimal
%   parameter configurations (frequency bands and integration windows) and
%   generates publication-ready figures.
%
%   Key Steps:
%   1.  **Data Loading & Normalization:** Imports monotonicity results and
%       applies scaling to 'Weighted Spearman' metrics to ensure comparability
%       across sensors.
%
%   2.  **Optimization Analysis:** 
%       - Computes the global optimum (best Frequency x Time pair).
%       - Computes slice optimums (best Frequency averaging over Time, and vice versa).
%       - Utilizes Fisher Z-transformation (atanh -> mean -> tanh) for 
%         statistically correct averaging of correlation coefficients.
%       - Detects and flags non-unique maxima to ensure robustness.
%
%   3.  **Distribution Visualization:** 
%       - Generates histograms showing the distribution of optimal parameters
%         across subjects.
%       - Includes stacked bar charts to visualize sensor-specific trends 
%         (Ear-EEG vs. EEG vs. MEG).
%
%   4.  **Parameter Space Mapping:** 
%       - Creates detailed 2D heatmaps (or correlograms) for individual 
%         subjects and the Grand Average.
%       - Visualizes the full parameter space (Lower/Upper Frequency vs. 
%         Lower/Upper Time) to reveal decoding performance landscapes.
%
%   Inputs:
%   settings_decoding.m (script): Returns 'settings' struct with paths.
%   monotonicity.mat (file):      Main derivatives file containing metric scores.
%
%   Outputs:
%   -   Interactive Figure 1: Distribution of optimal parameters (Histograms).
%   -   Interactive Figure 2: Sensor-split distribution (Stacked Bars).
%   -   Figures 3-N: Subject-specific and GAVG parameter space heatmaps.
%
%   Usage:
%   Configure 'monotonicity_metric', 'modality', and 'conditions2plot' in
%   the "Visualize Histograms" section. Run section-by-section or entirely.
%--------------------------------------------------------------------------
close all;
clearvars;
clc;

%% Import main settings 
%--------------------------------------------------------------------------
settings_decoding

% For grandaverage spearman monotonicity
use_fisher_transform = true; % Set to false to use the simple mean

% Add Required Toolboxes to MATLAB Path 
% fprintf('Adding toolboxes to path...\n');
% addpath(fullfile(settings.path2project, 'analysis', 'helper_functions'));

%% Import and extract data
%--------------------------------------------------------------------------

fname = sprintf(settings.fnames.monotonicity);
data  = importdata(fullfile(settings.path2derivatives,'monotonicity',fname));  

% Conditions
subjects           = data.subjects;
n_subj             = length(subjects);
conditions_numeric = data.conditions;
n_cond             = length(conditions_numeric);
sensors            = data.sensors;
n_sens             = length(sensors);

% Rename conditions
conditions = cell(1,n_cond);
for con_idx = 1:n_cond
    switch con_idx
        case {1,2}
            conditions{con_idx} = sprintf('ses-0%d', con_idx);
        case 3
            conditions{con_idx} = 'ses-pooled';
    end
end

% Parameters - Frequencies
freq_settings        = data.freq_settings;
fixed_bpfreq         = freq_settings.fixed_bpfreq;
f_lower              = freq_settings.f_lower;
f_upper              = freq_settings.f_upper;
freqband_pairs       = freq_settings.freqband_pairs;
total_freqband_pairs = freq_settings.total_freqband_pairs;

n_freq_pairs       = size(freqband_pairs,1);
n_freq_pairs_total = size(total_freqband_pairs,1);
n_freqs_lower      = length(f_lower);
n_freqs_upper      = length(f_upper);

% Parameters - Integration Windows
intgrwin_settings    = data.intgrwin_settings;
fixed_intrgwin       = intgrwin_settings.fixed_intgrwin;
t_lower              = intgrwin_settings.t_lower;
t_upper              = intgrwin_settings.t_upper;
intgrwin_pairs       = intgrwin_settings.integrationwindow_pairs;
total_intgrwin_pairs = intgrwin_settings.total_integrationwindow_pairs;

n_intgrwin_pairs       = size(intgrwin_pairs,1);
n_intgrwin_pairs_total = size(total_intgrwin_pairs,1);
n_intgrwin_lower       = length(t_lower);
n_intgrwin_upper       = length(t_upper);

% Monotonicity Metric
monotonicity_metric_label = {'Neighboring','Spearman','Lesenfants','Weighted Spearman'};
monotonicity_all          = cell(1,4); % all subjects
monotonicity_gavg         = cell(1,4); % avgs across subjects
monotonicity_all{1}       = 100*data.monotonicity_neighboring_all; % subject x conditions x sensors x frequency x integration windows
monotonicity_all{2}       = data.monotonicity_spearman_all;
monotonicity_all{3}       = 100*data.monotonicity_lesenfants_all;
monotonicity_all{4}       = data.monotonicity_weighted_spearman_all;
monotonicity_gavg{1}      = 100*data.monotonicity_neighboring_gavg; % conditions x sensors x frequency x integration windows

if use_fisher_transform
    monotonicity_gavg{2} = data.monotonicity_spearman_gavg_transformed;
else
    monotonicity_gavg{2} = data.monotonicity_spearman_gavg;
end

monotonicity_gavg{3}      = 100*data.monotonicity_lesenfants_gavg;
monotonicity_gavg{4}      = data.monotonicity_weighted_spearman_gavg; 
clear data freq_settings intgrwin_settings conditions_numeric

% Remap sensor labels based on selection
%---------------------------------------
% Initialize output array
sensor_labels = cell(1,n_sens);

for i = 1:n_sens
    switch sensors{i}
        case 'meg'
            sensor_labels{i} = 'MEG';
        case 'eeg'
            sensor_labels{i} = 'EEG';
        case 'ear_eeg'
            sensor_labels{i} = 'ear-EEG';
        otherwise
            % Fallback for unknown sensors (e.g., make it just uppercase)
            sensor_labels{i} = upper(strrep(sensors{i}, '_', '-'));
    end
end

fprintf('All data loaded.\n')

%% Additional processing
%--------------------------------------------------------------------------
% Normalize weighted Spearman correlation for each sensor separately cause
% values have been scaled with correlation magnitudes which differ between
% sensors
metr_idx = find(ismember(monotonicity_metric_label,'Weighted Spearman'));

for sens_idx = 1:n_sens

    % Subjects
    %---------
    sens_data                                    = monotonicity_all{metr_idx}(:,:,sens_idx,:,:);
    scaling                                      = max(abs(sens_data),[],"all");
    monotonicity_all{metr_idx}(:,:,sens_idx,:,:) = sens_data/scaling;

    if scaling < eps
        warning('Subject Data: Scaling factor close to 0 for Sensor %d (max val: %g). Skipping normalization.', sens_idx, scaling);
    end

    % Gavg
    %-----
    sens_data                                   = monotonicity_gavg{metr_idx}(:,sens_idx,:,:);
    scaling                                      = max(abs(sens_data),[],"all");
    monotonicity_gavg{metr_idx}(:,sens_idx,:,:) = sens_data/scaling;

    if scaling < eps
        warning('Gavg Data: Scaling factor close to 0 for Sensor %d (max val: %g). Skipping normalization.', sens_idx, scaling);
    end

end
fprintf('%s data have been scaled.\n','Weighted Spearman')

% Generate labels for plotting
freq_labels     = compose("%.1f-%.1f Hz",freqband_pairs);
intgrwin_labels = compose("%.0f-%.0f ms",intgrwin_pairs);

%% Compute optimal frequency band and integration window
%--------------------------------------------------------------------------
metric_scores                                 = struct();
% Gavg
metric_scores.gavg.global_optimum             = nan(4, n_cond, n_sens, 2);
metric_scores.gavg.slice_freq_optimum         = nan(4, n_cond, n_sens);
metric_scores.gavg.slice_intgrwin_optimum     = nan(4, n_cond, n_sens);
% Subjects
metric_scores.subjects.global_optimum         = nan(4, n_subj, n_cond, n_sens, 2);
metric_scores.subjects.slice_freq_optimum     = nan(4, n_subj, n_cond, n_sens);
metric_scores.subjects.slice_intgrwin_optimum = nan(4, n_subj, n_cond, n_sens);

for metr_idx = 1:4
    metric = monotonicity_metric_label{metr_idx};

    % Check if we need Fisher Transform for this metric
    do_fisher = use_fisher_transform && strcmp(metric, 'Spearman');

    for con_idx = 1:n_cond
        condition = conditions{con_idx};

        for sens_idx = 1:n_sens
            sensor = sensor_labels{sens_idx};

            % Combine loops: 1 to n_subj are subjects, n_subj+1 is GAVG
            for sub_idx = 1:n_subj + 1 

                % Setup Data Source and ID
                is_subject = sub_idx <= n_subj;

                if is_subject
                    metric_data = squeeze(monotonicity_all{metr_idx}(sub_idx, con_idx, sens_idx, :, :));
                    id_label    = subjects{sub_idx};
                else
                    metric_data = squeeze(monotonicity_gavg{metr_idx}(con_idx, sens_idx, :, :));
                    id_label    = 'gavg';
                end

                % Optimum across frequency bands and integration windows
                %----------------------------------------------------------
                [row_idx, col_idx, ~] = get_unique_max(metric_data, metric, id_label, condition, sensor);
    
                % Store row and columns indices 
                if is_subject
                    metric_scores.subjects.global_optimum(metr_idx, sub_idx, con_idx, sens_idx, 1:2) = [row_idx,col_idx];
                else
                    metric_scores.gavg.global_optimum(metr_idx, con_idx, sens_idx, 1:2) = [row_idx,col_idx];
                end
    
                % Slices
                %--------------------------------------------------------------
                % Best frequency band across all integration windows
                if do_fisher
                    % Handle edge case: atanh(1) = Inf. Realmax prevents Inf.
                    d_safe          = min(max(metric_data, -1 + eps), 1 - eps); 
                    metric_data_avg = tanh(mean(atanh(d_safe), 2, "omitnan"));
                else
                    metric_data_avg = mean(metric_data,2,"omitnan");
                end
                [freq_idx, ~, ~] = get_unique_max(metric_data_avg(:), metric, id_label, condition, sensor);
    
                % Best Integration Window across all integration windows
                if do_fisher
                    d_safe          = min(max(metric_data, -1 + eps), 1 - eps);
                    metric_data_avg = tanh(mean(atanh(d_safe), 1, "omitnan"));
                else
                    metric_data_avg = mean(metric_data,1,"omitnan");
                end
                [time_idx, ~, ~] = get_unique_max(metric_data_avg(:), metric, id_label, condition, sensor);

                if is_subject
                    metric_scores.subjects.slice_freq_optimum(metr_idx, sub_idx, con_idx, sens_idx) = freq_idx;
                    metric_scores.subjects.slice_intgrwin_optimum(metr_idx, sub_idx, con_idx, sens_idx) = time_idx;
                else
                    metric_scores.gavg.slice_freq_optimum(metr_idx, con_idx, sens_idx) = freq_idx;
                    metric_scores.gavg.slice_intgrwin_optimum(metr_idx, con_idx, sens_idx) = time_idx;
                end

            end % Loop over subjects
        end % Loop over conditions
    end % Loop over sensors
end % Loop over metrics

%% Visualize Histograms
%--------------------------------------------------------------------------

% Choose metric
%--------------
% monotonicity_metric = 'Spearman';
% monotonicity_metric = 'Neighboring';
% monotonicity_metric = 'Lesenfants';
monotonicity_metric = 'Weighted Spearman';
metric_idx          = find(ismember(monotonicity_metric_label, monotonicity_metric));

% Choose Subject-Specific or Gavg
%--------------------------------
modality = 'subjects';
% modality = 'gavg';

% Choose condition
%-----------------
conditions2plot = {'ses-pooled'};
% conditions2plot = {'ses-01','ses-02'};
% conditions2plot = {'ses-01','ses-02','ses-pooled'};

% 1.) General Plot - All sensors combined
%--------------------------------------------------------------------------

con_idx = find(ismember(conditions,conditions2plot));
switch modality
    case 'subjects'
        global_optimum_freq     = metric_scores.subjects.global_optimum(metric_idx,:,con_idx,:,1);
        global_optimum_intgrwin = metric_scores.subjects.global_optimum(metric_idx,:,con_idx,:,2);
        slice_freq_optimum      = metric_scores.subjects.slice_freq_optimum(metric_idx,:,con_idx,:);
        slice_intgrwin_optimum  = metric_scores.subjects.slice_intgrwin_optimum(metric_idx,:,con_idx,:);
    case 'gavg'
        global_optimum_freq     = metric_scores.gavg.global_optimum(metric_idx,con_idx,:,1);
        global_optimum_intgrwin = metric_scores.gavg.global_optimum(metric_idx,con_idx,:,2);
        slice_freq_optimum      = metric_scores.gavg.slice_freq_optimum(metric_idx,con_idx,:);
        slice_intgrwin_optimum  = metric_scores.gavg.slice_intgrwin_optimum(metric_idx,con_idx,:);
end

% Create Categorical Arrays
%--------------------------
C_glob_freq  = categorical(global_optimum_freq(:), 1:n_freq_pairs_total, freq_labels);
C_glob_time  = categorical(global_optimum_intgrwin(:), 1:n_intgrwin_pairs_total, intgrwin_labels);
C_slice_freq = categorical(slice_freq_optimum(:), 1:n_freq_pairs_total, freq_labels);
C_slice_time = categorical(slice_intgrwin_optimum(:), 1:n_intgrwin_pairs_total, intgrwin_labels);

% Calculate Sample Counts (Valid / Total)
%---------------------------------------- 
% Valid: Count elements that are NOT undefined (i.e., exclude NaNs)
n_glob_freq_valid  = sum(~isundefined(C_glob_freq(:)));
n_glob_time_valid  = sum(~isundefined(C_glob_time(:)));
n_slice_freq_valid = sum(~isundefined(C_slice_freq(:)));
n_slice_time_valid = sum(~isundefined(C_slice_time(:)));

% Total: Count all elements (including NaNs/undefined)
n_glob_freq_total  = numel(C_glob_freq);
n_glob_time_total  = numel(C_glob_time);
n_slice_freq_total = numel(C_slice_freq);
n_slice_time_total = numel(C_slice_time);

% Plot 1: Global Frequency Distribution 
%--------------------------------------------------------------------------
cats_list   = {C_glob_freq, C_glob_time, C_slice_freq, C_slice_time};
valid_list  = [n_glob_freq_valid, n_glob_time_valid, n_slice_freq_valid, n_slice_time_valid];
total_list  = [n_glob_freq_total, n_glob_time_total, n_slice_freq_total, n_slice_time_total];
titles_list = {'Global Optimum: Frequency Bands', 'Global Optimum: Integration Windows', 'Slice Optimum: Frequency Bands', 'Slice Optimum: Integration Windows'};
colors_list = {[0 0.4470 0.7410], [0.8500 0.3250 0.0980], [0.4660 0.6740 0.1880], [0.4940 0.1840 0.5560]};

figure('name', sprintf('Optimization Results Distribution (Monotonicity Metric: %s, %s)', monotonicity_metric, modality), 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
sgtitle(sprintf('Optimization Results Distribution (Monotonicity Metric: %s, %s)', monotonicity_metric, modality), 'FontWeight', 'bold'); 

% Initialize variables to track axes and max height
all_axes     = gobjects(1, 4);
global_max_y = 0;

for i = 1:4
    all_axes(i) = nexttile; % Store axis handle
    h           = histogram(cats_list{i});
    h.FaceColor = colors_list{i};
    
    title(sprintf('%s (N=%d/%d)', titles_list{i}, valid_list(i), total_list(i)));
    ylabel('Count');
    grid on;
    xtickangle(45);
    
    % Update global maximum height based on this histogram's bin counts
    if ~isempty(h.Values)
        global_max_y = max(global_max_y, max(h.Values));
    end
end

% Apply common Y-scaling to all subplots
if global_max_y > 0
    upper_limit = global_max_y * 1.1; 
    set(all_axes, 'YLim', [0, upper_limit]);
end

% 2.) Specifc Plot - Split between sensors
%--------------------------------------------------------------------------

% Define Colors [Ear-MEG (Yellow), EEG (Blue), MEG (Red)]
stack_colors = [
    0.9290 0.6940 0.1250; 
    0.0000 0.4470 0.7410; 
    0.8500 0.3250 0.0980  
];

% Define Plot Configurations
%---------------------------
% Define a struct array to handle the 4 different plots dynamically
% 1: Global Freq, 2: Global Time, 3: Slice Freq, 4: Slice Time
plot_configs = struct();

% Config 1: Global Frequency 
plot_configs(1).title  = 'Global Optimum: Frequency Bands';
plot_configs(1).data   = global_optimum_freq; 
plot_configs(1).labels = freq_labels;

% Config 2: Global Time 
plot_configs(2).title  = 'Global Optimum: Integration Windows';
plot_configs(2).data   = global_optimum_intgrwin;
plot_configs(2).labels = intgrwin_labels;

% Config 3: Slice Frequency
plot_configs(3).title  = 'Slice Optimum: Frequency Bands';
plot_configs(3).data   = slice_freq_optimum;
plot_configs(3).labels = freq_labels;

% Config 4: Slice Time 
plot_configs(4).title  = 'Slice Optimum: Integration Windows';
plot_configs(4).data   = slice_intgrwin_optimum;
plot_configs(4).labels = intgrwin_labels;

% Visualization Loop
%-------------------
figure('name', sprintf('Optimization Results Distribution (Monotonicity Metric: %s, %s)', monotonicity_metric, modality), 'Color', 'w');
tiledlayout(2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
sgtitle(sprintf('Optimization Results Distribution (Monotonicity Metric: %s, %s)', monotonicity_metric, modality), 'FontWeight', 'bold'); 

% Initialize variables for common scaling
global_max_y = 0; 
all_axes     = gobjects(1, 4); 

% Loop over the 4 plots
for p = 1:4
    config   = plot_configs(p);
    raw_data = config.data;    
    labels   = config.labels;  
    
    % Calculate Sample Counts (N) 
    %----------------------------
    n_total = numel(raw_data);
    n_valid = sum(~isnan(raw_data(:)));
    
    % Step B: Build Stacked Counts Matrix 
    %------------------------------------
    % Rows = Categories (Labels), Cols = 3 (sensors)
    n_cats = length(labels);
    counts = zeros(n_cats, n_sens);

    % SAFE RESHAPE: Force data into (Samples x Sensors)
    % This protects against squeeze removing dims if n_cond=1 or n_subj=1
    % We assume the LAST dimension of raw_data is always sensors (n_sens)
    reshaped_data = reshape(raw_data, [], n_sens);
    
    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};

        % Get vector for this sensor
        sens_vals = reshaped_data(:, sens_idx);

        % Remove NaNs for histcounts
        sens_vals = sens_vals(~isnan(sens_vals));
        
        % FAST COUNTING: Use histcounts with bin edges
        % bin edges: 0.5, 1.5, 2.5 ... n_cats+0.5
        edges = 0.5 : 1 : (n_cats + 0.5);
        counts(:, sens_idx) = histcounts(sens_vals, edges);
    end
    
    % Track Max Height for Scaling 
    %-----------------------------
    current_bar_heights = sum(counts, 2);
    if ~isempty(current_bar_heights)
        global_max_y = max(global_max_y, max(current_bar_heights));
    end
    
    % Plot
    all_axes(p) = nexttile;
    
    % Create categorical for X-axis to ensure all labels appear (even empty ones)
    C_labels = categorical(labels, labels);
    
    b = bar(C_labels, counts, 'stacked');
    
    for k = 1:n_sens
        if k <= size(stack_colors, 1)
            b(k).FaceColor = stack_colors(k, :);
        end
    end
    
    title(sprintf('%s (N=%d/%d)', config.title, n_valid, n_total));
    ylabel('Count');
    xtickangle(45);
    grid on;

    % Legend on first plot only
    if p == 1
        % Sanitize legend labels
        legend(sensor_labels, 'Location', 'northeast');
    end
end

% Apply Common Scaling
if global_max_y > 0
    set(all_axes, 'YLim', [0, global_max_y + 1]);
end

%% Visualize Monotonicity Metric for each subject - Fixed Integration Window, all Frequencies
%--------------------------------------------------------------------------

% Select Fixed Integration Window
%--------------------------------
fixed_intrgwin2plot = [0,400];
intgrwin_idx        = find(ismember(total_intgrwin_pairs,fixed_intrgwin2plot,'rows'));

% Choose your style here: 'imagesc' or 'circles'
%-----------------------------------------------
% plot_style = 'circles'; 
plot_style = 'imagesc'; 

% Select Monotonicity Metric
%---------------------------
% monotonicity_metric = 'Spearman';
% monotonicity_metric = 'Neighboring';
% monotonicity_metric = 'Lesenfants';
monotonicity_metric = 'Weighted Spearman';

metric_idx = find(ismember(monotonicity_metric_label, monotonicity_metric));

% Define limits 
switch monotonicity_metric
    case 'Spearman'
        ylimits      = [-1,1];
        metric_label = 'Spearman Correlation Coefficient';
        my_colormap  = bluewhitered(256);
        % my_colormap = jet(256);
    case 'Weighted Spearman'
        ylimits      = [-1,1];
        metric_label = 'Weighted Spearman Correlation Coefficient';
        my_colormap  = bluewhitered(256);
        % my_colormap = jet(256);
    case {'Neighboring','Lesenfants'}
        ylimits      = [0,100];
        metric_label = 'Monotonicty Metric / %';
        my_colormap  = jet(256);
end

for sub_idx = 1:n_subj % Loop over subjects
    
    subject = subjects{sub_idx};
    figure('color','white','name',sprintf("%s: Monotonicity Metric (%s) across bandpass frequencies (fixed Intgr. Win. %d-%d ms)", subject, monotonicity_metric,fixed_intrgwin2plot(1),fixed_intrgwin2plot(2)),'WindowState', 'maximized');
    tl = tiledlayout(n_sens, n_cond, 'TileSpacing', 'compact', 'Padding', 'compact');
    % Pre-allocate ax_handles array
    ax_handles  = gobjects(n_sens, n_cond);

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};
    
        for con_idx = 1:n_cond
            condition = conditions{con_idx};
            ax = nexttile;
            ax_handles(sens_idx, con_idx) = ax; % Capture axes handle

            % Data Preparation: Transform vector into matrix with f_lower x f_upper
            %----------------------------------------------------------------------
            data_vec     = squeeze(monotonicity_all{metric_idx}(sub_idx,con_idx,sens_idx,:,intgrwin_idx)); 
            [data_2d, T] = compute_2Dmatrix(data_vec, freqband_pairs, total_freqband_pairs);

            % Single call to the plotting function 
            %-------------------------------------
            % Choose your style here: 'imagesc' or 'circles'
            plot_2Dmatrix(ax, data_2d, ylimits, my_colormap, plot_style);
 
            % Layout-Specific Labels 
            %-----------------------
            xticks(1:n_freqs_lower); 
            yticks(1:n_freqs_upper);
            xticklabels(f_lower);
            yticklabels(f_upper);

            set(gca, 'YDir', 'normal');
            colormap(ax, my_colormap);
            axis square; % Keep the aspect ratio square
           
            if con_idx == 1
                ylabel('Upper bounds / Hz')
            end
            if sens_idx == n_sens
                xlabel('Lower bounds / Hz');
            end

            % Add modified labels for conditions and sensors
            %-----------------------------------------------
            if con_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
                     'String', strrep(sensor,'_','-'), ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'none', ...
                     'FontSize',15);
            end
    
            if sens_idx == n_sens
                text('Units', 'normalized', ...
                     'Position', [0.5, -0.25], ...
                     'String', condition, ...
                     'HorizontalAlignment', 'center', ...
                     'FontWeight', 'bold', ...
                     'FontSize',15);
            end

        end % Loop over sensors
    end % Loop over conditions

    % Colorbar logic
    %---------------
    set(ax_handles, 'CLim', ylimits);
    
    % Get position of the top-right subplot
    ax_target_pos = get(ax_handles(1, n_cond), 'Position');
    % Create the new axes for the colorbar
    cb_ax = axes('Position', [ax_target_pos(1) + ax_target_pos(3) + 0.01, ...
                              ax_target_pos(2), 0.02, ax_target_pos(4)]);
    % Apply your custom colormap to the colorbar's axes 
    colormap(cb_ax, my_colormap);
     % Create the colorbar and set its properties
    cb = colorbar(cb_ax);
    clim(cb_ax, ylimits); 
    axis(cb_ax, 'off');
    
    cb.Label.String   = metric_label;
    cb.Label.FontSize = 10;

    sgtitle(sprintf("%s: Monotonicity Metric (%s) across bandpass frequencies (fixed Intgr. Win. %d-%d ms)", subject, monotonicity_metric,fixed_intrgwin2plot(1),fixed_intrgwin2plot(2)), 'FontWeight', 'normal'); 

end % Loop over subjects   

%% Visualize Monotonicity Metric for each subject - Fixed Frequency, all Integration Windows
%--------------------------------------------------------------------------

% Select Fixed Bandpass Frequency Window
%---------------------------------------
fixed_bpfreq2plot = [0.5,4];
freq_idx          = find(ismember(total_freqband_pairs,fixed_bpfreq2plot,'rows'));

% Choose your style here: 'imagesc' or 'circles'
%-----------------------------------------------
% plot_style = 'circles'; 
plot_style = 'imagesc'; 

% Select Monotonicity Metric
%---------------------------
% monotonicity_metric = 'Spearman';
% monotonicity_metric = 'Neighboring'; 
% monotonicity_metric = 'Lesenfants';
monotonicity_metric = 'Weighted Spearman';

metric_idx = find(ismember(monotonicity_metric_label, monotonicity_metric));

% Define limits 
switch monotonicity_metric
    case 'Spearman'
        ylimits      = [-1,1];
        metric_label = 'Spearman Correlation Coefficient';
        my_colormap  = bluewhitered(256);
        % my_colormap = jet(256);
    case 'Weighted Spearman'
        ylimits      = [-1,1];
        metric_label = 'Weighted Spearman Correlation Coefficient';
        my_colormap  = bluewhitered(256);
        % my_colormap = jet(256);
    case {'Neighboring', 'Lesenfants'}
        ylimits      = [0,100];
        metric_label = 'Monotonicty Metric / %';
        my_colormap  = jet(256);
end

for sub_idx = 1:n_subj % Loop over subjects
    
    subject = subjects{sub_idx};
    figure('color','white','name',sprintf("%s: Monotonicity Metric (%s) across Integration Windows (fixed Bp. Freq. %.1f-%.1f Hz)", subject, monotonicity_metric,fixed_bpfreq2plot(1),fixed_bpfreq2plot(2)),'WindowState', 'maximized');
    tl = tiledlayout(n_sens, n_cond, 'TileSpacing', 'compact', 'Padding', 'compact');
    % Pre-allocate ax_handles array
    ax_handles  = gobjects(n_sens, n_cond);

    for sens_idx = 1:n_sens
        sensor = sensor_labels{sens_idx};
    
        for con_idx = 1:n_cond
            condition = conditions{con_idx};
            ax = nexttile;
            ax_handles(sens_idx, con_idx) = ax; % Capture axes handle

            % Data Preparation: Transform vector into matrix with t_lower x t_upper
            %----------------------------------------------------------------------
            data_vec     = squeeze(monotonicity_all{metric_idx}(sub_idx,con_idx,sens_idx,freq_idx,:)); 
            [data_2d, T] = compute_2Dmatrix(data_vec, intgrwin_pairs, total_intgrwin_pairs);

            % Single call to the plotting function 
            %-------------------------------------
            % Choose your style here: 'imagesc' or 'circles'
            plot_2Dmatrix(ax, data_2d, ylimits, my_colormap, plot_style);
 
            % Layout-Specific Labels 
            %-----------------------
            xticks(1:n_intgrwin_lower); 
            yticks(1:n_intgrwin_upper);
            xticklabels(t_lower);
            yticklabels(t_upper);

            set(gca, 'YDir', 'normal');
            colormap(ax, my_colormap);
            axis square; % Keep the aspect ratio square
           
            if con_idx == 1
                ylabel('Upper bounds / ms')
            end
            if sens_idx == n_sens
                xlabel('Lower bounds / ms');
            end

            % Add modified labels for conditions and sensors
            %-----------------------------------------------
            if con_idx == 1
                text('Units', 'normalized', ...
                     'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
                     'String', strrep(sensor,'_','-'), ...
                     'Rotation', 90, ...
                     'HorizontalAlignment', 'center', ...
                     'VerticalAlignment', 'bottom', ...
                     'FontWeight', 'bold', ...
                     'Interpreter', 'none', ...
                     'FontSize',15);
            end
    
            if sens_idx == n_sens
                text('Units', 'normalized', ...
                     'Position', [0.5, -0.25], ...
                     'String', condition, ...
                     'HorizontalAlignment', 'center', ...
                     'FontWeight', 'bold', ...
                     'FontSize',15);
            end

        end % Loop over sensors
    end % Loop over conditions

    % Colorbar logic
    %---------------
    set(ax_handles, 'CLim', ylimits);
 
    % Get position of the top-right subplot
    ax_target_pos = get(ax_handles(1, n_cond), 'Position');
    % Create the new axes for the colorbar
    cb_ax = axes('Position', [ax_target_pos(1) + ax_target_pos(3) + 0.01, ...
                              ax_target_pos(2), 0.02, ax_target_pos(4)]);
    % Apply your custom colormap to the colorbar's axes 
    colormap(cb_ax, my_colormap);
     % Create the colorbar and set its properties
    cb = colorbar(cb_ax);
    clim(cb_ax, ylimits); 
    axis(cb_ax, 'off');
    
    cb.Label.String   = metric_label;
    cb.Label.FontSize = 10;

    sgtitle(sprintf("%s: Monotonicity Metric (%s) across Integration Windows (fixed Bp. Freq. %.1f-%.1f Hz)", subject, monotonicity_metric,fixed_bpfreq2plot(1),fixed_bpfreq2plot(2)), 'FontWeight', 'normal'); 

end % Loop over subjects   

%% Visualize Monotonicity Metric for Grand Average
%--------------------------------------------------------------------------

% Select Fixed Bandpass Frequency Window
%---------------------------------------
fixed_bpfreq2plot = [0.5,4];
freq_idx          = find(ismember(total_freqband_pairs,fixed_bpfreq2plot,'rows'));

% Select Fixed Integration Window
%--------------------------------
fixed_intrgwin2plot = [0,400];
intgrwin_idx        = find(ismember(total_intgrwin_pairs,fixed_intrgwin2plot,'rows'));

% Choose your style here: 'imagesc' or 'circles'
%-----------------------------------------------
% plot_style = 'circles'; 
plot_style = 'imagesc'; 

% Select Monotonicity Metric
%---------------------------
% monotonicity_metric = 'Spearman';
% monotonicity_metric = 'Neighboring';
% monotonicity_metric = 'Lesenfants';
monotonicity_metric = 'Weighted Spearman';

metric_idx = find(ismember(monotonicity_metric_label, monotonicity_metric));

% Define limits 
switch monotonicity_metric
    case 'Spearman'
        ylimits      = [-1,1];
        metric_label = 'Spearman Correlation Coefficient';
        % my_colormap  = bluewhitered(256);
        my_colormap  = turbo(256);
    case 'Weighted Spearman'
        ylimits = [-1,1];
        metric_label = 'Weighted Spearman Correlation Coefficient';
        % my_colormap  = bluewhitered(256);
        my_colormap  = turbo(256);
        % my_colormap  = cool(256);
    case {'Neighboring','Lesenfants'}
        ylimits      = [0,100];
        metric_label = 'Monotonicty Metric / %';
        my_colormap  = jet(256);
end

% (1) Fixed Integration Window, all Frequencies
%--------------------------------------------------------------------------

figure('color','white','name',sprintf("Gavg: Monotonicity Metric (%s) across bandpass frequencies (fixed Intgr. Win. %d-%d ms)", monotonicity_metric,fixed_intrgwin2plot(1),fixed_intrgwin2plot(2)),'WindowState', 'maximized');
tl = tiledlayout(n_sens, n_cond, 'TileSpacing', 'compact', 'Padding', 'compact');
% Pre-allocate ax_handles array
ax_handles  = gobjects(n_sens, n_cond);

for sens_idx = 1:n_sens
    sensor = sensor_labels{sens_idx};

    for con_idx = 1:n_cond
        condition = conditions{con_idx};
        ax = nexttile;
        ax_handles(sens_idx, con_idx) = ax; % Capture axes handle

        % Data Preparation: Transform vector into matrix with f_lower x f_upper
        %----------------------------------------------------------------------
        data_vec     = squeeze(monotonicity_gavg{metric_idx}(con_idx,sens_idx,:,intgrwin_idx)); 
        [data_2d, T] = compute_2Dmatrix(data_vec, freqband_pairs, total_freqband_pairs);

        % Single call to the plotting function 
        %-------------------------------------
        % Choose your style here: 'imagesc' or 'circles'
        plot_2Dmatrix(ax, data_2d, ylimits, my_colormap, plot_style);

        % Layout-Specific Labels 
        %-----------------------
        xticks(1:n_freqs_lower); 
        yticks(1:n_freqs_upper);
        xticklabels(f_lower);
        yticklabels(f_upper);

        set(gca, 'YDir', 'normal');
        colormap(ax, my_colormap);
        axis square; % Keep the aspect ratio square
       
        if con_idx == 1
            ylabel('Upper bounds / Hz')
        end
        if sens_idx == n_sens
            xlabel('Lower bounds / Hz');
        end

        % Add modified labels for conditions and sensors
        %-----------------------------------------------
        if con_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
                 'String', strrep(sensor,'_','-'), ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize',15);
        end

        if sens_idx == n_sens
            text('Units', 'normalized', ...
                 'Position', [0.5, -0.25], ...
                 'String', condition, ...
                 'HorizontalAlignment', 'center', ...
                 'FontWeight', 'bold', ...
                 'FontSize',15);
        end

    end % Loop over sensors
end % Loop over conditions

% Colorbar logic
%---------------
set(ax_handles, 'CLim', ylimits);

% Get position of the top-right subplot
ax_target_pos = get(ax_handles(1, n_cond), 'Position');
% Create the new axes for the colorbar
cb_ax = axes('Position', [ax_target_pos(1) + ax_target_pos(3) + 0.01, ...
                          ax_target_pos(2), 0.02, ax_target_pos(4)]);
% Apply your custom colormap to the colorbar's axes 
colormap(cb_ax, my_colormap);
 % Create the colorbar and set its properties
cb = colorbar(cb_ax);
clim(cb_ax, ylimits); 
axis(cb_ax, 'off');

cb.Label.String   = metric_label;
cb.Label.FontSize = 10;

sgtitle(sprintf("Gavg: Monotonicity Metric (%s) across bandpass frequencies (fixed Intgr. Win. %d-%d ms)", monotonicity_metric,fixed_intrgwin2plot(1),fixed_intrgwin2plot(2)), 'FontWeight', 'normal'); 

% (2) Fixed Frequency, all Integration Windows
%--------------------------------------------------------------------------

figure('color','white','name',sprintf("Gavg: Monotonicity Metric (%s) across Integration Windows (fixed Bp. Freq. %.1f-%.1f Hz)", monotonicity_metric,fixed_bpfreq2plot(1),fixed_bpfreq2plot(2)),'WindowState', 'maximized');
tl = tiledlayout(n_sens, n_cond, 'TileSpacing', 'compact', 'Padding', 'compact');
% Pre-allocate ax_handles array
ax_handles  = gobjects(n_sens, n_cond);

for sens_idx = 1:n_sens
    sensor = sensor_labels{sens_idx};

    for con_idx = 1:n_cond
        condition = conditions{con_idx};
        ax = nexttile;
        ax_handles(sens_idx, con_idx) = ax; % Capture axes handle

        % Data Preparation: Transform vector into matrix with t_lower x t_upper
        %----------------------------------------------------------------------
        data_vec     = squeeze(monotonicity_gavg{metric_idx}(con_idx,sens_idx,freq_idx,:));
        [data_2d, T] = compute_2Dmatrix(data_vec, intgrwin_pairs, total_intgrwin_pairs);

        % Single call to the plotting function 
        %-------------------------------------
        % Choose your style here: 'imagesc' or 'circles'
        plot_2Dmatrix(ax, data_2d, ylimits, my_colormap, plot_style);

        % Layout-Specific Labels 
        %-----------------------
        xticks(1:n_intgrwin_lower); 
        yticks(1:n_intgrwin_upper);
        xticklabels(t_lower);
        yticklabels(t_upper);

        set(gca, 'YDir', 'normal');
        colormap(ax, my_colormap);
        axis square; % Keep the aspect ratio square
       
        if con_idx == 1
            ylabel('Upper bounds / ms')
        end
        if sens_idx == n_sens
            xlabel('Lower bounds / ms');
        end

        % Add modified labels for conditions and sensors
        %-----------------------------------------------
        if con_idx == 1
            text('Units', 'normalized', ...
                 'Position', [-0.3, 0.5], ... % X, Y position relative to the axes
                 'String', strrep(sensor,'_','-'), ...
                 'Rotation', 90, ...
                 'HorizontalAlignment', 'center', ...
                 'VerticalAlignment', 'bottom', ...
                 'FontWeight', 'bold', ...
                 'Interpreter', 'none', ...
                 'FontSize',15);
        end

        if sens_idx == n_sens
            text('Units', 'normalized', ...
                 'Position', [0.5, -0.25], ...
                 'String', condition, ...
                 'HorizontalAlignment', 'center', ...
                 'FontWeight', 'bold', ...
                 'FontSize',15);
        end

    end % Loop over sensors
end % Loop over conditions

% Colorbar logic
%---------------
set(ax_handles, 'CLim', ylimits);

% Get position of the top-right subplot
ax_target_pos = get(ax_handles(1, n_cond), 'Position');
% Create the new axes for the colorbar
cb_ax = axes('Position', [ax_target_pos(1) + ax_target_pos(3) + 0.01, ...
                          ax_target_pos(2), 0.02, ax_target_pos(4)]);
% Apply your custom colormap to the colorbar's axes 
colormap(cb_ax, my_colormap);
 % Create the colorbar and set its properties
cb = colorbar(cb_ax);
clim(cb_ax, ylimits); 
axis(cb_ax, 'off');

cb.Label.String   = metric_label;
cb.Label.FontSize = 10;

sgtitle(sprintf("Gavg: Monotonicity Metric (%s) across Integration Windows (fixed Bp. Freq. %.1f-%.1f Hz)", monotonicity_metric,fixed_bpfreq2plot(1),fixed_bpfreq2plot(2)), 'FontWeight', 'normal'); 

%% Additional Functions
%--------------------------------------------------------------------------

function plot_2Dmatrix(ax, data_2d, clrLim, my_colormap, plot_style, diamLim)
%--------------------------------------------------------------------------
% Till Habersetzer, 02.10.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%   Description:
%   A flexible helper function for visualizing 2D matrix data on a given
%   set of axes. It supports two distinct plotting styles, making it suitable
%   for standard heatmaps or more detailed correlograms where both marker
%   size and color convey information.
%
%   Key Steps:
%   1.  **Select Style:** Uses a switch statement to choose between the
%       'imagesc' and 'circles' plotting routines based on the plot_style input.
%   2.  **'imagesc' Style:** Renders the data as a grid of colored squares with
%       overlaid grid lines for clarity. NaN values are made transparent.
%   3.  **'circles' Style:** Renders each data point as a circle. The circle's
%       **color** is mapped to the data value, and its **size** is mapped to the
%       data's absolute value. Only non-NaN values are plotted.
%
%   Syntax:
%   plot_2Dmatrix(ax, data_2d, clrLim, my_colormap, plot_style, diamLim)
%
%   Inputs:
%   ax (axes handle):       Handle to the axes where the plot will be drawn.
%   data_2d (matrix):       The M-by-N matrix of data to visualize.
%   clrLim (1x2 vector):    Vector with the color limits (e.g., [-1, 1]).
%   my_colormap (matrix):   The N-by-3 colormap matrix to use.
%   plot_style (string):    Style to use: 'imagesc' or 'circles'.
%   diamLim (1x2 vector):   (Optional) Min/max circle diameter for the
%                           'circles' style, where 1 fills the cell.
%
%   Outputs:
%   (None directly, modifies the axes object provided in 'ax')
%   - The function draws either a gridded heatmap or a correlogram of
%     circles onto the axes specified by the 'ax' handle.
%--------------------------------------------------------------------------

% Set a default diameter limit if not provided
if nargin < 6 || isempty(diamLim)
    diamLim = [0.1, 1]; % ensure that data points with a value of zero are still visible on the plot.
end

% Select the plotting style 
%--------------------------
switch lower(plot_style)
    case 'imagesc'
        % Style 1: Imagesc with Grid Lines 
        %---------------------------------
        h           = imagesc(ax, data_2d, clrLim);
        h.AlphaData = ~isnan(data_2d);
        colormap(ax, my_colormap);
        
        [num_rows, num_cols] = size(data_2d);
        hold(ax, 'on');
        
        % Draw grid lines
        for col = 0.5:num_cols + 0.5
            plot(ax, [col col], [0.5 num_rows + 0.5], 'k', 'LineWidth', 0.5);
        end
        for row = 0.5:num_rows + 0.5
            plot(ax, [0.5 num_cols + 0.5], [row row], 'k', 'LineWidth', 0.5);
        end
        hold(ax, 'off');

    case 'circles'
        % Style 2: Manual Circle Plot (Correlogram) 
        %------------------------------------------
        [num_rows, num_cols] = size(data_2d);
        [xAll, yAll]         = meshgrid(1:num_cols, 1:num_rows);

        % Map data to color and size
        data_scaled = (data_2d - clrLim(1)) / range(clrLim);
        colIdx      = discretize(data_scaled, linspace(0, 1, size(my_colormap, 1))); % bin data for correct color
        
        abs_data_scaled = abs(data_2d) / max(abs(clrLim)); % Scale absolute data to [0,1] based on max limit to get diameter
        diamSize        = abs_data_scaled * range(diamLim) + diamLim(1);
        
        % Find valid (non-NaN) indices to plot
        valid_idx = find(~isnan(colIdx));
        
        %  Draw the circles using arrayfun
        hold(ax, 'on');
        theta = linspace(0, 2*pi, 50);
        arrayfun(@(i) fill(ax, diamSize(i)/2 * cos(theta) + xAll(i), ...
                               diamSize(i)/2 * sin(theta) + yAll(i), ...
                               my_colormap(colIdx(i),:), 'LineStyle', 'none'), ...
                               valid_idx);
        hold(ax, 'off');
        colormap(ax, my_colormap);
        
    otherwise
        error("Invalid plot_style. Choose 'imagesc' or 'circles'.");
end
end

function cmap = bluewhitered(n)
%--------------------------------------------------------------------------
% Till Habersetzer, 03.10.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de
%
%   Description:
%   Generates a custom N-by-3 diverging colormap matrix that transitions
%   from pure blue, through neutral white, to pure red. This type of
%   colormap is ideal for visualizing bipolar data where the sign and
%   magnitude relative to a zero center-point are important (e.g.,
%   correlation coefficients).
%
%   Key Steps:
%   1.  **Handle Input:** Sets a default number of colors (255) if the input
%       'n' is not provided.
%   2.  **Create Blue-to-White Gradient:** Generates the first half of the map,
%       interpolating linearly from pure blue [0 0 1] to white [1 1 1].
%   3.  **Create White-to-Red Gradient:** Generates the second half,
%       interpolating from white [1 1 1] to pure red [1 0 0].
%   4.  **Combine Gradients:** Concatenates the two halves, removing the
%       duplicate white entry at the junction to create a single, seamless,
%       and symmetrical colormap.
%
%   Syntax:
%   cmap = bluewhitered()
%   cmap = bluewhitered(N)
%
%   Inputs:
%   n (integer, optional):  The total number of colors desired in the final
%                           colormap. Default: 255.
%
%   Outputs:
%   cmap (N-by-3 matrix):   The resulting colormap, where each row is an
%                           RGB triplet with values ranging from 0 to 1.
%--------------------------------------------------------------------------

if nargin < 1
    n = 255; % Default number of colors
end

% Define the number of steps for each half
n_half = ceil(n / 2);

% First half: Gradient from blue [0 0 1] to white [1 1 1]
bottom_half = [linspace(0, 1, n_half)', linspace(0, 1, n_half)', ones(n_half, 1)];

% Second half: Gradient from white [1 1 1] to red [1 0 0]
top_half = [ones(n_half, 1), linspace(1, 0, n_half)', linspace(1, 0, n_half)'];

% Combine them, removing the duplicate white in the middle
cmap = [bottom_half(1:end-1, :); top_half];

end

%--------------------------------------------------------------------------

function [data_2d, T] = compute_2Dmatrix(data_vec, pairs_vec, pairs_vec_total)
%--------------------------------------------------------------------------
% Till Habersetzer, 01.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
% Syntax:
%   [data_2d, T] = compute_2Dmatrix(data_vec, pairs_vec, pairs_vec_total)
%
%   Description:
%   Takes data ('data_vec') from a *subset* of pairs ('pairs_vec') and
%   maps it onto a full grid defined by *all* possible pairs 
%   ('pairs_vec_total'). Uncomputed pairs in the full grid are filled 
%   with NaN, making the output suitable for plotting with 'imagesc'.
%
%   Inputs:
%   data_vec        - (N x 1) Vector of data values.
%   pairs_vec       - (N x 2) Matrix of [val1, val2] pairs corresponding to data_vec.
%   pairs_vec_total - (M x 2) Matrix of all possible [val1, val2] pairs (M >= N).
%
%   Outputs:
%   data_2d         - (P x Q) The full 2D matrix with NaNs.
%   T               - The intermediate unstacked table.
%--------------------------------------------------------------------------

% Get the (total) number of possible pairs
n_pairs_total = size(pairs_vec_total, 1);
n_pairs       = size(pairs_vec, 1);

% Initialize a new vector with NaNs for all possible pairs
data_vec_new = nan(n_pairs_total, 1);

% Loop over pairs
for p_idx = 1:n_pairs

    m_idx               = all(pairs_vec_total == pairs_vec(p_idx,:),2); % check for matched pairs
    data_vec_new(m_idx) = data_vec(p_idx);

end

% Create a table of all pairs and their corresponding data (or NaN)
T       = table(pairs_vec_total(:,1), pairs_vec_total(:,2), data_vec_new, 'VariableNames', {'LowerVal', 'UpperVal', 'Monotonicity'});
% Pivot the table:
% - 'UpperVal' will define the rows
% - 'LowerVal' will define the columns
% - 'Monotonicity' will fill the cells
T       = unstack(T, 'Monotonicity', 'LowerVal', 'GroupingVariables', 'UpperVal','VariableNamingRule', 'preserve');
data_2d = T{:, 2:end};    

end

%--------------------------------------------------------------------------

function [row_idx, col_idx, is_unique] = get_unique_max(data, metric, subject, condition, sensor)
%------------------------------------------------------------------------------------------------
% GET_UNIQUE_MAX Finds the maximum value in a matrix and checks for uniqueness.
%
% Description:
%   Finds the global maximum in the input data. If the maximum value occurs
%   more than once (e.g., a plateau or identical peaks), it flags the result
%   as non-unique and returns NaN indices to avoid ambiguous optimization results.
%
% Inputs:
%   data      - The input matrix (e.g., gavg_data).
%   metric    - (Optional) String label of the metric.
%   subject   - (Optional) String label of the subject.
%   condition - (Optional) String label of the condition.
%   sensor    - (Optional) String label of the sensor.
%
% Outputs:
%   row_idx   - Row index of max value (NaN if not unique).
%   col_idx   - Col index of max value (NaN if not unique).
%   is_unique - Boolean flag (true if unique, false otherwise).
%--------------------------------------------------------------------------

% Find the maximum value and its linear index (first occurrence)
[max_val, linear_index] = max(data(:));

% Check how many elements equal this maximum
% (Using exact equality. For floating point numbers, consider rounding 
% if precision issues arise, though standard double comparison usually works
% for identical computations)
num_maxima = sum(data(:) == max_val);

if num_maxima == 1
    % Unique Maximum Found
    is_unique = true;
    [row_idx, col_idx] = ind2sub(size(data), linear_index);
else
    % Multiple Identical Maxima Found
    is_unique = false;
    
    % Set to NaN to exclude non-unique results
    row_idx = NaN; 
    col_idx = NaN;
    
    % Construct warning message with available context info
    context_parts = {};
    
    % Check each optional argument
    if nargin >= 2 && ~isempty(metric),    context_parts{end+1} = metric;    end
    if nargin >= 3 && ~isempty(subject),   context_parts{end+1} = subject;   end
    if nargin >= 4 && ~isempty(condition), context_parts{end+1} = condition; end
    if nargin >= 5 && ~isempty(sensor),    context_parts{end+1} = sensor;    end
    
    if ~isempty(context_parts)
        % Join all present parts with a comma
        context_str = strjoin(context_parts, ', ');
        warning('%s: Non-unique maximum found (%d occurrences).', context_str, num_maxima);
    else
        warning('Non-unique maximum found (%d occurrences).', num_maxima);
    end
end

end
