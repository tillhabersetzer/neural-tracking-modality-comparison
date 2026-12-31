%--------------------------------------------------------------------------
% Till Habersetzer, 05.11.2025
% Communication Acoustics, CvO University Oldenburg
% till.habersetzer@uol.de 
%
%
%--------------------------------------------------------------------------
close all
clearvars
clc 

% Import main settings
%---------------------
settings_decoding

%% Compute Age and Sex distribution
%--------------------------------------------------------------------------

% Import data
fname    = 'participants.tsv';
T        = readtable(fullfile(settings.path2bids,fname), 'Delimiter', '\t', 'FileType', 'text');
age_data = T.age;
sex_data = T.sex;

% Age 
%--------------------------------------------------------------------------

% Compute mean and std
mean_age = mean(age_data);
std_age  = std(age_data);
fprintf('Mean Age: %.2f\n', mean_age);
fprintf('Standard Deviation of Age: %.2f\n', std_age);

figure('color','white','Name','Age')
h = histogram(age_data);
title('Histogram of Age');
xlabel('Age');
ylabel('Frequency');
grid on; 

hold on; 
% Add vertical line for mean
line_mean = xline(mean_age, 'r-', 'LineWidth', 2);
% Add vertical lines for +/- 1 std (red, dashed)
line_std1 = xline(mean_age + std_age, 'r--', 'LineWidth', 1.5);
line_std2 = xline(mean_age - std_age, 'r--', 'LineWidth', 1.5);

% --- 4. Create the Text Box ---
% Create the text string. sprintf works like fprintf but saves to a string.
% '%.2f' formats the number to 2 decimal places.
str = sprintf('Mean = %.2f\nStd Dev = %.2f', mean_age, std_age);

% Add the annotation
annotation('textbox', [0.65, 0.75, 0.25, 0.15], ...
           'String', str, ...
           'EdgeColor', 'black', ...
           'BackgroundColor', 'white', ...
           'FitBoxToText', 'on'); % Adjusts box size

% Add a Legend 
legend([line_mean, line_std1], 'Mean', '\pm 1 Std Dev', 'Location', 'northwest');
hold off; 

% Sex
%--------------------------------------------------------------------------

% groupcounts automatically finds unique groups ('m', 'f') and counts them.
[counts, groups] = groupcounts(sex_data);

% Calculate Percentages 
total_count = numel(sex_data);
percentages = (counts / total_count) * 100;

% Display Results in a New Table 
% This creates a clean summary of the distribution
sex_distribution = table(groups, counts, percentages, ...
                         'VariableNames', {'Sex', 'Count', 'Percentage'});

% Display the summary table in the command window
disp('Distribution of Sex:');
disp(sex_distribution);

% Plot the Distribution
%----------------------
figure('color','white','Name','Sex')
sex_categorical = categorical(sex_data);
histogram(sex_categorical);
% Add labels
title('Distribution of Sex');
ylabel('Frequency (Count)');
xlabel('Sex');
grid on;

%% Age and Sex together
%--------------------------------------------------------------------------

age_data = T.age;
% Convert 'Sex' column to a categorical array for easy filtering
sex_data = categorical(T.sex); 

% Separate Data by Sex
age_m = age_data(sex_data == 'M');
age_f = age_data(sex_data == 'F');

% Define Bins & Get Counts 
% We must use the same bin edges for both groups
bin_edges   = linspace(min(age_data)-0.5, max(age_data)+0.5, max(age_data)-min(age_data)+2); 
bin_centers = linspace(min(age_data), max(age_data), max(age_data)-min(age_data)+1); 

% Get counts for each group
counts_m = histcounts(age_m, bin_edges);
counts_f = histcounts(age_f, bin_edges);

% Prepare Data for Stacked Bar Plot
stacked_counts = [counts_m; counts_f];

% Plot the Stacked Histogram 
%---------------------------
figure('color','white','Name','Age and Sex')
b              = bar(bin_centers, stacked_counts, 'stacked', 'BarWidth', 1);
b(1).FaceColor = 'b'; 
b(2).FaceColor = 'r';

hold on; 
% Add vertical line for the mean (black, solid, thick)
line_mean = xline(mean_age, 'k-', 'LineWidth', 2, ...
                  'DisplayName', 'Overall Mean');

% Add vertical lines for +/- 1 std (black, dashed)
line_std = xline([mean_age - std_age, mean_age + std_age], 'k--', 'LineWidth', 1.5, ...
                 'DisplayName', '\pm 1 Std Dev');
hold off;

% Add Statistics Text Box
% Create the text string with all required info
str = sprintf('Overall Mean = %.2f\nOverall Std Dev = %.2f\n\nMales = %d\nFemales = %d', ...
              mean_age, std_age, sum(counts_m), sum(counts_f));

% Add the annotation box
annotation('textbox', [0.65, 0.7, 0.25, 0.2], ...
           'String', str, ...
           'EdgeColor', 'black', ...
           'BackgroundColor', 'white', ...
           'FitBoxToText', 'on'); % Auto-sizes the box

% Finalize Plot Details 
title('Histogram of Age and Sex Distribution');
xlabel('Age');
ylabel('Total Frequency (Count)');
grid on;

legend([b(1), b(2), line_mean, line_std(1)], ...
       'Male', 'Female', 'Overall Mean', '\pm 1 Std Dev', ...
       'Location', 'northwest');

% Clean up the x-axis limits
xlim([bin_edges(1), bin_edges(end)]);
