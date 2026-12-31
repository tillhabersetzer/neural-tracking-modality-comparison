# Comparing neurophysiological correlates of speech-in-noise perception across MEG, EEG and ear-EEG

This repository contains the code and analysis pipelines accompanying the article: **"Comparing neurophysiological correlates of speech-in-noise perception across MEG, EEG and ear-EEG"**. 
* **Article:** [Preprint available on bioRxiv](https://www.biorxiv.org/content/10.64898/2026.07.31.741889v1)
* **Code archived with Zenodo:** 
* **Dataset:** 

## Software used during Analysis
Software in this block is required to reproduce the analysis results.
* [MATLAB](https://de.mathworks.com/products/matlab.html) (R2024b)
* [FieldTrip toolbox](https://www.fieldtriptoolbox.org/) (version: 20250523) 
* [mTRF-Toolbox](https://github.com/mickcrosse/mTRF-Toolbox) (version: 2.7)
* [THE AUDITORY MODELING TOOLBOX](https://amtoolbox.org/) (version: 1.6.0)
* [MNE-Python](https://mne.tools/stable/index.html) (version: 1.10.1)

## Running the Analysis

**Preprocessing**:
The provided MEG data adheres to the Brain Imaging Data Structure (BIDS) standard, which ensures a clear structure and naming scheme.
Additionally, all MEG recordings have undergone an initial preprocessing stage using MaxFilter. This initial step includes spatiotemporal signal space separation (tSSS) for noise reduction and correction for head movements. To facilitate analysis across multiple runs, all of the subject's recordings have also been transformed to a common head position, using the recording in brackets (‘ses-01-task-olsa_run-02‘) as the reference.
Maxfiltered files are shared withtin the `derivatives` folder.

**Getting Started**:
To set up the project and run the analysis pipeline, please follow these steps:
1.  **Download Code:** Download the code from this repository and save it to a designated folder, for example, `analysis`.
2.  **Download Data:** Download data from OpenNeuro and save it into a separate folder, such as `bidsdata`.
3.  **Install MATLAB Toolboxes:** Install necessary toolboxes and place into a folder, for example `toolboxes`.
    * FieldTrip 
    * mTRF-Toolbox
    * AMT (Decoding)
4.  **Organize Project Structure:** Place all folders (`analysis`, `bidsdata`, `toolboxes`) within a main project directory, for instance, `project_folder`. Your project structure should resemble:
    ```
    project_folder/
    ├── analysis/
    ├── bidsdata/
    └── toolboxes/
    ```
5.  **Configure Settings:** Set up the required settings files for the analysis pipeline.
    The analysis pipelines are controlled by the main settings file (`settings_decoding.m`). Before running any analysis, you must edit this file to define the paths to the project folder and required toolboxes.
    The following key paths need to be set:
    * `settings.rootpath`: This is the base path that helps switch between different computing environments (e.g., a local machine vs. a remote server). All other paths are typically constructed relative to this.
      * Example: `settings.rootpath = '/mnt/localSSDPOOL/projects'`
    * `settings.path2project`: The full path to this main project folder.
      * Example: `settings.path2project = fullfile(settings.rootpath, 'project_folder')`
    * `settings.path2toolboxes`: The full path to the directory where all required toolboxes (like FieldTrip, mTRF-Toolbox, etc.) are stored.
      * Example: `settings.path2toolboxes = fullfile(settings.path2project, 'toolboxes')`
     
6. **Run the main analysis pipeline:** Adjust the settings inside `analysis_pipeline_decoding.m` and execute the script. This performs all preprocessing across your selected subjects, conditions, and sensors (in parallel, if enabled). Depending on your configuration, this process may take a while (see the script for details). Ideally, you should run this on a dedicated server.

7. **Plot the results:** Execute `plot_results_decoding.m` to perform the final computations and reproduce the figures from the paper. Be sure to configure the script settings and plotting options to fit your needs while running.

**Additional Notes:**
* **Maxfiltered Files:** If you intend to use maxfiltered files and they are not already present in the `derivatives` directory of the BIDS dataset, you must execute the `maxfilter` scripts first.
* **Monotonicity Results:** To reproduce the monotonicity results, run the master script `analysis_pipeline_monotonicity.m`, followed by `plot_monotonicity.m` to visualize the outcomes.
* **ICA Preprocessing:** If you plan to use ICA-preprocessed data, first adjust the corresponding settings in `settings_preprocessing.py`, and then execute `preprocessing_ica.py` before running your main analysis.

## Repository Structure

```text
analysis
├── 📂 analysis_speech   # Main analysis scripts and pipelines
│   └── 📂 python        # Python-based analysis scripts
├── 📂 helper_functions  # Additional utility functions for the main analysis
└── 📂 maxfilter         # Scripts used for Maxwell filtering of the M/EEG data
```

## Analysis Pipelines (`/analysis_speech`)

This folder contains the core scripts used for data preprocessing, training decoders, evaluating results, and plotting.

### Main Decoding Pipeline
These scripts orchestrate the primary workflow, from data preparation to training the decoder models.

| Script Name | Description |
| :--- | :--- |
| `analysis_pipeline_decoding.m` | **Master script** to execute the analysis pipeline. Requires `settings_decoding.m`. Orchestrates a multi-modal neural decoding pipeline consisting of audio and M/EEG preprocessing, linear decoder training, and performance testing across varying intelligibility conditions. |
| `settings_decoding.m` | Contains global analysis settings and parameters for the pipeline. |
| `preprocessing_audio_olsa.m` | Transforms raw OLSA stimuli into bandpass-filtered and resampled auditory envelopes aligned with neurophysiological data parameters. |
| `preprocessing_audio_audiobooks.m` | Processes audiobook stimuli by computing auditory envelopes and segmenting them into fixed-duration epochs. |
| `preprocessing_meeg_audiobooks_decoding.m` | Performs subject-level preprocessing and synchronization of multi-modal neural recordings (MEG, EEG, and ear-EEG) with corresponding audiobook speech envelopes. |
| `preprocessing_meeg_olsa_decoding.m` | Prepares OLSA task neural recordings by synchronizing multi-modal neural recordings (MEG, EEG, and ear-EEG) with OLSA envelopes and trial-specific metadata (SNR and intelligibility levels). |
| `training_decoding.m` | Trains and evaluates a subject-specific decoder across sensor modalities, optimizing the regularization parameter via cross-validation and benchmarking against a shuffled null distribution. |

### Predictions & Psychometric Fitting
Scripts dedicated to applying the trained decoders to OLSA sentence-in-noise data to compute SNR dependent neural envelope tracking. 

| Script Name | Description |
| :--- | :--- |
| `prediction_single_sentences_decoding.m` | Evaluates the generalization of a pre-trained audiobook decoder on OLSA sentence data on a trial-by-trial (single sentence) basis, computing prediction accuracy across different SNRs against several robust baselines. |
| `prediction_concatenated_sentences_decoding.m` | Evaluates generalization by applying the pre-trained decoder to OLSA data using concatenated sentences, calculating reconstruction accuracy across different SNRs against multiple baselines. |
| `prediction_concatenated_sentences_across_trials_decoding.m` | Quantifies neural speech tracking accuracy by evaluating how reconstruction performance grows as trials are cumulatively concatenated, stratified by SNR levels. |

### Monotonicity Analysis Pipeline
This secondary pipeline identifies the optimal frequency band and integration window parameters to maximize the monotonicity between reconstruction accuracy and SNR.

| Script Name | Description |
| :--- | :--- |
| `analysis_pipeline_monotonicity.m` | **Master script** for a large-scale M/EEG neural decoding sweep. Evaluates how different frequency bands and temporal integration windows affect the monotonicity of speech tracking. |
| `prediction_monotonicity_decoding.m` | Evaluates generalization of a pre-trained decoder model on OLSA sentence data, specifically structured to test for a monotonic relationship between SNR and prediction accuracy across the parameter sweep. |
| `compute_monotonicity_decoding.m` | Aggregates neural decoding results into matrices to calculate multiple monotonicity metrics (e.g., Neighboring Score, Spearman's Rho), quantifying the relationship between speech intelligibility and reconstruction accuracy. |
| `plot_monotonicity.m` | Transforms raw decoding results into interpretable 2D-heatmaps of performance, pinpointing exact frequency bands and temporal integration windows where neural speech tracking is most robust. |

### Visualization & Utilities
Scripts for psychometric fitting, visualizing results, generating layouts, and computing demographic statistics.

| Script Name | Description |
| :--- | :--- |
| `plot_results_decoding.m` | Comprehensive visualization pipeline for neural decoder prediction data. Includes psychometric function fitting for neural speech reception thresholds (SRTneuro), cross-sensor consistency checks, and multi-panel figure generation. |
| `plot_training_decoding.m` | Provides group-level analysis and visualization of model training results, including performance metrics, cross-validation curves, and null distributions. |
| `visualize_predictions.m` | Analyzes and visually compares the performance of a pre-trained neural decoder by plotting the true auditory envelopes against the neural reconstructions across different SNRs. |
| `fits_across_trials.m` | Evaluates how trial concatenation (increasing data length) affects the stability and accuracy of neural SRT estimations using logistic sigmoid fitting, comparing neural SRTs to behavioral SRTs. |
| `compute_eeg_layouts.m` | Generates and saves 2D plotting layouts for full-cap EEG and specific ear-EEG sensors using the FieldTrip toolbox. |
| `other_computations.m` | Auxiliary script for computing and visualizing participant demographic statistics, such as age and sex distributions via stacked histograms. |

### Additional (Python) Scripts (`/analysis_speech/python`)
This directory contains scripts used primarily for the early stages of data cleaning, specifically Independent Component Analysis (ICA), to remove biological artifacts, as well as the specific MATLAB script used to evaluate the pipeline's metadata.

| Script Name | Description |
| :--- | :--- |
| `preprocessing_ica.py` | Executes ICA preprocessing pipeline on BIDS-formatted MEG/EEG data using MNE-Python and PyPREP. Automatically identifies and removes common biological artifacts (EOG, ECG), detects and interpolates noisy EEG channels, and outputs cleaned data and HTML reports. |
| `settings_preprocessing.py` | Configuration file for the ICA preprocessing pipeline. Centralizes all essential paths, dynamic filename templates, and general parameters to ensure pipeline consistency. |
| `plot_ica_metadata.m` | A script that visualizes the ICA preprocessing metadata generated by the Python pipeline. It plots the absolute count of bad EOG components and the percentage of dropped epochs per subject and session. |

## Maxwell Filtering (`/maxfilter`)
This directory contains Python scripts used for the initial processing of raw MEG data, specifically applying Maxwell filtering for noise reduction and head movement compensation.

| Script Name | Description |
| :--- | :--- |
| `apply_maxfilter_parallel.py` | Executes parallelized Maxwell filtering (SSS/tSSS) on BIDS-formatted MEG data. It automatically detects bad channels, computes continuous head positions (cHPI), and applies movement compensation to suppress external noise. |
| `check_maxfilter_stats.py` | Analyzes and visualizes head movement statistics (pitch, yaw, roll, and translation) extracted from the maxfiltered recordings, generating group-level distributions and subject-level scatter plots. |
| `plot_trafo.py` | A visualization utility module that generates 3D plots of head position transformations (rotation and translation) between different coordinate spaces. |

## Helper Functions (`/helper_functions`)
This directory contains utility functions that support the main analysis pipelines.

### Data Management & Trial Definition

| Script Name | Description |
| :--- | :--- |
| `get_tasks_to_process.m` | Filters task lists to skip completed jobs by checking for existing output files. |
| `read_events_modified.m` | Extracts and filters trigger events from Neuromag FIF stimulus channels. |
| `my_trialfun_audiobook.m` | Custom trial definition function for audiobook data. |
| `my_trialfun_olsa.m` | Custom trial definition function for OLSA sentence trials based on specific event triggers. |

### Signal Processing & Normalization

| Script Name | Description |
| :--- | :--- |
| `cal_envelope.m` | Calculates the auditory envelope of a speech signal. |
| `apply_scaling_epochs.m` | Applies global max-absolute scaling to M/EEG or audio epochs. |
| `apply_zscore_epochs.m` | Applies global z-scoring to M/EEG or audio epochs. |

### Neural Tracking & Statistics

| Script Name | Description |
| :--- | :--- |
| `compute_null_distribution_single_trials.m` | Generates chance-level distributions via mismatched or shifted predicted trials. |
| `compute_statistic_concatenated_trials.m` | Computes distributions using permutation and bootstrapping across concatenated trials. |
| `compute_statistic_concatenated_trials_deranged.m` | Generates distributions by computing statistics on mismatched (deranged) concatenations of trials. |
| `compute_statistic_across_trials.m` | Computes neural tracking statistics across subsets of concatenated trials using permutation and bootstrapping. |
| `compute_statistic_across_trials_deranged.m` | Generates chance-level distributions by computing statistics on mismatched (deranged) subsets of concatenated trials. |
| `compute_pairwise_permutation_tests.m` | Systematically executes pairwise permutation tests across all condition levels in a results structure. |
| `compare_conditions_permutation_test.m` | Evaluates the statistical significance of differences between conditions using pairwise permutation tests. |

### External Dependencies

| Script Name | Description |
| :--- | :--- |
| [`bluewhitered.m`](https://de.mathworks.com/matlabcentral/fileexchange/4058-bluewhitered) | Generates a divergent blue-white-red colormap. |
| [`distinguishable_colors.m`](https://github.com/cortex-lab/MATLAB-tools/blob/master/distinguishable_colors.m) | Creates maximally distinct colors. |
| [`hatchfill2.m`](https://de.mathworks.com/matlabcentral/fileexchange/53593-hatchfill2) | Adds customizable patterns (hatching/speckling) to filled shapes. |
| [`ICC.m`](https://de.mathworks.com/matlabcentral/fileexchange/22099-intraclass-correlation-coefficient-icc) |  Computes Intra-class Correlation Coefficients. |
| [`bonf_holm.m`](https://de.mathworks.com/matlabcentral/fileexchange/28303-bonferroni-holm-correction-for-multiple-comparisons) | Performs Bonferroni-Holm correction for multiple comparisons. |
