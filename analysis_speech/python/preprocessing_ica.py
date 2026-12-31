# -*- coding: utf-8 -*-
"""
Created on Fri Aug 22 14:09:20 2025

@author: Till Habersetzer
         Carl von Ossietzky University Oldenburg
         till.habersetzer@uol.de
         
 OKSIMA ICA preprocessing pipeline
----------------------------------
This script performs a comprehensive preprocessing and Independent Component
Analysis (ICA) pipeline on BIDS-formatted MEG/EEG data. Its primary goal is to
automatically identify and remove common biological artifacts, such as eye
blinks (EOG) and heartbeats (ECG). The script processes data for specified
subjects and sessions in parallel for efficiency.

The main workflow for each recording includes:

1.  **Data Loading and Filtering:**
    -   Loads each raw data file (either directly from BIDS or after
        Maxwell filtering).
    -   Applies a 1 Hz high-pass filter to the data, which is a prerequisite
        for robust ICA decomposition.

2.  **Bad Channel Detection (EEG):**
    -   Uses the PyPREP library (`NoisyChannels`) to automatically detect
        and interpolate noisy EEG channels based on various metrics like
        SNR, correlation, and deviation.

3.  **Epoching and Artifact Rejection:**
    -   Segments the continuous, cleaned data into short, fixed-length epochs.
    -   Performs epoch rejection by dropping epochs that exceed predefined
        amplitude thresholds for MEG and EEG sensors.

4.  **ICA Fitting and Component Identification:**
    -   Fits an ICA model (using the efficient Picard algorithm) to the clean
        epochs to separate the signal into statistically independent components.
    -   Automatically finds ICA components that correlate with EOG (eye blinks)
        and ECG (heartbeat) signals and marks them for exclusion.

5.  **Data Cleaning and Output:**
    -   Applies the ICA solution to the original (unfiltered) data to remove
        the identified artifactual components.
    -   Saves the final cleaned data to a derivatives folder.
    -   Generates a detailed HTML report for each session, visualizing bad
        channels, input epochs, and the properties of the removed ICA components.
    -   Saves a JSON metadata file summarizing the preprocessing steps,
        including bad channels and data ranks for each run.
         
"""

from pathlib import Path
import os
import shutil
import json
import mne
import logging
from joblib import Parallel, delayed
import multiprocessing
import faulthandler
faulthandler.enable()
from mne.preprocessing import ICA, create_ecg_epochs, create_eog_epochs
from pyprep.find_noisy_channels import NoisyChannels
# from autoreject import AutoReject

import settings_preprocessing # import settings

#%% Settings
#------------------------------------------------------------------------------

# Select subjects
subjects = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
subjects = [f"sub-{sub_idx:02d}" for sub_idx in subjects]

# Select sessions
sessions = [1,2]
sessions = [f"ses-{ses_idx:02d}" for ses_idx in sessions]

fnames = dict()
fnames['ses-01'] = ["olsa_run-01",
                    "olsa_run-02",
                    "olsa_run-03",
                    "audiobook1_run-01",
                    "audiobook1_run-02"]
fnames['ses-02'] = ["olsa_run-01",
                    "olsa_run-02",
                    "olsa_run-03",
                    "audiobook2_run-01",
                    "audiobook2_run-02"]

settings = settings_preprocessing.settings

use_maxfilter = settings.get('use_maxfilter', False)

# Import paths
path2bids = settings_preprocessing.get_path('path2bids')
path2derivatives = settings_preprocessing.get_path('path2derivatives')

#%% For Logging
#------------------------------------------------------------------------------
def setup_logging(log_file_path, logger_name):
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)

    # Prevent duplicate handlers
    if not logger.handlers:
        # File handler
        fh = logging.FileHandler(log_file_path, mode='w') # mode='w' to overwrite
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    # Redirect MNE log output to the same log file
    mne.set_log_level('info')  # Could also be 'debug', 'warning', etc.
    mne.set_log_file(log_file_path, overwrite=True)  # This makes MNE log to the file directly

    return logger

#%% Preprocess and concatenate data for ICA
#------------------------------------------------------------------------------

# Debugging
#----------
# subject = subjects[0]
# session = sessions[0]
# fname = 'olsa_run-01'
# task, run = fname.split('_')

# Wrap all per-subject logic into a function
def process_subject(subject):
    
    # Clean start
    #--------------------------------------------------------------------------
    dir2save = Path(settings_preprocessing.get_path('path2ica', subject=subject))
    if dir2save.is_dir():
        shutil.rmtree(dir2save)
        
    dir2save.mkdir(parents=True, exist_ok=True)

    # Initialize dictionary
    #--------------------------------------------------------------------------
    preprocessing_dict = {}
    
    for session in sessions:
        
        # Create a log file for each session and participant
        #----------------------------------------------------------------------
        fname_logger = settings['get_filename'](settings,
                                                'fname_logger',
                                                subject=subject, 
                                                session=session)    
        log_file_path = Path(dir2save,fname_logger)
        logger_name = subject + '_' + session
        logger = setup_logging(log_file_path, logger_name)
        logger.info(f"Started ICA processing subject: {subject} / {session}")
        
        # Create a report for each session 
        #----------------------------------------------------------------------
        report = mne.Report(title=f"{subject}/{session}: ICA")
        
        #%% Preprocessing ICA pipeline
        #----------------------------------------------------------------------
        preprocessing_dict[session] = dict()
        preprocessing_dict[session]['bad_channels'] = dict()
        preprocessing_dict[session]['ranks'] = dict()
        preprocessing_dict[session]['eog_events'] = dict()
        preprocessing_dict[session]['epochs_dropped'] = dict()
    
        for fname in fnames[session]:
            
            task, run = fname.split('_')
            
            if use_maxfilter:
                rawdata_path = os.path.join(path2derivatives, subject, 'maxfilter')
                proc_str = 'proc-tsss-mc' if subject != 'sub-00' else 'proc-tsss'
                filename = f'{subject}_{session}_task-{task}_{run}_{proc_str}_meg.fif'
                data_path = os.path.join(rawdata_path, filename)
            else:
                rawdata_path = os.path.join(path2bids, subject, session, 'meg')
                filename = f'{subject}_{session}_task-{task}_{run}_meg.fif'
                data_path = os.path.join(rawdata_path, filename)
                
            # Load rawdata and filter it
            #------------------------------------------------------------------
            raw = mne.io.read_raw_fif(data_path, preload=True, verbose=False)
            # raw.crop(tmax=120) # for Debugging
            
            # Filter data
            #------------------------------------------------------------------
            raw_filt = raw.copy().filter(l_freq=1.0, h_freq=None)
        
            # Detect and interpolate bad eeg channels
            #------------------------------------------------------------------
            nd = NoisyChannels(raw_filt.copy().pick_types(meg=False, eeg=True), random_state=None) # Instantiate class for noisy data
            nd.find_bad_by_SNR()
            nd.find_bad_by_correlation()
            nd.find_bad_by_deviation()
            nd.find_bad_by_hfnoise()
            nd.find_bad_by_nan_flat()
            nd.find_bad_by_ransac(channel_wise=True)
  
            # Note down bad channel
            bad_channels = nd.get_bads() # -> note down
            bad_channels = [str(ch) for ch in bad_channels]
            raw_filt.info["bads"] = []
            raw_filt.info["bads"].extend(bad_channels)
            preprocessing_dict[session]['bad_channels'][fname] = bad_channels
            logger.info(bad_channels)  
        
            # Add estimated bad channels to report
            if bad_channels:
                bads_as_string = ", ".join(bad_channels)
                # Create the final HTML string to be added to the report
                html_str = f"<p>The following {len(bad_channels)} channels were estimated as bad: {bads_as_string}</p>"
            else:
                html_str = "<p>No bad channels were estimated.</p>"
                
            report.add_html(html=html_str,
                            title="Bad channels",
                            section=f"{fname}: Preprocessing",
                            replace=True,
                            )
            
            # Interpolate bad channels
            #--------------------------------------------------------------------------
            raw_interp = raw_filt.interpolate_bads(reset_bads=True)
            del raw_filt, nd
            
            # Add avg reference projector
            # raw_interp.set_eeg_reference("average", projection=True)
            
            # Compute rank for EEG and take MEG rank from info
            rank_meg = mne.compute_rank(raw_interp.copy().pick('meg'), rank='info') 
            ranks = mne.compute_rank(raw_interp, rank={'meg':rank_meg['meg']})
            preprocessing_dict[session]['ranks'][fname] = ranks
            logger.info(ranks)  
            
            # Add estimated rank to report
            html_str = f"<p>Estimated data ranks: {ranks}</p>"
            report.add_html(html=html_str,
                            title="Data Rank",
                            section=f"{fname}: Preprocessing",
                            replace=True,
                            )
            
            # Cut data into consecutive epochs
            #--------------------------------------------------------------------------
            # keep for visualizing
            epochs = mne.make_fixed_length_epochs(
                raw_interp,
                duration=2.0,
                overlap=0,
                preload=True # Preloading data into memory is required for autoreject
            )
            n_epochs = len(epochs)
            
            # Reject bad epochs based on threshold
            #--------------------------------------------------------------------------
            epochs.drop_bad(reject = dict(grad=5000e-13,  # unit: T / m (gradiometers) 4000e-13
                                          mag=5e-12,      # unit: T (magnetometers) 4e-12
                                          eeg=300e-6,      # unit: V (EEG channel)
                                          ),
                            #flat = dict(mag=1e-15, grad=1e-13, eeg=1e-6),  # 1 fT  # 1 fT/cm  # 1 µV
                            )
            
            # epochs.plot_drop_log()
            # Note down amount of dropped epochs - Count the number of non-empty tuples in the drop_log
            n_dropped = sum(1 for log in epochs.drop_log if log)
            preprocessing_dict[session]['epochs_dropped'][fname] = {'all': n_epochs, 'dropped': n_dropped}
            del n_epochs, n_dropped
            
            report.add_epochs(epochs=epochs, title=f"{fname}: Input epochs for ICA", psd=True, replace=True)
            
            #%% Computation ICA pipeline
            #------------------------------------------------------------------
            # ica = ICA(max_iter="auto", method='picard')
            # ica = ICA(n_components=sum(ranks.values()) , max_iter="auto", method='picard')
            ica = ICA(n_components=50 , max_iter="auto", method='picard')
            # ica.fit(epochs,decim=4) # select only every 4th sample (1000Hz -> 250Hz)
            ica.fit(epochs) # select only every 4th sample (1000Hz -> 250Hz)

            # ica.plot_sources(epochs, show_scrollbars=True)
            # ica.plot_components()
                
            # Using an EOG and ECG channel to select ICA components
            #------------------------------------------------------------------
            ica.exclude = []

            # EOG
            #------------------------------------------------------------------
            eog_indices, eog_scores = ica.find_bads_eog(raw_interp, ch_name=['EOG001','EOG002'])
            ica.exclude += eog_indices[:2]
            
            eog_evoked = create_eog_epochs(raw_interp,ch_name=['EOG001','EOG002']).average()
            eog_evoked.apply_baseline((None, None))

            # ica.plot_scores(eog_scores, labels='eog', exclude=eog_indices)
            
            # Count EOG events (out of interest)
            eog_events = mne.preprocessing.find_eog_events(raw_interp, ch_name=['EOG001','EOG002'])
            preprocessing_dict[session]['eog_events'][fname] = eog_events.shape[0]
            
            # ECG
            #------------------------------------------------------------------
            # Add at maximum two components with highest scores
            ecg_indices, ecg_scores = ica.find_bads_ecg(raw_interp, ch_name='ECG003') 
            ica.exclude += ecg_indices[:2]
            
            ecg_evoked = create_ecg_epochs(raw_interp,ch_name='ECG003').average()
            ecg_evoked.apply_baseline((None, None))
            
            # ica.plot_scores(ecg_scores, labels='ecg', exclude=ecg_indices)
            
            # Muscle - Optional
            #------------------------------------------------------------------
            # muscle_indices, muscle_scores = ica.find_bads_muscle(raw_interp) # doesnt work
            
            # ica.plot_overlay(raw_interp, exclude=ica.exclude, picks=['meg','eeg'], start=0, stop=30000, title=None, show=True, on_baseline='warn', verbose=None)
            
            report.add_ica(
            ica=ica,
            title=f"{fname}: ICA cleaning",
            picks=ica.exclude,  # plot the excluded EOG components
            inst=epochs,
            eog_evoked=eog_evoked,
            eog_scores=eog_scores,
            ecg_evoked=ecg_evoked,
            ecg_scores=ecg_scores,
            n_jobs=None, 
            replace=True,
            )
            
            del raw_interp
            
            #%% Apply ICA to data and save it
            #------------------------------------------------------------------
            raw.info["bads"] = []
            raw.info["bads"].extend(bad_channels) # add a single channel
            raw = raw.interpolate_bads(reset_bads=True)
            
            # raw.set_eeg_reference("average", projection=True)
           
            raw_clean = raw.copy()
            ica.apply(raw_clean)
            
            # raw.plot(show_scrollbars=True)
            # raw_clean.plot(show_scrollbars=True)
            del raw
            
            # Save rawdata
            #-------------
            fname_rawdata_preprocessed = settings['get_filename'](settings,
                                                                 'fname_rawdata_preprocessed',
                                                                  subject=subject, 
                                                                  session=session, 
                                                                  task=task, 
                                                                  run=run)

            raw_clean.save(os.path.join(dir2save, fname_rawdata_preprocessed))
            del raw_clean
        
        #%% Save report for each session
        #----------------------------------------------------------------------
        fname_report = settings['get_filename'](settings,
                                               'fname_report',
                                               subject=subject, 
                                               session=session)
                                                             
        # Save report
        report.save(os.path.join(dir2save, fname_report), overwrite=True, open_browser=False)
        
    #%% Save metadata for both sessions
    #--------------------------------------------------------------------------
    fname_metadata = settings['get_filename'](settings,
                                              'fname_metadata',
                                               subject=subject) 
                                           
    
    with open(os.path.join(dir2save, fname_metadata), 'w') as f:
        json.dump(preprocessing_dict, f, indent=4) # The 'indent=4' argument makes the file human-readable
           
#%% Run in parallel
#------------------------------------------------------------------------------

# n_jobs = min(len(subjects), multiprocessing.cpu_count() - 1)
n_jobs = 5
Parallel(n_jobs=n_jobs)(delayed(process_subject)(subj) for subj in subjects)

print("\nScript finished.")

logging.shutdown()
     



