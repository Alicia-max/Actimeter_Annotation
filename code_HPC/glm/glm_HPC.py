import nibabel as nib
from bids import BIDSLayout
from nilearn.image import resample_to_img
from nilearn.glm.first_level import FirstLevelModel
from nilearn.plotting import plot_design_matrix,  plot_contrast_matrix
from nilearn.glm.first_level import make_first_level_design_matrix
import pandas as pd
import numpy as np
from nilearn.plotting import view_img
from bids import BIDSLayout
import os
from nilearn import datasets, plotting
import nibabel as nib
import numpy as np
import json
from argparse import ArgumentParser
layout = BIDSLayout.load("/home/users/m/milloz/bids_etude/derivatives/bids_bis") # TO BE ADAPTED


def print_load_mask(mask_img, name):
    print(f"Loaded mask: {name}")
    print(f"Mask voxels: {np.sum(mask_img.get_fdata() > 0)}")
    

def get_subject_data(layout, subject_id, session, task, run, space='T1w'):
    # Only filter by run when a run is provided.
    run_kwargs = {}
    if run is not None:
        run_kwargs['run'] = run

    def _find_one(label, kwargs, fallback_without_run=False):
        hits = layout.get(**kwargs)
        if hits:
            return hits[0]
        if fallback_without_run and 'run' in kwargs:
            kwargs_no_run = {k: v for k, v in kwargs.items() if k != 'run'}
            hits = layout.get(**kwargs_no_run)
            if hits:
                print(f"Note: using {label} without run filter")
                return hits[0]
        raise FileNotFoundError(f"No {label} found for {kwargs}")
    bold = _find_one("bold",dict(subject=subject_id,session=session,task=task,suffix="bold",extension="nii.gz",space=space,desc="preproc",**run_kwargs))
    t1w = _find_one("t1w",dict(subject=subject_id, suffix="T1w", extension="nii.gz", task=None))
    brain_mask = _find_one( "brain_mask",dict(subject=subject_id,desc="brain",suffix="mask",extension="nii.gz",space=space,task=task,**run_kwargs,),fallback_without_run=True)
    events = _find_one("events",dict(subject=subject_id,session=session,task=task,suffix="events",extension="tsv",**run_kwargs),fallback_without_run=True)
    confounds = _find_one("confounds",dict(subject=subject_id,session=session,task=task,desc="confounds",extension="tsv",**run_kwargs),)
    return bold, t1w, brain_mask, events, confounds


def detect_spikes(confounds_df, threshold=0.5):
    """
    Detect motion spikes based on framewise displacement.
    
    Parameters:
    -----------
    confounds_df : pandas.DataFrame
        The confounds dataframe from fmriprep
    threshold : float
        FD threshold for spike detection (default: 0.5)
    
    Returns:
    --------
    pandas.DataFrame
        Updated confounds dataframe with spike regressors added
    """
    if 'framewise_displacement' in confounds_df.columns:
        # Clean framewise displacement data : replace inf and nan with 0 (1st value is usually Nan)
        fd_data = confounds_df['framewise_displacement'].copy()
        fd_data = fd_data.replace([np.inf, -np.inf], np.nan)
        # Check for NaNs beyond the first volume
        nan_indices = np.where(fd_data.isna())[0]
        if len(nan_indices) > 0:
            invalid_nans = nan_indices[nan_indices != 0]
            if len(invalid_nans) > 0:
                raise ValueError(f"Unexpected NaN(s) in framewise_displacement at indices: {invalid_nans}")
        fd_data = fd_data.fillna(0)
        spike_mask = fd_data > threshold
        spike_indices = np.where(spike_mask)[0]
        
        # one-hot encoding for each spike
        for i, spike_idx in enumerate(spike_indices):
            spike_reg = np.zeros(len(confounds_df))
            spike_reg[spike_idx] = 1
            confounds_df[f'spike_reg_{i:02d}'] = spike_reg

        spike_cols = [col for col in confounds_df.columns if col.startswith('spike_reg_')]
        return confounds_df, spike_cols
    else:
        print(f"Framewise_displacement not found for spike detection")
        return confounds_df, []

def get_confounds_strategy(confounds_df, strategy='minimal', fd_threshold=0.5):
    """
    Get confounds following different motion correction strategies.
    
    Parameters:
    -----------
    confounds_df : pandas.DataFrame
        The confounds dataframe from fmriprep
    strategy : str
        'minimal': 6 motion params only
        'standard': motion + derivatives + motion outliers (recommended for task fMRI)
        'aggressive': standard + aCompCor components
    fd_threshold : float
        FD threshold for outlier detection (default: 0.5mm)
    Returns:
    --------
    pandas.DataFrame
        Confounds to use
    dict
        Dictionary with motion statistics
    """
    # Basic motion parameters (always included)
    gsr=['global_signal']
    wm=['white_matter']
    csf=['csf']
    motion_cols = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    motion_deriv_cols = ['trans_x_derivative1', 'trans_y_derivative1', 'trans_z_derivative1','rot_x_derivative1', 'rot_y_derivative1',
                         'rot_z_derivative1','trans_x_power2', 'trans_y_power2', 'trans_z_power2','rot_x_power2', 'rot_y_power2', 'rot_z_power2']
    

    # Select confounds based on strategy
    if strategy == 'minimal':
        keep_cols = motion_cols + wm + csf

    elif strategy == 'standard':
        keep_cols = gsr +motion_cols + motion_deriv_cols 

    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose 'minimal' or 'standard'")
    
    confounds_df, spike_cols = detect_spikes(confounds_df, threshold=fd_threshold)
    if spike_cols:
        keep_cols.extend(spike_cols)
        keep_cols = [col for col in keep_cols if col in confounds_df.columns]
    else : 
        keep_cols = [col for col in keep_cols if col in confounds_df.columns]

    confounds_subset = confounds_df[keep_cols].copy()
    
    # Fill NaN values
    for column in confounds_subset.columns:
        confounds_subset[column] = confounds_subset[column].fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    return confounds_subset

def create_design_matrix(bold, df_events, confounds, strategy='minimal', drift_model='cosine', 
                         drift_order=1, hrf_model='spm', fd_threshold=0.5):
    """
    Create design matrix with specified motion correction strategy.
    
    Parameters:
    -----------
    bold : BIDSFile
        BOLD image file
    df_events : pandas.DataFrame
        Events dataframe
    confounds : BIDSFile
        Confounds file from fmriprep
    strategy : str
        Motion correction strategy: 'minimal' or 'standard'
    drift_model : str
        Drift model (default: 'cosine')
    drift_order : int
        Order of drift model
    hrf_model : str
        HRF model (default: 'spm')
    fd_threshold : float
        FD threshold for outlier detection
    n_compcor : int
        Number of aCompCor components to use
    
    Returns:
    --------
    pandas.DataFrame
        Design matrix
    dict
        Motion statistics
    """
    ## bold
    metadata = layout.get_metadata(bold.path)
    tr = float(metadata["RepetitionTime"])
    bold_img = nib.load(bold.path)
    frame_times = np.arange(bold_img.shape[-1]) * tr + tr / 2

    ## confounds
    confounds_df = pd.read_csv(confounds.path, sep="\t")
    confounds_clean = get_confounds_strategy(confounds_df, strategy=strategy, fd_threshold=fd_threshold)

    ## events
    events = df_events.copy()
    
    ## design matrix
    design_matrix = make_first_level_design_matrix(frame_times,events,drift_model=drift_model,drift_order=drift_order,add_regs=confounds_clean,hrf_model=hrf_model)
    
    return design_matrix

def get_event2df_video(events_file):
    events_csv = pd.read_csv(events_file, sep='\t')
    events_csv['onset'] = events_csv['onset'].astype(float)
    events_csv['duration'] = events_csv['duration'].astype(float)
    events_csv['trial_type'] = events_csv['trial_type'].astype(str)
    out = []
    
    for _, row in events_csv.iterrows():
        onset = row['onset']
        duration = row['duration']
        trial_type = row['trial_type']
        if trial_type.startswith('emotional_qst'):
            trial_type = 'qe'
        elif trial_type.startswith('memory_qst'):
            if trial_type.endswith('L'):
                trial_type = 'mem_landscape'
            elif trial_type.endswith('R'):
                trial_type = 'mem_room'
            elif trial_type.endswith('S'):
                trial_type = 'mem_sport'
            elif trial_type.endswith('F'):
                trial_type = 'mem_face'

        elif trial_type == 'rest':
            trial_type = 'no_task'
        elif trial_type in ['map', 'landscape', 'sport', 'room', 'face']:
            pass  # keep trial_type as is

        else:
            continue  # skip unwanted events

        out.append({'onset': onset,'duration': duration,'trial_type': trial_type})
    final_df = pd.DataFrame(out)
    return final_df


def get_event2df_localiser(events_file):
    events_csv=pd.read_csv(events_file, sep='\t')
    events_csv.onset = events_csv.onset.astype(float)
    events_csv.duration = events_csv.duration.astype(float)
    events_csv.trial_type = events_csv.trial_type.astype(str)
    events_csv
    out=[]
    for row, col in events_csv.iterrows():
        onset=col['onset']
        duration=col['duration']
        category=col['category']
        trial_type=col['trial_type']

        if(trial_type=='image_display') and (category=='landscape'):
            trial_type='landscape'
        elif(trial_type=='image_display') and (category=='sport'):
            trial_type='sport'
        elif(trial_type=='image_display') and (category=='room'):
            trial_type='room'
        elif(trial_type=='image_display') and (category=='face'):
            trial_type='face'
        else :
            continue
        out.append({'onset':onset,'duration':duration,'trial_type':trial_type})
    final_df=pd.DataFrame(out)
    return final_df

def glm(subject, session, task, run, run_label,  desired_order, space, mask_img, png_dir, csv_dir):

    bold, t1w, brain_mask, events, confounds = get_subject_data(layout, subject, session, task, run, space=space)
    if task == 'video':
        df_events = get_event2df_video(events.path)
    elif task == 'localiser':
        df_events = get_event2df_localiser(events.path)

    matrix_name=f'design_matrix_{run_label}.png'
    matrix = create_design_matrix(bold, df_events, confounds)
    existing = [col for col in desired_order if col in matrix.columns]
    others = [col for col in matrix.columns if col not in existing]
    matrix = matrix[existing + others]
    plot_design_matrix(matrix, output_file=f'{png_dir}/{matrix_name}')
    matrix.to_csv(f'{csv_dir}/{matrix_name}.csv', index=False)
    bold_img = nib.load(bold.path)
    if mask_img is None:
        mask_img = nib.load(brain_mask.path)
        print_load_mask(mask_img, 'mask_img')
        
    t1w = nib.load(t1w.path)
    return matrix, bold_img, mask_img, t1w

def run_glm(subject, bids_root, task, desired_order, space='T1w',mask_img=None, session='01', runs=['01', '02'],
                       smoothing_fwhm=4, drift_model='cosine', hrf_model='spm', 
                       drift_order=1, n_jobs=-1, high_pass=1/128):
    
    png_dir = os.path.join(bids_root,  f"sub-{subject}/task-{task}", "png")
    csv_dir = os.path.join(bids_root,  f"sub-{subject}/task-{task}", "csv")
    
    if not os.path.exists(png_dir):
        os.makedirs(png_dir)
    if not os.path.exists(csv_dir):
        os.makedirs(csv_dir)
    if task == 'video':
        design_matrices = []
        bold_imgs = []
        for run in runs:
            run_label = run if run is not None else "norun"
            matrix, bold_img, mask_img, t1w = glm (subject, session, task, run, run_label, desired_order, space,mask_img,  png_dir, csv_dir)
            design_matrices.append(matrix)
            bold_imgs.append(bold_img)
    else : 
        design_matrices, bold_imgs, mask_img, t1w = glm(subject, session, task, runs, runs, desired_order, space,mask_img,  png_dir, csv_dir)
    glm_cort = FirstLevelModel(mask_img=mask_img,smoothing_fwhm=smoothing_fwhm,n_jobs=n_jobs, high_pass=high_pass, drift_model=drift_model, drift_order=drift_order, hrf_model=hrf_model)
    glm_cort = glm_cort.fit(bold_imgs,design_matrices=design_matrices)
    return glm_cort, mask_img, t1w, design_matrices

def get_maps(glm, subject, contrasts_dict, derivatives, type_glm, task, space):
    
    map_dir=f'{derivatives}/sub-{subject}/task-{task}/maps/{type_glm}/{space}'
    
    if not os.path.exists(map_dir):    
        os.makedirs(map_dir)
    for category,contrast in contrasts_dict.items():
        z_map=glm.compute_contrast(contrast, output_type="z_score", stat_type="t")
        t_map=glm.compute_contrast(contrast, output_type="stat", stat_type="t")
        c_map = glm.compute_contrast(contrast, output_type='effect_size')
        z_map.to_filename(f'{map_dir}/z_map_{category}.nii.gz')
        t_map.to_filename(f'{map_dir}/t_map_{category}.nii.gz')
        c_map.to_filename(f'{map_dir}/effect_map_{category}.nii.gz')


def main(subject,session, task, spaces, derivatives, runs, order_glm, contrasts_dict):
    for space in spaces:
        subject_runs = runs[subject]
        bold_hits = layout.get(
            subject=subject,
            session=session,
            task=task,
            suffix="bold",
            extension="nii.gz",
            space=space,
            desc="preproc",
            run=subject_runs)
        
        if not bold_hits:
            print(
                f"Skipping sub-{subject}: no preproc bold found for task={task} "
                f"(session={session}, space={space})"
            )
            print("Available bold files:")
            for f in layout.get(subject=subject, suffix="bold", extension="nii.gz"):
                print("  ", f.path)
            continue
        
        glm_cort, mask_img, t1w, design_matrices=run_glm(
            subject,
            space=space,
            desired_order=order_glm,
            task=task,
            bids_root=derivatives,
            runs=subject_runs,
            session=session)
        get_maps(glm_cort, subject, contrasts_dict, derivatives, 'cortical', task, space)
        
if __name__ == "__main__":
    parser =  ArgumentParser()
    parser.add_argument("--config", type=str, default="config_glm.json")
    parser.add_argument("--subject", type=str, default="05")
    args = parser.parse_args()
    subject = args.subject
    
    with open(args.config, 'r') as f:
        config = json.load(f)
        runs = config['runs']
        session = config['session']
        task = config['task']
        spaces = config['spaces']
        derivatives = config['derivatives']
        runs = config['runs']
        order_glm = config['order_glm']
        contrasts_dict = config['contrasts_dict']
    
    main(subject, session, task, spaces, derivatives, runs, order_glm, contrasts_dict)
