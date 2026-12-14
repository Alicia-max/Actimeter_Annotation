"""
Hippocampus-restricted first-level GLM (HPC).

Same pipeline as glm_HPC.py, but FirstLevelModel is fit only within a
hippocampus mask:
  - T1w space: sub-{subject}_hippocampus_T1w_space.nii.gz in derivatives/masks/
  - MNI space: hippocampus_bilateral_MNI.nii.gz in derivatives/masks/
"""

import json
import os
from argparse import ArgumentParser

import nibabel as nib
import numpy as np
from nilearn.glm.first_level import FirstLevelModel
from nilearn.image import resample_to_img
from nilearn.plotting import plot_design_matrix

from glm_HPC import (
    create_design_matrix,
    get_event2df_localiser,
    get_event2df_video,
    get_maps,
    get_subject_data,
    layout,
    print_load_mask,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MNI_MASK = "hippocampus_amygdala_bilateral_MNI.nii.gz"
MAP_TYPE = "hippocampus"


def _resolve_derivatives(derivatives):
    if os.path.isabs(derivatives):
        return derivatives
    return os.path.abspath(os.path.join(SCRIPT_DIR, derivatives))


def get_hippocampus_mask_path(subject, derivatives, space, mni_mask_name=DEFAULT_MNI_MASK):
    """Return path to hippocampus mask for the given space."""
    masks_dir = os.path.join(derivatives, "masks")

    if space == "T1w":
        return os.path.join(masks_dir, f"sub-{subject}_hippocampus_T1w_space.nii.gz")

    # MNI152NLin6Asym and other template spaces
    mni_path = os.path.join(masks_dir, mni_mask_name)
    if os.path.exists(mni_path):
        return mni_path
    return os.path.join(SCRIPT_DIR, mni_mask_name)


def load_hippocampus_mask(subject, derivatives, bold_img, space, mni_mask_name=DEFAULT_MNI_MASK):
    """
    Load hippocampus mask and resample to the BOLD grid.

    T1w: individual mask from derivatives/masks/ (FreeSurfer aseg).
    MNI: group MNI mask from derivatives/masks/ (Harvard-Oxford atlas).
    """
    mask_path = get_hippocampus_mask_path(subject, derivatives, space, mni_mask_name)
    if not os.path.exists(mask_path):
        raise FileNotFoundError(
            f"Hippocampus mask not found for sub-{subject}, space={space}: {mask_path}"
        )

    hippo_mask = nib.load(mask_path)
    mask_img = resample_to_img(
        hippo_mask,
        bold_img,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )
    return mask_img, mask_path


def glm(
    bids_root,
    subject,
    session,
    task,
    run,
    run_label,
    desired_order,
    png_dir,
    csv_dir,
    mask_img,
    space="T1w",
    mni_mask_name=DEFAULT_MNI_MASK,
):
    derivatives = _resolve_derivatives(bids_root)

    bold, t1w, _brain_mask, events, confounds = get_subject_data(
        layout, subject, session, task, run, space=space
    )
    if task == "video":
        df_events = get_event2df_video(events.path)
    elif task == "localiser":
        df_events = get_event2df_localiser(events.path)
    else:
        raise ValueError(f"Unknown task: {task}")

    matrix_name = f"design_matrix_{run_label}.png"
    matrix = create_design_matrix(bold, df_events, confounds)
    existing = [col for col in desired_order if col in matrix.columns]
    others = [col for col in matrix.columns if col not in existing]
    matrix = matrix[existing + others]
    plot_design_matrix(matrix, output_file=f"{png_dir}/{matrix_name}")
    matrix.to_csv(f"{csv_dir}/{matrix_name}.csv", index=False)

    bold_img = nib.load(bold.path)
    if mask_img is None:
        mask_img, mask_path = load_hippocampus_mask(
            subject, derivatives, bold_img, space, mni_mask_name=mni_mask_name
        )
        print_load_mask(mask_img, mask_path)

    t1w_img = nib.load(t1w.path)
    return matrix, bold_img, mask_img, t1w_img


def run_glm(
    subject,
    desired_order,
    bids_root,
    task,
    space="T1w",
    session="01",
    runs=None,
    smoothing_fwhm=6,
    drift_model="cosine",
    hrf_model="spm",
    drift_order=1,
    n_jobs=-1,
    high_pass=1/128,
    mni_mask_name=DEFAULT_MNI_MASK,
):
    if runs is None:
        runs = ["01", "02"]

    png_dir = os.path.join(bids_root, f"sub-{subject}/task-{task}", "png","hippocampal")
    csv_dir = os.path.join(bids_root, f"sub-{subject}/task-{task}", "csv", "hippocampal")
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(csv_dir, exist_ok=True)
    mask_img = None
    design_matrices = []
    bold_imgs = []

    if task == "video":
        for run in runs:
            run_label = run if run is not None else "norun"
            matrix, bold_img, mask_img, t1w = glm(
                bids_root,
                subject,
                session,
                task,
                run,
                run_label,
                desired_order,
                png_dir,
                csv_dir,
                mask_img,
                space,
                mni_mask_name=mni_mask_name,
            )
            design_matrices.append(matrix)
            bold_imgs.append(bold_img)
    else:
        matrix, bold_img, mask_img, t1w = glm(
            bids_root,
            subject,
            session,
            task,
            runs,
            runs,
            desired_order,
            png_dir,
            csv_dir,
            mask_img,
            space,
            mni_mask_name=mni_mask_name,
        )
        design_matrices = [matrix]
        bold_imgs = [bold_img]

    glm_hippo = FirstLevelModel(
        mask_img=mask_img,
        smoothing_fwhm=smoothing_fwhm,
        n_jobs=n_jobs,
        high_pass=high_pass,
        drift_model=drift_model,
        drift_order=drift_order,
        hrf_model=hrf_model,
    )
    glm_hippo = glm_hippo.fit(bold_imgs, design_matrices=design_matrices)
    return glm_hippo, mask_img, t1w, design_matrices


def main(
    subject,
    session,
    task,
    spaces,
    derivatives,
    runs,
    order_glm_video,
    contrasts_dict,
    mni_mask_name=DEFAULT_MNI_MASK,
    map_type=MAP_TYPE,
):
    derivatives = _resolve_derivatives(derivatives)
    subject_runs = runs[subject]

    for space in spaces:
        bold_hits = layout.get(
            subject=subject,
            session=session,
            task=task,
            suffix="bold",
            extension="nii.gz",
            space=space,
            desc="preproc",
            run=subject_runs,
        )

        if not bold_hits:
            print(
                f"Skipping sub-{subject}: no preproc bold found for task={task} "
                f"(session={session}, space={space})"
            )
            print("Available bold files:")
            for f in layout.get(subject=subject, suffix="bold", extension="nii.gz"):
                print("  ", f.path)
            continue

        glm_hippo, mask_img, t1w, design_matrices = run_glm(
            subject,
            space=space,
            desired_order=order_glm_video,
            task=task,
            bids_root=derivatives,
            runs=subject_runs,
            session=session,
            mni_mask_name=mni_mask_name,
        )

        get_maps(
            glm_hippo,
            subject,
            contrasts_dict,
            derivatives,
            map_type,
            task,
            space,
        )
        print(
            f"Done sub-{subject} task-{task} space={space} "
            f"({map_type} maps saved)"
        )


if __name__ == "__main__":
    parser = ArgumentParser(description="Hippocampus-masked first-level GLM (HPC)")
    parser.add_argument("--config", type=str, default="config_glm.json")
    parser.add_argument("--subject", type=str, default="05")
    parser.add_argument(
        "--mni-mask",
        type=str,
        default=None,
        help=f"MNI hippocampus mask filename (default: {DEFAULT_MNI_MASK})",
    )
    parser.add_argument(
        "--map-type",
        type=str,
        default=MAP_TYPE,
        help="Subfolder name under maps/ (default: hippocampus)",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = json.load(f)

    mni_mask_name = args.mni_mask or config.get("mni_hippocampus_mask", DEFAULT_MNI_MASK)
    map_type = args.map_type or config.get("map_type", MAP_TYPE)

    main(
        args.subject,
        config["session"],
        config["task"],
        config["spaces"],
        config["derivatives"],
        config["runs"],
        config["order_glm"],
        config["contrasts_dict"],
        mni_mask_name=mni_mask_name,
        map_type=map_type,
    )
