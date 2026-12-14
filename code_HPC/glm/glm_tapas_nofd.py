#!/usr/bin/env python
"""TAPAS video GLM with no FD spike regressors.

Same fit as ``glm_native.py --physio-tapas`` (TAPAS cardiac regressors, 6 motion
parameters, same contrasts). Volumes with high framewise displacement do not get
a spike column. Results are written to ``derivatives/glm_tapas_noFD``.

``glm_native.py`` is called as-is and is not edited. ``fd_threshold`` is null, so
``confounds_for`` adds no ``spike_reg_*`` columns. ``output_suffix`` is empty, so
the TAPAS flag does not rename the folder to ``glm_tapas_noFD_tapas``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import glm_native

HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = Path("/home/users/m/milloz/scratch/bids_etude/derivatives/glm_tapas_noFD")
TAPAS_DIR = Path("/home/users/m/milloz/scratch/bids_etude/derivatives/physio_tapas")


def prepare(config):
    """Force the no-FD TAPAS settings. The output folder stays the one in the config."""
    config["fd_threshold"] = None
    if not config.get("output_root"):
        config["output_root"] = str(OUTPUT_ROOT)
    tapas = dict(config.get("physio_tapas") or {})
    tapas["output_dir"] = str(TAPAS_DIR)
    tapas["output_suffix"] = ""
    config["physio_tapas"] = tapas
    return config


def record_no_fd(out_dir):
    """``run_subject`` always writes spike_regressors=True. Correct that record."""
    status_path = Path(out_dir) / "run_config.json"
    if not status_path.is_file():
        return
    summary = json.loads(status_path.read_text())
    summary["spike_regressors"] = False
    summary["fd_threshold"] = None
    summary["fd_spike_regressors"] = "omitted"
    summary["physio_source"] = "tapas"
    status_path.write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="TAPAS first-level GLM without FD spike regressors"
    )
    parser.add_argument("--config", default=str(HERE / "config_glm_tapas_nofd.json"))
    parser.add_argument("--subject", required=True)
    parser.add_argument("--task", default="video")
    parser.add_argument("--roi", default="brain")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = prepare(glm_native.select_roi(glm_native.load_config(args.config), args.roi))
    subject = glm_native.hp.normalize_subject(args.subject)
    out_dir = glm_native.output_dir_for(
        config, subject, args.task, physio_tapas=True, roi=config["analysis_roi"],
    )
    output_root = Path(config["output_root"]).resolve()
    if out_dir.parent.parent.resolve() != output_root:
        raise RuntimeError(f"refusing to write outside {output_root}: {out_dir}")
    print(f"no FD spike regressors; TAPAS output {out_dir}", flush=True)
    glm_native.run_subject(
        config, subject, args.task,
        overwrite=args.overwrite, physio_tapas=True,
    )
    record_no_fd(out_dir)


if __name__ == "__main__":
    main()
