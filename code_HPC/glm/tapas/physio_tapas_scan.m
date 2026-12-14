function physio = physio_tapas_scan(cardiac_file, save_dir, Nscans, varargin)
% Cardiac RETROICOR regressors for ONE scan with the TAPAS PhysIO toolbox.
%
%   physio = physio_tapas_scan(cardiac_file, save_dir, Nscans)
%
% cardiac_file : plain text, one raw pulse (PPG) sample per row, 500 Hz
%                (the first column of the BIDS *_recording-cardiac_physio.tsv.gz, nothing else changed)
% save_dir     : output folder (multiple_regressors.txt, physio.mat, figures)
% Nscans       : number of volumes of the BOLD scan
%
% Settings (all fixed here, so every subject is processed identically):
%   - log file format      : PhysIO 'Custom' (one cardiac column), sampling interval 2 ms
%   - alignment            : the recording starts with the first volume (MRTtrigger pulse at t = 0)
%   - scan timing          : nominal; TR 1.5 s, 24 slice-excitation times per volume (multiband 4, 96 slices)
%   - reference slice      : slice 1 (acquired at t = 0), the reference of the SPM slice-timing correction
%   - pulse detection      : PPU, 'auto_matched', min peak height 0.4, max heart rate 120 bpm
%   - model                : RETROICOR, cardiac order 3 (6 regressors), no respiration (not recorded)
%
% Requires the PhysIO code on the MATLAB path, e.g.
%   addpath(genpath('/home/users/m/milloz/tapas/PhysIO/code'))

p = inputParser;
addParameter(p, 'TR', 1.5);
addParameter(p, 'Nslices', 24);
addParameter(p, 'cardiac_order', 3);
addParameter(p, 'max_heart_rate_bpm', 120);
addParameter(p, 'sampling_interval', 0.002);
parse(p, varargin{:});
o = p.Results;

if ~exist(save_dir, 'dir'), mkdir(save_dir); end

physio = tapas_physio_new('empty');
physio.save_dir = {save_dir};

% log files
physio.log_files.vendor = 'Custom';
physio.log_files.cardiac = {cardiac_file};
physio.log_files.respiration = {''};
physio.log_files.scan_timing = {''};
physio.log_files.sampling_interval = o.sampling_interval;
physio.log_files.relative_start_acquisition = 0;
physio.log_files.align_scan = 'first';

% scan timing (nominal)
physio.scan_timing.sqpar.Nslices = o.Nslices;
physio.scan_timing.sqpar.NslicesPerBeat = [];
physio.scan_timing.sqpar.TR = o.TR;
physio.scan_timing.sqpar.Ndummies = 0;
physio.scan_timing.sqpar.Nscans = Nscans;
physio.scan_timing.sqpar.onset_slice = 1;
physio.scan_timing.sqpar.time_slice_to_slice = o.TR / o.Nslices;
physio.scan_timing.sqpar.Nprep = [];
physio.scan_timing.sync.method = 'nominal';

% cardiac pulse detection
physio.preproc.cardiac.modality = 'PPU';
physio.preproc.cardiac.filter.include = 0;
physio.preproc.cardiac.initial_cpulse_select.method = 'auto_matched';
physio.preproc.cardiac.initial_cpulse_select.min = 0.4;
physio.preproc.cardiac.initial_cpulse_select.max_heart_rate_bpm = o.max_heart_rate_bpm;
physio.preproc.cardiac.initial_cpulse_select.file = 'initial_cpulse_kRpeakfile.mat';
physio.preproc.cardiac.posthoc_cpulse_select.method = 'off';

% model: cardiac RETROICOR only
physio.model.output_multiple_regressors = 'multiple_regressors.txt';
physio.model.output_physio = 'physio.mat';
physio.model.orthogonalise = 'none';
physio.model.censor_unreliable_recording_intervals = false;
physio.model.retroicor.include = 1;
physio.model.retroicor.order = struct('c', o.cardiac_order, 'r', 0, 'cr', 0);
physio.model.rvt.include = 0;
physio.model.hrv.include = 0;
physio.model.noise_rois.include = 0;
physio.model.movement.include = 0;
physio.model.other.include = 0;

% outputs
physio.write_bids.bids_step = 0;
physio.verbose.level = 2;
physio.verbose.process_log = cell(0);
physio.verbose.fig_output_file = fullfile(save_dir, 'physio_diagnostics.png');
physio.verbose.use_tabs = false;
physio.verbose.show_figs = false;   % batch job without display
physio.verbose.save_figs = true;
physio.verbose.close_figs = true;

[physio, R] = tapas_physio_main_create_regressors(physio);

fprintf('PhysIO done: %d volumes x %d regressors -> %s\n', size(R, 1), size(R, 2), ...
    fullfile(save_dir, 'multiple_regressors.txt'));
end
