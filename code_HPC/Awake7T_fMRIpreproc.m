%% ENGRAMS fMRI preproc (SPM12): fieldmap VDM -> realign&unwarp -> slice-timing
%
% Interactive:   SUBJ="sub-06,sub-07" matlab ... Awake7T_fMRIpreproc   (or edit defaults below)
% On the cluster (recommended, one Slurm job per subject+run):
%                bash ~/code/submit_preproc.sh sub-06 sub-07 ...     or   bash ~/code/submit_preproc.sh subjects.txt
%
% Environment variables (all optional):
%   SUBJ  comma-separated subject list   [default sub-06]
%   SES   session                         [default ses-01]
%   RUNS  comma-separated runs, e.g. 01,02 ; 'auto' = every video run found [default auto]
%
% Raw data in paths_source are NEVER modified: files are decompressed into
% paths_results/<sub>/<ses>/... and processed there.

%% prep

clear;

% paths
paths_source  = '/home/users/m/milloz/';             % contains sub-XX/ses-XX/{func,fmap}
paths_results = '/home/users/m/milloz/preproc/';     % output
paths_fx      = '/home/users/m/milloz/code/';
paths_spm     = '/home/users/m/milloz/software/spm12';
P.pm_defaults = [paths_fx 'pm_defaults_Awake_7T.m']; % fieldmap defaults (echo times, readout time, blip dir)
P.src = paths_source;
P.out = paths_results;
P.task = 'video';
P.refSlice = 0;  % ms; 0 = first-acquired slice ("simplest")

addpath(paths_spm);

% what to process
subjs = getenv('SUBJ'); if isempty(subjs), subjs = 'sub-06'; end
ses   = getenv('SES');  if isempty(ses),   ses   = 'ses-01'; end
runs  = getenv('RUNS'); if isempty(runs),  runs  = 'auto';   end
subjs = strtrim(strsplit(subjs, ','));
P.ses = ses;

% SPM in non-interactive mode
spm('defaults','fmri');
spm_jobman('initcfg');
spm_get_defaults('cmdline', true);

%% loop over subjects and runs
failed = {};
for ss = 1:numel(subjs)
    subj = subjs{ss};
    fprintf('\n****************** \n processing %s %s \n ******************\n', subj, ses)

    % which runs?
    if strcmp(runs,'auto')
        d = dir(sprintf('%s%s/%s/func/%s_%s_task-%s_run-*_bold.nii.gz', paths_source, subj, ses, subj, ses, P.task));
        runlist = unique(regexp({d.name}, 'run-(\d+)_bold', 'tokens', 'once'));
        runlist = cellfun(@(c) c{1}, runlist, 'UniformOutput', false);
    else
        runlist = strtrim(strsplit(runs, ','));
    end
    if isempty(runlist)
        fprintf('!! %s: no %s runs found in %s -> skipping\n', subj, P.task, ses);
        failed{end+1} = [subj ' (no data)']; %#ok<SAGROW>
        continue
    end
    fprintf('runs: %s\n', strjoin(runlist, ' '))

    for rr = 1:numel(runlist)
        try
            processRun(P, subj, runlist{rr});
        catch err
            fprintf(2, '!! FAILED %s run-%s: %s\n', subj, runlist{rr}, err.message);
            failed{end+1} = sprintf('%s run-%s', subj, runlist{rr}); %#ok<SAGROW>
        end
    end
end

if isempty(failed)
    fprintf('\nALL DONE\n');
else
    fprintf('\nFINISHED with problems in:\n  %s\n', strjoin(failed, '\n  '));
    if ~isempty(getenv('SLURM_JOB_ID')), exit(1); end   % make Slurm flag the job as failed
end

%% ---------------------------------------------------------------------
function processRun(P, subj, run)

    ses  = P.ses;
    base = sprintf('%s_%s_task-%s_run-%s_bold', subj, ses, P.task, run);
    fprintf('\n****************** \n %s \n ******************\n', base)

    srcFunc = [P.src subj '/' ses '/func/'];
    srcFmap = [P.src subj '/' ses '/fmap/'];
    outFunc = sprintf('%s%s/%s/func_run-%s/', P.out, subj, ses, run);
    outFmap = sprintf('%s%s/%s/fmap_run-%s/', P.out, subj, ses, run); % per-run copy -> parallel jobs don't collide
    if ~exist(outFunc,'dir'), mkdir(outFunc); end
    if ~exist(outFmap,'dir'), mkdir(outFmap); end

    finalFile = [outFunc 'au' base '.nii'];
    if exist(finalFile,'file')
        fprintf('already done (%s), skipping\n', finalFile); return
    end

    % ---- which fieldmap? one per run (sub-XX_ses-XX_run-YY_*) or one shared
    fmapStem = [subj '_' ses];
    if exist([srcFmap fmapStem '_run-' run '_phasediff.nii.gz'],'file')
        fmapStem = [fmapStem '_run-' run];
    end
    fmapNames = {[fmapStem '_phasediff'], [fmapStem '_magnitude1']};

    % ---- decompress (keep raw .gz untouched) ----------------------------
    gunzipTo([srcFunc base '.nii.gz'], [outFunc base '.nii']);
    for ff = 1:numel(fmapNames)
        gunzipTo([srcFmap fmapNames{ff} '.nii.gz'], [outFmap fmapNames{ff} '.nii']);
    end

    % ---- acquisition parameters from the BIDS json ----------------------
    js        = jsondecode(fileread([srcFunc base '.json']));
    TR        = js.RepetitionTime;                 % s
    sliceTime = js.SliceTiming(:)' * 1000;         % ms (multiband: several slices share a time)
    fprintf('TR = %g s, %d slice times, ph-enc = %s\n', TR, numel(sliceTime), js.PhaseEncodingDirection)

    % ---- scans ----------------------------------------------------------
    epi      = [outFunc base '.nii'];
    nvols    = numel(spm_vol(epi));
    numSlice = spm_vol([epi ',1']).dim(3);
    assert(numSlice == numel(sliceTime), ...
        'Image has %d slices but json lists %d slice times', numSlice, numel(sliceTime));

    fMRI = cell(nvols,1);
    for cc = 1:nvols, fMRI{cc,1} = [epi ',' num2str(cc)]; end
    fprintf('%d volumes, %d slices\n', nvols, numSlice)

    phasemap     = [outFmap fmapNames{1} '.nii,1'];
    magnitudemap = [outFmap fmapNames{2} '.nii,1'];

    % ---- 1. calculate VDM ------------------------------------------------
    clear matlabbatch
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.data.presubphasemag.phase     = {phasemap};
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.data.presubphasemag.magnitude = {magnitudemap};
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.defaults.defaultsfile = {P.pm_defaults};
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.session.epi = fMRI(1);
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.matchvdm    = 1;
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.sessname    = 'session';
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.writeunwarped = 0;
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.anat      = '';
    matlabbatch{1}.spm.tools.fieldmap.calculatevdm.subj.matchanat = 0;
    spm_jobman('run', matlabbatch)

    % VDM written by FieldMap (name = vdm5_sc<phasediff>.nii)
    tmpv = dir([outFmap 'vdm5_*.nii']);
    assert(~isempty(tmpv), 'No VDM file found in %s', outFmap);
    VDM = [outFmap tmpv(1).name ',1'];
    fprintf('Using VDM: %s\n', VDM)

    % ---- 2. realign & unwarp --------------------------------------------
    clear matlabbatch
    matlabbatch{1}.spm.spatial.realignunwarp.data.scans  = fMRI;
    matlabbatch{1}.spm.spatial.realignunwarp.data.pmscan = cellstr(VDM);
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.quality = 0.9;
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.sep     = 1;
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.fwhm    = 2;
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.rtm     = 0;
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.einterp = 4;
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.ewrap   = [0 0 0];
    matlabbatch{1}.spm.spatial.realignunwarp.eoptions.weight  = '';
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.basfcn   = [12 12];
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.regorder = 1;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.lambda   = 100000;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.jm       = 0;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.fot      = [4 5];
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.sot      = [];
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.uwfwhm   = 4;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.rem      = 1;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.noi      = 5;
    matlabbatch{1}.spm.spatial.realignunwarp.uweoptions.expround = 'Average';
    matlabbatch{1}.spm.spatial.realignunwarp.uwroptions.uwwhich  = [2 1];
    matlabbatch{1}.spm.spatial.realignunwarp.uwroptions.rinterp  = 4;
    matlabbatch{1}.spm.spatial.realignunwarp.uwroptions.wrap     = [0 0 0];
    matlabbatch{1}.spm.spatial.realignunwarp.uwroptions.mask     = 1;
    matlabbatch{1}.spm.spatial.realignunwarp.uwroptions.prefix   = 'u';
    spm_jobman('run', matlabbatch)

    % ---- 3. slice-timing correction (on the unwarped images) ------------
    uepi = [outFunc 'u' base '.nii'];
    fMRI = cell(nvols,1);
    for cc = 1:nvols, fMRI{cc,1} = [uepi ',' num2str(cc)]; end

    clear matlabbatch
    matlabbatch{1}.spm.temporal.st.scans    = {fMRI};
    matlabbatch{1}.spm.temporal.st.nslices  = numSlice;
    matlabbatch{1}.spm.temporal.st.tr       = TR;
    matlabbatch{1}.spm.temporal.st.ta       = TR - (TR/numSlice);
    matlabbatch{1}.spm.temporal.st.so       = sliceTime;   % slice times in ms (from json)
    matlabbatch{1}.spm.temporal.st.refslice = P.refSlice;  % ms
    matlabbatch{1}.spm.temporal.st.prefix   = 'a';
    spm_jobman('run', matlabbatch)

    fprintf('\nDONE %s -> %s\n', base, finalFile)
end

function gunzipTo(src, dst)
% decompress src (.nii.gz) to dst (.nii) without touching src; skip if done
    if exist(dst,'file'), fprintf('exists, skipping: %s\n', dst); return; end
    assert(exist(src,'file')==2, 'Missing input: %s', src);
    tmp = [dst '.part'];
    st = system(sprintf('gzip -dc "%s" > "%s"', src, tmp));
    assert(st==0, 'gunzip failed for %s', src);
    movefile(tmp, dst);
end
