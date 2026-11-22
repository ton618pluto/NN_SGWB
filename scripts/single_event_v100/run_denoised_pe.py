"""Full-frame neural inference -> identical event crop -> exploratory Bilby PE."""
from pathlib import Path
import json
import shutil
import numpy as np

# ==================== Edit configuration here ====================
HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
# Prefer best.pt beside this folder; also support the project root.
CHECKPOINT = next((p for p in [HERE.parent / 'best.pt', HERE.parent.parent / 'best.pt']
                   if p.is_file()), HERE.parent / 'best.pt')
OUTPUT_ROOT = EVENT_DIR / 'denoised_comparison'
DEVICE = 'auto'  # auto / cpu / cuda
RUN_PE = True
NLIVE = 500
DLOGZ = .5
NPOOL = 4
# Original ASD deliberately retained for a fixed-likelihood comparison.
# This is NOT a calibrated posterior for nonlinear denoised data.
# ================================================================


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f'Output exists: {OUTPUT_ROOT}. Resume PE with run_denoised_bilby_only.py')
    import torch
    from gwpy.timeseries import TimeSeries
    from denoiser_model import WaveUNetDenoiser, FixedASDWhitening, PreprocessConfig, robust_rms
    config = json.loads((EVENT_DIR / 'bilby_analysis_config.json').read_text(encoding='utf-8'))
    short = EVENT_DIR / 'short_event'
    short_config = json.loads((short / 'bilby_analysis_config.json').read_text(encoding='utf-8'))
    fs, epoch = config['sampling_frequency'], config['start_time']
    n = round(config['duration'] * fs)
    start = round((short_config['start_time']-epoch)*fs)
    end = start + round(short_config['duration']*fs)
    if not 0 <= start < end <= n:
        raise ValueError('Original short event is outside the full frame')
    # weights_only loads the state dict and primitive checkpoint metadata.
    ckpt = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=True)
    args = ckpt['args']
    if fs != args['fs'] or config['duration'] != args['segment_sec']:
        raise ValueError(f'Checkpoint expects {args["fs"]}Hz and {args["segment_sec"]}s; no silent resampling')
    if config['detectors'] != ['H1', 'L1']:
        raise ValueError('Checkpoint channel order must be H1, L1')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE)
    model = WaveUNetDenoiser(in_ch=2, out_ch=2, base=args['base_channels'],
                            depth=args['depth'], kernel=args['kernel_size'], use_lstm=args['use_lstm'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    raw = []
    for d in config['detectors']:
        ts = TimeSeries.read(str(EVENT_DIR / config['gwf_files'][d]), channel=config['channels'][d])
        if (len(ts) != n or float(ts.sample_rate.value) != fs or
                abs(float(ts.t0.value)-epoch) > min(1e-6,.01/fs)):
            raise ValueError(f'{d}: inconsistent full-frame metadata')
        raw.append(ts.value)
    raw = np.asarray(raw, dtype=np.float64)
    whitening = FixedASDWhitening(str(EVENT_DIR / config['asd_file']), PreprocessConfig(
        fs=int(fs), fmin=args['fmin'], fmax=args['fmax'], use_whitening=args['use_whitening']))
    xw = whitening.transform_np(raw)
    scale = robust_rms(xw, axis=-1, keepdims=True, eps=1e-6)
    xin = torch.from_numpy((xw / scale)[None]).to(device).float()
    print(f'Full-frame inference: {device}, shape={tuple(xin.shape)}, target={args["prediction_target"]}', flush=True)
    # Do not split into smaller windows: GroupNorm and bidirectional LSTM
    # depend on full-window context. CUDA OOM should be fixed by device memory.
    with torch.inference_mode():
        output = model(xin).cpu().numpy()[0]
    if output.shape != raw.shape or not np.isfinite(output).all():
        raise ValueError('Invalid model output')
    target = args['prediction_target']
    if target in ('signal', 'partial_signal'):
        predicted_norm = output / float(args['target_gain'])
    elif target == 'partial_clean':
        alpha = float(args['residual_noise_alpha'])
        predicted_norm = alpha * (xw/scale) + (1-alpha)*output/float(args['clean_target_gain'])
    elif target == 'noise_subtract':
        predicted_norm = xw/scale - output
    else:
        raise ValueError(f'Unsupported prediction_target: {target}')
    denoised = whitening.inverse_np(predicted_norm * scale).astype(np.float64)
    # Outside trained frequency band remains zero. No arbitrary postmix/gain.
    bundle = OUTPUT_ROOT / 'short_event'
    full_dir = OUTPUT_ROOT / 'full_frame'
    # Reusing PE checkpoints must never silently replace the processed data.
    if OUTPUT_ROOT.exists():
        raise FileExistsError(f'Choose a new OUTPUT_ROOT, or run run_denoised_bilby_only.py to resume PE: {OUTPUT_ROOT}')
    bundle.mkdir(parents=True)
    for i,d in enumerate(config['detectors']):
        for folder, values, t0 in [(full_dir,denoised[i],epoch),
                                   (bundle,denoised[i,start:end],short_config['start_time'])]:
            target_dir = folder / d
            target_dir.mkdir(parents=True)
            path = target_dir / f'{d}-denoised.gwf'
            TimeSeries(values,sample_rate=fs,t0=t0,unit='strain',channel=config['channels'][d]).write(str(path),format='gwf')
            check = TimeSeries.read(str(path),channel=config['channels'][d])
            if (len(check)!=len(values) or abs(float(check.t0.value)-t0)>min(1e-6,.01/fs)
                    or not np.allclose(check.value,values,rtol=1e-7,atol=max(np.max(np.abs(values)),1e-300)*1e-12)):
                raise RuntimeError(f'GWF verification failed: {path}')
    # Compare on trained 20--512 Hz band; zero-filled out-of-band bins must
    # never be treated as observations in the PE likelihood.
    short_config.update(
        minimum_frequency=max(short_config['minimum_frequency'],float(args['fmin'])),
        maximum_frequency=min(short_config['maximum_frequency'],float(args['fmax'])),
        asd_file='noise_asd.txt',injection_parameters_file='injection_parameters.json',
        gwf_files={d:f'{d}/{d}-denoised.gwf' for d in config['detectors']})
    (bundle/'bilby_analysis_config.json').write_text(json.dumps(short_config,indent=2),encoding='utf-8')
    for filename in ['noise_asd.txt','injection_parameters.json','selected_event.json']:
        shutil.copyfile(short/filename,bundle/filename)
    metadata = dict(checkpoint=str(CHECKPOINT.resolve()),checkpoint_args=args,
                    torch_version=torch.__version__,device=str(device),
                    full_frame_samples=n,parent_sample_bounds=[start,end],
                    preprocessing='checkpoint bandpass, fixed-ASD whitening, per-channel RMS normalization',
                    output='target-dependent gain restoration, inverse whitening; no postmix',
                    likelihood_warning='Exploratory fixed-original-ASD likelihood. Nonlinear denoising changes noise and signal; posterior coverage is not calibrated.',
                    comparison_warning='Original PE used a wider frequency band. Compare calibrated accuracy only after matched-band original-data rerun.')
    (OUTPUT_ROOT/'denoising_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Denoised full frame and identical event crop saved: {OUTPUT_ROOT}',flush=True)
    del model, xin, output
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if RUN_PE:
        import run_bilby_pe as pe
        pe.EVENT_DIR=bundle
        pe.OUTPUT_DIR=bundle/'bilby_pe_dynesty30'
        pe.LABEL='denoised_exploratory'
        pe.NLIVE,pe.DLOGZ,pe.NPOOL=NLIVE,DLOGZ,NPOOL
        pe.main()


if __name__ == '__main__':
    main()
