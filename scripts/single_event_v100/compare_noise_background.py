"""Single-frame noise background diagnostic; no Bilby sampling or CLI arguments.

Run after run_pipeline.py. Model processes n and h+n with the same weights.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import compare_event_snrs as snr

HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
OUTPUT_DIR = EVENT_DIR / 'noise_background'
CHECKPOINT = next((p for p in [HERE.parent / 'best.pt', HERE.parent.parent / 'best.pt']
                   if p.is_file()), HERE.parent / 'best.pt')
DEVICE = 'auto'
NOISE_AMPLITUDE_FACTOR = 0.1
PSD_TRAIN_FRACTION = 0.35  # Earlier off-source noise fits PSD; later noise is scored.
PSD_FFT_SECONDS = 8.0
EDGE_EXCLUSION_SECONDS = 16.0
OFFSOURCE_PADDING_SECONDS = 4.0
PEAK_SEARCH_SECONDS = 0.1
TAPER_ALPHA = 0.02
BACKGROUND_STRIDE_SECONDS = None  # Auto: short event duration + search width.
TARGET_BACKGROUND_FRACTION = 0.05  # Exploratory fixed-window threshold.
CASES = ('original', 'reduced_noise', 'denoised')


def background_windows(n, start, end, train_end, half_search, edge, pad, stride):
    """Common lag windows; shifted physical template stays in held-out data."""
    if stride < end - start + 2 * half_search + 1:
        raise ValueError('Background stride must cover short template plus search width')
    low = max(edge, train_end) - start + half_search
    high = n - edge - end - half_search
    result = []
    for lag in range(low, high + 1, stride):
        a, b = start + lag - half_search, end + lag + half_search
        if a < end + pad and b > start - pad:
            continue
        result.append(lag)
    if not result:
        raise ValueError('No safe background windows; reduce PSD_TRAIN_FRACTION or use a longer frame')
    return np.asarray(result, dtype=int)


def window_peaks(network, centers, half_search):
    peaks, offsets = [], []
    delta = np.arange(-half_search, half_search + 1, dtype=int)
    for center in centers:
        values = network[(center + delta) % len(network)]
        best = int(np.argmax(values))
        peaks.append(float(values[best]))
        offsets.append(int(delta[best]))
    return np.asarray(peaks), np.asarray(offsets)


def summarize_background(event_score, background, target_fraction):
    background = np.asarray(background, dtype=float)
    if (background.ndim != 1 or not len(background) or not np.isfinite(background).all()
            or not np.isfinite(event_score) or not 0 < target_fraction < 1):
        raise ValueError('Invalid background scores or target fraction')
    count = int(np.count_nonzero(background >= event_score))
    threshold = float(np.quantile(background, 1 - target_fraction, method='higher'))
    return dict(background_windows=len(background), background_ge_event=count,
                empirical_exceedance_fraction=count / len(background),
                plus_one_rank_fraction=(count + 1) / (len(background) + 1),
                background_threshold=threshold,
                observed_fraction_above_threshold=float(np.mean(background > threshold)),
                event_above_threshold=bool(event_score > threshold))


def infer_full_frame(model, raw, whitening, args, device):
    import torch
    from denoiser_model import robust_rms
    xw = whitening.transform_np(raw)
    scale = robust_rms(xw, axis=-1, keepdims=True, eps=1e-6)
    normalized = xw / scale
    xin = torch.from_numpy(normalized[None]).to(device).float()
    with torch.inference_mode():
        output = model(xin).cpu().numpy()[0]
    if output.shape != raw.shape or not np.isfinite(output).all():
        raise ValueError('Invalid full-frame model output')
    target = args['prediction_target']
    if target in ('signal', 'partial_signal'):
        restored = output / float(args['target_gain'])
    elif target == 'partial_clean':
        alpha = float(args['residual_noise_alpha'])
        restored = alpha * normalized + (1 - alpha) * output / float(args['clean_target_gain'])
    elif target == 'noise_subtract':
        restored = normalized - output
    else:
        raise ValueError(f'Unsupported prediction_target: {target}')
    result = whitening.inverse_np(restored * scale).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite restored model output')
    return result


def plot_background(output_dir, scores, reports, target_fraction):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ('#3567a6', '#d58b25', '#29936c')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    for ax, case, color in zip(axes, CASES, colors):
        values, row = scores[case], reports[case]
        ax.hist(values, bins=min(25, max(5, int(np.sqrt(len(values))))),
                density=True, alpha=.65, color=color, label='Noise-only window peaks')
        ax.axvline(row['event_network_snr'], color='#bd3434', lw=1.8, label='Event peak')
        ax.axvline(row['background_threshold'], color='black', ls='--', lw=1,
                   label=f'{1-target_fraction:.0%} background quantile')
        ax.set(title=case, xlabel='Network matched-filter statistic', ylabel='Density')
        ax.text(.03, .95, f"background >= event: {row['background_ge_event']}/{row['background_windows']}",
                transform=ax.transAxes, va='top', fontsize=9)
        ax.legend(fontsize=8, loc='upper right', bbox_to_anchor=(1, .87))
    fig.suptitle('Same event and search width; PSD fitted on separate earlier noise data')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output_dir / f'background_histograms.{suffix}', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.8, 5))
    for case, color in zip(CASES, colors):
        ordered = np.sort(scores[case])
        tail = (len(ordered) - np.arange(len(ordered))) / len(ordered)
        ax.step(ordered, tail, where='pre', color=color, label=case)
        ax.axvline(reports[case]['event_network_snr'], color=color, ls=':', alpha=.8)
    ax.axhline(target_fraction, color='black', ls='--', lw=1)
    ax.set(yscale='log', xlabel='Network matched-filter statistic',
           ylabel='Fraction of background windows at or above statistic',
           title='Empirical single-frame noise tails; dotted lines = event peaks')
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(output_dir / f'background_survival.{suffix}', dpi=180)
    plt.close(fig)


def main():
    import torch
    from gwpy.timeseries import TimeSeries
    from denoiser_model import WaveUNetDenoiser, FixedASDWhitening, PreprocessConfig
    if (not 0 < NOISE_AMPLITUDE_FACTOR <= 1 or not 0 < PSD_TRAIN_FRACTION < 1
            or not 0 < TARGET_BACKGROUND_FRACTION < 1 or PEAK_SEARCH_SECONDS < 0
            or EDGE_EXCLUSION_SECONDS < 0 or OFFSOURCE_PADDING_SECONDS < 0
            or not 0 <= TAPER_ALPHA <= 1):
        raise ValueError('Invalid background settings')
    for name in ('PSD_FFT_SECONDS', 'EDGE_EXCLUSION_SECONDS',
                 'OFFSOURCE_PADDING_SECONDS', 'TAPER_ALPHA'):
        setattr(snr, name, globals()[name])
    config = json.loads((EVENT_DIR / 'bilby_analysis_config.json').read_text(encoding='utf-8'))
    short = json.loads((EVENT_DIR / 'short_event/bilby_analysis_config.json').read_text(encoding='utf-8'))
    truth = json.loads((EVENT_DIR / config['injection_parameters_file']).read_text(encoding='utf-8'))
    fs, epoch = config['sampling_frequency'], config['start_time']
    n = round(config['duration'] * fs)
    start = round((short['start_time'] - epoch) * fs)
    end = start + round(short['duration'] * fs)
    half = round(PEAK_SEARCH_SECONDS * fs)
    edge = int(np.ceil(max(EDGE_EXCLUSION_SECONDS, TAPER_ALPHA * config['duration'] / 2) * fs))
    if not edge + half <= start < end <= n - edge - half:
        raise ValueError('Event or its search window overlaps the frame edge/taper')
    if config['detectors'] != ['H1', 'L1']:
        raise ValueError('Model requires H1, L1 channel order')
    if not start / fs <= truth['geocent_time'] - epoch < end / fs:
        raise ValueError('Event coalescence time lies outside the short segment')
    train_end = round(PSD_TRAIN_FRACTION * n)
    pad = int(np.ceil(OFFSOURCE_PADDING_SECONDS * fs))
    train_regions = [(max(a, edge), min(b, train_end))
                     for a, b in snr.offsource_regions(n, fs, start, end)
                     if min(b, train_end) > max(a, edge)]
    stride = (end - start + 2 * half + 1 if BACKGROUND_STRIDE_SECONDS is None
              else int(round(BACKGROUND_STRIDE_SECONDS * fs)))
    centers = background_windows(n, start, end, train_end, half, edge, pad, stride)

    def read(path, detector):
        ts = TimeSeries.read(str(path), channel=config['channels'][detector])
        if (len(ts) != n or float(ts.sample_rate.value) != fs
                or abs(float(ts.t0.value) - epoch) > min(1e-6, .01/fs)
                or not np.isfinite(ts.value).all()):
            raise ValueError(f'Invalid or misaligned GWF: {path}')
        return np.asarray(ts.value, dtype=np.float64)

    signal = np.asarray([read(EVENT_DIR / f'signal/{d}/{d}-single-event-2048s.gwf', d)
                         for d in config['detectors']])
    mixture = np.asarray([read(EVENT_DIR / config['gwf_files'][d], d) for d in config['detectors']])
    noise = mixture - signal
    digest = hashlib.sha256()
    with CHECKPOINT.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    ckpt = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=True)
    args = ckpt['args']
    if args['fs'] != fs or args['segment_sec'] != config['duration']:
        raise ValueError('Checkpoint sample rate/duration does not match data')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE)
    model = WaveUNetDenoiser(in_ch=2, out_ch=2, base=args['base_channels'],
                            depth=args['depth'], kernel=args['kernel_size'], use_lstm=args['use_lstm'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    whitening = FixedASDWhitening(str(EVENT_DIR / config['asd_file']), PreprocessConfig(
        fs=int(fs), fmin=args['fmin'], fmax=args['fmax'], use_whitening=args['use_whitening']))
    print(f'[1/3] Full-frame noise-only inference on {device}', flush=True)
    processed_noise = infer_full_frame(model, noise, whitening, args, device)
    print('[2/3] Full-frame signal+noise inference with identical weights', flush=True)
    processed_mixture = infer_full_frame(model, mixture, whitening, args, device)
    del model, ckpt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    asd = np.loadtxt(EVENT_DIR / config['asd_file'])
    fmin = max(config['minimum_frequency'], float(args['fmin']), float(asd[0, 0]))
    fmax = min(config['maximum_frequency'], float(args['fmax']), float(asd[-1, 0]), fs / 2)
    if not 0 < fmin < fmax:
        raise ValueError('No common frequency band')
    networks = {case: [np.zeros(n), np.zeros(n)] for case in CASES}
    psd_archive, norms = {}, {}
    for i, detector in enumerate(config['detectors']):
        pairs = [(noise[i], mixture[i]),
                 (NOISE_AMPLITUDE_FACTOR * noise[i], signal[i] + NOISE_AMPLITUDE_FACTOR * noise[i]),
                 (processed_noise[i], processed_mixture[i])]
        for case, (background, event_data) in zip(CASES, pairs):
            pf, psd, count = snr.estimate_psd(background, fs, train_regions)
            for j, data in enumerate((background, event_data)):
                rho, norm = snr.matched_filter(signal[i], data, fs, pf, psd, fmin, fmax)
                networks[case][j] += abs(rho) ** 2
            psd_archive[f'{case}_{detector}_psd'] = psd
            norms[f'{case}_{detector}'] = dict(template_norm=norm, welch_segments=count)
        print(f'[3/3] Matched filtering finished: {detector}', flush=True)
    scores, reports, rows = {}, {}, []
    for case in CASES:
        background, event = (np.sqrt(v) for v in networks[case])
        scores[case], offsets = window_peaks(background, centers, half)
        event_peak, event_offset = window_peaks(event, [0], half)
        reports[case] = dict(case=case, event_network_snr=float(event_peak[0]),
                            event_peak_lag_seconds=float(event_offset[0] / fs),
                            **summarize_background(event_peak[0], scores[case], TARGET_BACKGROUND_FRACTION))
        for center, offset, score in zip(centers, offsets, scores[case]):
            rows.append(dict(case=case, window_center_time=truth['geocent_time'] + center / fs,
                             peak_time=truth['geocent_time'] + (center + offset) / fs, network_snr=float(score)))
        r = reports[case]
        print(f"{case}: event={r['event_network_snr']:.6f}; background >= event: "
              f"{r['background_ge_event']}/{r['background_windows']}; "
              f"threshold={r['background_threshold']:.6f}", flush=True)
    scaling_error = float(np.max(abs(scores['original'] - scores['reduced_noise'])))
    if not np.allclose(scores['original'], scores['reduced_noise'], rtol=1e-8, atol=1e-8):
        raise RuntimeError('Normalized original/reduced pure-noise backgrounds should agree')
    report = dict(band_hz=[fmin, fmax], sampling_frequency=fs,
        checkpoint=str(CHECKPOINT.resolve()), checkpoint_sha256=digest.hexdigest(), checkpoint_args=args,
        injection_parameters=truth, noise_amplitude_factor=NOISE_AMPLITUDE_FACTOR,
        psd_train_sample_regions=train_regions, background_stride_seconds=stride/fs,
        short_event_sample_bounds=[start, end], peak_search_seconds=PEAK_SEARCH_SECONDS,
        edge_exclusion_samples=edge, offsource_padding_seconds=OFFSOURCE_PADDING_SECONDS,
        psd_fft_seconds=PSD_FFT_SECONDS, taper_alpha=TAPER_ALPHA,
        target_background_fraction=TARGET_BACKGROUND_FRACTION, results=reports, template_diagnostics=norms,
        original_reduced_background_max_difference=scaling_error,
        method='Known original detector templates; phase-maximized complex matched filter; '
               'incoherent network magnitude at common lag. Each case uses its own pure-noise '
               'training PSD for both event and held-out noise scoring.',
        note='Event scores are recomputed with separate earlier pure-noise PSD, so they may differ '
             'from compare_event_snrs.py. Model processes n and h+n separately in full frames. '
             'Model(h+n) is never replaced by h+model(n).',
        limitations='One fixed template, one event and one shared noise realization. '
                    'Shifted physical-template windows do not overlap, but FFT tails and full-frame '
                    'nonlinear model context can correlate scores. PSD/time split is not independent '
                    'model realizations. Fractions and thresholds are exploratory, not calibrated '
                    'p-values, FAR per year, or detection efficiency. Zero exceedances does not '
                    'imply zero false positives; plus-one fraction is only a descriptive rank.')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'background_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for filename, records in [('background_summary.csv', list(reports.values())), ('background_peaks.csv', rows)]:
        with (OUTPUT_DIR / filename).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    np.savez_compressed(OUTPUT_DIR / 'background_statistics.npz',
                        frequency_hz=pf, center_lag_seconds=centers/fs, **psd_archive,
                        **{f'{case}_window_peaks': values for case, values in scores.items()})
    plot_background(OUTPUT_DIR, scores, reports, TARGET_BACKGROUND_FRACTION)
    print(f'Background diagnostic saved: {OUTPUT_DIR}', flush=True)
    print('Single-frame diagnostic only; no annual FAR or detection efficiency inferred.', flush=True)


if __name__ == '__main__':
    main()
