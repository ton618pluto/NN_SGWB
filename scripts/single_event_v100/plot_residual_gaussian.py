"""Residual histograms with a standard-normal reference; edit settings below."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
DENOISED_ROOT = EVENT_DIR / 'denoised_comparison'
OUTPUT_DIR = EVENT_DIR / 'residual_gaussian'
NOISE_AMPLITUDE_FACTOR = 0.1
OFFSOURCE_PADDING_SECONDS = 4.0
EDGE_EXCLUSION_SECONDS = 16.0
BINS = 120
DPI = 300


def bandpass(values, fs, fmin, fmax):
    frequencies = np.fft.rfftfreq(len(values), 1/fs)
    spectrum = np.fft.rfft(values)
    spectrum[(frequencies < fmin) | (frequencies > fmax)] = 0
    return np.fft.irfft(spectrum, n=len(values))


def residual_statistics(values):
    mean, std = float(np.mean(values)), float(np.std(values))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('Residual has invalid or zero standard deviation')
    z = (values-mean)/std
    return z, dict(mean_strain=mean, std_strain=std,
                   rms_strain=float(np.sqrt(np.mean(values**2))),
                   skewness=float(np.mean(z**3)), excess_kurtosis=float(np.mean(z**4)-3),
                   fraction_abs_z_gt_3=float(np.mean(abs(z)>3)),
                   fraction_abs_z_gt_5=float(np.mean(abs(z)>5)), sample_count=len(values))


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from gwpy.timeseries import TimeSeries

    def load(path):
        return json.loads(path.read_text(encoding='utf-8'))

    config = load(EVENT_DIR/'bilby_analysis_config.json')
    short = load(EVENT_DIR/'short_event/bilby_analysis_config.json')
    truth = load(EVENT_DIR/config['injection_parameters_file'])
    if load(DENOISED_ROOT/'short_event/injection_parameters.json') != truth:
        raise ValueError('Denoised data belongs to a different injected event')
    metadata = load(DENOISED_ROOT/'denoising_metadata.json')
    fs, epoch = config['sampling_frequency'], config['start_time']
    n = round(fs*config['duration'])
    start = round((short['start_time']-epoch)*fs)
    end = start+round(short['duration']*fs)
    if not 0 <= start < end <= n or metadata['parent_sample_bounds'] != [start, end]:
        raise ValueError('Invalid or inconsistent event window')
    if not 0 < NOISE_AMPLITUDE_FACTOR <= 1 or min(EDGE_EXCLUSION_SECONDS, OFFSOURCE_PADDING_SECONDS) < 0:
        raise ValueError('Invalid noise factor or exclusion settings')
    args = metadata['checkpoint_args']
    if args['fs'] != fs or args['segment_sec'] != config['duration']:
        raise ValueError('Checkpoint sampling metadata disagrees with data')
    asd = np.loadtxt(EVENT_DIR/config['asd_file'])
    fmin = max(config['minimum_frequency'], args['fmin'], asd[0, 0])
    fmax = min(config['maximum_frequency'], args['fmax'], asd[-1, 0], fs/2)
    if not 0 < fmin < fmax:
        raise ValueError('No common analysis band')
    edge, pad = round(EDGE_EXCLUSION_SECONDS*fs), round(OFFSOURCE_PADDING_SECONDS*fs)
    regions = [(a, b) for a, b in [(edge, max(edge, start-pad)),
                                  (min(n-edge, end+pad), n-edge)] if b > a]
    if not regions:
        raise ValueError('No off-source samples available')
    scopes = ['offsource', 'event_window']
    figures = {s: plt.subplots(len(config['detectors']), 3,
               figsize=(15, 4*len(config['detectors'])), squeeze=False) for s in scopes}
    amplitude_fig, amplitude_axes = plt.subplots(len(config['detectors']), 1,
               figsize=(9, 4*len(config['detectors'])), squeeze=False)
    rows, colors = [], ['#4C9AC4', '#B75D1D', '#4A9E68']
    labels = ['Original', f'Noise amplitude x {NOISE_AMPLITUDE_FACTOR:g}', 'Denoised']

    def read(path, d):
        ts = TimeSeries.read(str(path), channel=config['channels'][d])
        if (len(ts) != n or float(ts.sample_rate.value) != fs
                or abs(float(ts.t0.value)-epoch) > min(1e-6, .01/fs)
                or not np.isfinite(ts.value).all()):
            raise ValueError(f'Invalid GWF: {path}')
        return np.asarray(ts.value, dtype=float)

    for i, d in enumerate(config['detectors']):
        h = read(EVENT_DIR/f'signal/{d}/{d}-single-event-2048s.gwf', d)
        original = read(EVENT_DIR/config['gwf_files'][d], d)
        denoised = read(DENOISED_ROOT/'full_frame'/d/f'{d}-denoised.gwf', d)
        noise = original-h
        residuals = [bandpass(noise, fs, fmin, fmax),
                     bandpass(NOISE_AMPLITUDE_FACTOR*noise, fs, fmin, fmax),
                     bandpass(denoised-h, fs, fmin, fmax)]
        for scope in scopes:
            samples = ([np.concatenate([r[a:b] for a, b in regions]) for r in residuals]
                       if scope == 'offsource' else [r[start:end] for r in residuals])
            original_std = float(np.std(samples[0]))
            if original_std <= 0:
                raise ValueError('Original residual has zero variance')
            for j, values in enumerate(samples):
                z, stats = residual_statistics(values)
                ratio = stats['std_strain']/original_std
                rows.append(dict(scope=scope, detector=d,
                    case=['original', 'reduced_noise', 'denoised'][j],
                    std_ratio_to_original=ratio, **stats))
                ax = figures[scope][1][i, j]
                limit = max(8., float(np.ceil(np.max(abs(z)))))
                ax.hist(z, bins=BINS, range=(-limit, limit), density=True,
                        color=colors[j], alpha=.75, label='standardized residual')
                grid = np.linspace(-limit, limit, 1500)
                ax.plot(grid, np.exp(-grid**2/2)/np.sqrt(2*np.pi),
                        color='#E58A18', lw=1.5, label='standard normal')
                ax.set(yscale='log', ylim=(1e-6, 1), xlim=(-limit, limit),
                       title=f'{d}: {labels[j]}', xlabel='z = (residual - mean) / std',
                       ylabel='density (log scale)')
                ax.grid(alpha=.3)
                text = chr(10).join([f'std = {stats["std_strain"]:.3e} strain', f'std / original = {ratio:.4f}'])
                ax.text(.03, .03, text, transform=ax.transAxes, fontsize=9,
                        bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
                ax.legend(fontsize=8, loc='upper right')
                if scope == 'offsource':
                    amplitude_axes[i, 0].hist(values/original_std, bins=BINS, density=True,
                        histtype='step', linewidth=1.4, color=colors[j], label=labels[j])
                print(f'{scope} {d} {labels[j]}: std={stats["std_strain"]:.6e}, ratio={ratio:.6f}', flush=True)
        ax = amplitude_axes[i, 0]
        ax.set(yscale='log', xlabel='off-source residual / ORIGINAL off-source std (common scale)',
               ylabel='density (log scale)', title=f'{d}: residual amplitude comparison')
        ax.grid(alpha=.3)
        ax.legend()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for scope, (fig, axes) in figures.items():
        definition = ('Off-source: residual noise' if scope == 'offsource'
                      else 'Event-window: data - truth (includes signal reconstruction error)')
        fig.suptitle(f'{definition}; {fmin:g}--{fmax:g} Hz; each panel standardized independently', fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .95))
        fig.savefig(OUTPUT_DIR/f'residual_gaussian_{scope}.png', dpi=DPI)
        fig.savefig(OUTPUT_DIR/f'residual_gaussian_{scope}.pdf')
        plt.close(fig)
    amplitude_fig.tight_layout()
    amplitude_fig.savefig(OUTPUT_DIR/'residual_amplitude_comparison.png', dpi=DPI)
    amplitude_fig.savefig(OUTPUT_DIR/'residual_amplitude_comparison.pdf')
    plt.close(amplitude_fig)
    with (OUTPUT_DIR/'residual_statistics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(band_hz=[float(fmin), float(fmax)], sampling_frequency=fs,
        noise_amplitude_factor=NOISE_AMPLITUDE_FACTOR, offsource_sample_regions=regions,
        event_sample_bounds=[start, end], statistics=rows,
        residual_definition='Common-band data minus injected truth; event-window residual also includes signal distortion.',
        note='Individual standardization removes scale differences. Gaussian marginals alone do not establish signal preservation, whiteness or 10x noise suppression. Use std ratios and the common-amplitude plot; ideal ratio is 0.1.')
    (OUTPUT_DIR/'residual_statistics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Saved residual figures and statistics: {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
