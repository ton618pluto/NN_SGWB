"""Plot the selected injection, noisy data and existing model output. No CLI."""
from pathlib import Path
import json
import numpy as np

# ==================== 在这里修改参数，直接运行本文件 ====================
HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
DENOISED_ROOT = EVENT_DIR / 'denoised_comparison'
OUTPUT_DIR = EVENT_DIR / 'waveform_plots'
ZOOM_BEFORE_SECONDS = 1.0
ZOOM_AFTER_SECONDS = 0.3
OVERVIEW_BINS = 3000
DPI = 200
AXIS_TAIL_ENERGY_FRACTION = 0.001  # 每端忽略0.1%能量，仅用于显示范围。
AXIS_PADDING_SECONDS = 0.1
MIN_AXIS_DURATION_SECONDS = 0.5
# 只读取已有结果，不重新生成数据、不运行模型或参数估计；重复运行会更新图片。
# =====================================================================


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def bandpass(values, fs, fmin, fmax):
    """Filter the complete frame before cropping, matching existing diagnostics."""
    freq = np.fft.rfftfreq(len(values), 1 / fs)
    spectrum = np.fft.rfft(values)
    spectrum[(freq < fmin) | (freq > fmax)] = 0
    return np.fft.irfft(spectrum, n=len(values))


def draw_panel(ax, values, start, end, fs, tc_offset, color, overview):
    values = values[start:end]
    if overview and len(values) > OVERVIEW_BINS * 2:
        # Min/max envelopes preserve short transients that simple decimation misses.
        step = int(np.ceil(len(values) / OVERVIEW_BINS))
        offsets = np.arange(0, len(values), step)
        lower = np.minimum.reduceat(values, offsets)
        upper = np.maximum.reduceat(values, offsets)
        times = (start + offsets) / fs - tc_offset
        ax.fill_between(times, lower, upper, step='post', color=color, alpha=.7)
    else:
        times = np.arange(start, end) / fs - tc_offset
        ax.plot(times, values, color=color, lw=.65)
    ax.axvline(0, color='black', ls=':', lw=.8)
    ax.grid(alpha=.2)
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))


def display_bounds(values, fs, bounds):
    """Find each trace's own display window inside the requested view."""
    start, end = bounds
    local = values[start:end]
    scale = float(np.max(np.abs(local)))
    if scale == 0:
        return start, end
    cumulative = np.cumsum((local / scale) ** 2)
    tail = AXIS_TAIL_ENERGY_FRACTION * cumulative[-1]
    lo = start + int(np.searchsorted(cumulative, tail))
    hi = start + int(np.searchsorted(cumulative, cumulative[-1] - tail)) + 1
    padding = int(np.ceil(AXIS_PADDING_SECONDS * fs))
    lo, hi = max(start, lo - padding), min(end, hi + padding)
    length = min(end - start, max(hi - lo, int(np.ceil(MIN_AXIS_DURATION_SECONDS * fs))))
    lo = min(max(start, lo - (length - (hi - lo)) // 2), end - length)
    return lo, lo + length


def plot_view(arrays, detectors, fs, tc_offset, bounds, title, path, overview=False):
    import matplotlib.pyplot as plt
    labels = ('Injected signal h', 'Original data h + n', 'Model output D(h + n)')
    colors = ('#315d9c', '#a35d24', '#23856b')
    fig, axes = plt.subplots(3, len(detectors), figsize=(13, 8),
                             sharex=False, sharey=False, squeeze=False)
    for col, detector in enumerate(detectors):
        # Each panel has independent limits; values remain in physical strain units.
        for row, (values, label, color) in enumerate(zip(arrays[detector], labels, colors)):
            start, end = display_bounds(values, fs, bounds)
            ax = axes[row, col]
            draw_panel(ax, values, start, end, fs, tc_offset, color, overview)
            peak = float(np.max(np.abs(values[start:end])))
            if peak > 0:
                ax.set_ylim(-1.08 * peak, 1.08 * peak)
            else:
                ax.set_ylim(-1e-24, 1e-24)
            suffix = ' (independent axes)'
            ax.set_title(f'{detector}: {label}{suffix}', fontsize=10)
            ax.set_ylabel('Strain')
            ax.set_xlim(start / fs - tc_offset, (end - 1) / fs - tc_offset)
            ax.set_xlabel('Time relative to geocentric coalescence [s]')
    fig.suptitle(title)
    fig.text(.5, .012, f'Independent axes: each trace shows its central {100 * (1 - 2 * AXIS_TAIL_ENERGY_FRACTION):g}% energy + padding within the view. '
             + ('Full-frame traces shown as min/max envelopes.' if overview else ''),
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f'Saved: {path}', flush=True)


def main():
    import matplotlib
    matplotlib.use('Agg')
    from gwpy.timeseries import TimeSeries

    if min(ZOOM_BEFORE_SECONDS, ZOOM_AFTER_SECONDS) <= 0 or OVERVIEW_BINS < 2:
        raise ValueError('Zoom durations must be positive; OVERVIEW_BINS must be >= 2')
    if (not 0 < AXIS_TAIL_ENERGY_FRACTION < .5 or AXIS_PADDING_SECONDS < 0
            or MIN_AXIS_DURATION_SECONDS <= 0):
        raise ValueError('Invalid independent-axis display settings')
    config = load_json(EVENT_DIR / 'bilby_analysis_config.json')
    short = load_json(EVENT_DIR / 'short_event/bilby_analysis_config.json')
    truth = load_json(EVENT_DIR / config['injection_parameters_file'])
    meta_path = DENOISED_ROOT / 'denoising_metadata.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'Generate model output first (e.g. compare_event_snrs.py): {meta_path}')
    meta = load_json(meta_path)
    if load_json(DENOISED_ROOT / 'short_event/injection_parameters.json') != truth:
        raise ValueError('Denoised output belongs to a different injection')
    fs, epoch = float(config['sampling_frequency']), float(config['start_time'])
    n = round(config['duration'] * fs)
    start = round((short['start_time'] - epoch) * fs)
    end = start + round(short['duration'] * fs)
    tc_offset = float(truth['geocent_time']) - epoch
    if not (0 <= start < end <= n and start <= tc_offset * fs < end):
        raise ValueError('Invalid short segment or coalescence time')
    if meta['parent_sample_bounds'] != [start, end]:
        raise ValueError('Denoised crop does not match original short segment')
    args = meta['checkpoint_args']
    if args['fs'] != fs or args['segment_sec'] != config['duration']:
        raise ValueError('Model and input sampling metadata differ')
    fmin, fmax = float(args['fmin']), float(args['fmax'])
    if not 0 < fmin < fmax <= fs / 2:
        raise ValueError('Invalid model frequency band')
    detectors = config['detectors']
    sources, arrays = {}, {}
    for detector in detectors:
        paths = [EVENT_DIR / f'signal/{detector}/{detector}-single-event-2048s.gwf',
                 EVENT_DIR / config['gwf_files'][detector],
                 DENOISED_ROOT / f'full_frame/{detector}/{detector}-denoised.gwf']
        values = []
        for path in paths:
            ts = TimeSeries.read(str(path), channel=config['channels'][detector])
            if (len(ts) != n or abs(float(ts.sample_rate.value) - fs) > fs * 1e-12
                    or abs(float(ts.t0.value) - epoch) > min(1e-6, .01 / fs)
                    or not np.isfinite(ts.value).all()):
                raise ValueError(f'Invalid or misaligned series: {path}')
            values.append(np.asarray(ts.value, dtype=np.float64))
        arrays[detector] = values
        sources[detector] = [str(p.resolve()) for p in paths]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_view(arrays, detectors, fs, tc_offset, (0, n),
              'Full frame: stored strain (model output has its trained frequency band)',
              OUTPUT_DIR / 'waveforms_full_frame.png', overview=True)
    plot_view(arrays, detectors, fs, tc_offset, (start, end),
              'Original short event: stored strain (frequency bands may differ)',
              OUTPUT_DIR / 'waveforms_short_event.png')
    zoom = (max(start, int(np.floor((tc_offset - ZOOM_BEFORE_SECONDS) * fs))),
            min(end, int(np.ceil((tc_offset + ZOOM_AFTER_SECONDS) * fs))))
    if zoom[1] - zoom[0] < 2:
        raise ValueError('Zoom contains fewer than two samples')
    for detector in detectors:
        arrays[detector] = [bandpass(v, fs, fmin, fmax) for v in arrays[detector]]
    for name, bounds in [('short_event', (start, end)), ('zoom', zoom)]:
        plot_view(arrays, detectors, fs, tc_offset, bounds,
                  f'Common-band comparison: {fmin:g}--{fmax:g} Hz',
                  OUTPUT_DIR / f'waveforms_{name}_common_band.png')
    (OUTPUT_DIR / 'plot_metadata.json').write_text(json.dumps(dict(
        sources=sources, sampling_frequency=fs, coalescence_time=truth['geocent_time'],
        short_sample_bounds=[start, end], zoom_sample_bounds=list(zoom),
        common_band_hz=[fmin, fmax],
        y_axis_scaling='Each panel uses independent limits; physical strain values are unchanged.',
        x_axis_scaling='Independent per trace: central energy interval plus padding, clipped to requested view.',
        axis_tail_energy_fraction=AXIS_TAIL_ENERGY_FRACTION,
        axis_padding_seconds=AXIS_PADDING_SECONDS,
        minimum_axis_duration_seconds=MIN_AXIS_DURATION_SECONDS,
        note='Stored-strain plots retain original bands. Common-band plots FFT-filter full '
             'frames before cropping. No whitening, amplitude normalization or time fitting.'
    ), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
