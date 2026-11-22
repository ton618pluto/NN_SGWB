"""Extract aligned short H1/L1 data around the selected injected event."""
from pathlib import Path
import json
import shutil
import numpy as np

# 直接运行时修改这里；完整流水线会自动调用同一个函数。
EVENT_DIR = Path(__file__).resolve().parent / 'runs/v100_single_event/single_event/pop00000_noise00001'
PADDING_SECONDS = 2.0
TAIL_ENERGY_FRACTION = 1e-6


def choose_bounds(signals, fs, tc_offset, padding, tail_fraction):
    if padding < 0 or not 0 < tail_fraction < .5:
        raise ValueError('Require padding >= 0 and 0 < tail_fraction < 0.5')
    n = len(signals[0])
    if not 0 <= tc_offset < n / fs:
        raise ValueError('Coalescence time must lie inside the frame')
    lows, highs = [int(tc_offset * fs)], [int(tc_offset * fs) + 1]
    for values in signals:
        if len(values) != n or not np.isfinite(values).all():
            raise ValueError('Signal arrays must be aligned and finite')
        scale = np.max(np.abs(values))
        if scale == 0:
            continue
        cumulative = np.cumsum((values / scale) ** 2)
        lows.append(int(np.searchsorted(cumulative, tail_fraction * cumulative[-1])))
        highs.append(min(n, int(np.searchsorted(cumulative, (1-tail_fraction) * cumulative[-1])) + 1))
    if len(lows) == 1:
        raise ValueError('Both detector signals are zero')
    lo = max(0, min(lows) - int(np.ceil(padding * fs)))
    hi = min(n, max(highs) + int(np.ceil(padding * fs)))
    seconds = 2 ** int(np.ceil(np.log2(max(1., (hi-lo)/fs))))
    length = int(round(seconds * fs))
    if length >= n:
        raise ValueError('Signal support requires the full frame; reduce padding or increase tail fraction')
    start = min(max(0, lo - (length - (hi-lo)) // 2), n-length)
    return start, start + length


def extract_segment(event_dir=EVENT_DIR, padding=PADDING_SECONDS, tail_fraction=TAIL_ENERGY_FRACTION):
    from gwpy.timeseries import TimeSeries
    event_dir = Path(event_dir)
    config = json.loads((event_dir / 'bilby_analysis_config.json').read_text(encoding='utf-8'))
    truth = json.loads((event_dir / config['injection_parameters_file']).read_text(encoding='utf-8'))
    fs, epoch = config['sampling_frequency'], config['start_time']
    series = {}
    for d in config['detectors']:
        for category, relative in [('signal', f'signal/{d}/{d}-single-event-2048s.gwf'),
                                   ('signal_plus_noise', config['gwf_files'][d])]:
            ts = TimeSeries.read(str(event_dir / relative), channel=config['channels'][d])
            if (len(ts) != round(config['duration']*fs) or float(ts.sample_rate.value) != fs
                    or float(ts.t0.value) != epoch or not np.isfinite(ts.value).all()):
                raise ValueError(f'Misaligned or invalid input: {relative}')
            series[category, d] = ts
    # Bound the physical waveform instead of using global FFT tail energy.
    # Frequency cutoffs leave small tails throughout the parent frame.
    import lal
    import lalsimulation as lalsim
    if padding < 0 or not 0 < tail_fraction < .5:
        raise ValueError('Invalid padding or energy diagnostic tolerance')
    if truth.get('a_1', 0) != 0 or truth.get('a_2', 0) != 0:
        raise ValueError('Duration rule expects this pipeline zero-spin injections')
    m1, m2 = truth['mass_1'] * lal.MSUN_SI, truth['mass_2'] * lal.MSUN_SI
    inspiral = float(lalsim.SimInspiralChirpTimeBound(config['minimum_frequency'], m1, m2, 0., 0.))
    final_spin = lalsim.SimInspiralFinalBlackHoleSpinBound(0., 0.)
    post = float(lalsim.SimInspiralMergeTimeBound(m1, m2) +
                 lalsim.SimInspiralRingdownTimeBound(m1 + m2, final_spin))
    if not np.isfinite([inspiral, post]).all() or min(inspiral, post) < 0:
        raise ValueError('Invalid LAL duration bounds')
    n = len(series['signal', config['detectors'][0]])
    tc = truth['geocent_time'] - epoch
    lo = int(np.floor((tc - 1.1 * inspiral - padding - .05) * fs))
    hi = int(np.ceil((tc + post + padding + .05) * fs))
    if lo < 0 or hi > n:
        raise ValueError('Physical event window exceeds parent frame; reduce padding or select another event')
    length = int(round(2 ** int(np.ceil(np.log2(max(1., (hi - lo) / fs)))) * fs))
    if length >= n:
        length = int(round(np.ceil((hi - lo) / fs) * fs))
    if length >= n:
        raise ValueError('Physical waveform requires the full parent frame')
    start = min(max(0, lo - (length - (hi - lo)) // 2), n - length)
    end = start + length
    retained = {}
    for d in config['detectors']:
        values = series['signal', d].value
        scale = np.max(np.abs(values))
        if scale == 0:
            retained[d] = None
        else:
            energy = (values / scale) ** 2
            retained[d] = float(energy[start:end].sum() / energy.sum())
            if retained[d] < 1 - 2 * tail_fraction:
                print(f'Note: {d} retained time-domain energy fraction={retained[d]:.8f}; inspect before PE')
    out = event_dir / 'short_event'
    # Preserve incomplete previous attempts and make rerunning this step easy.
    if out.exists():
        from datetime import datetime
        backup = out.with_name('short_event_previous_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        out.rename(backup)
        print(f'Previous output preserved: {backup}', flush=True)
    out.mkdir()
    new_epoch = epoch + start/fs
    for (category, d), ts in series.items():
        folder = out / category / d
        folder.mkdir(parents=True)
        path = folder / f'{d}-event-segment.gwf'
        values = ts.value[start:end]
        TimeSeries(values, sample_rate=fs, t0=new_epoch, unit='strain',
                   channel=config['channels'][d]).write(str(path), format='gwf')
        restored = TimeSeries.read(str(path), channel=config['channels'][d])
        time_error = abs(float(restored.t0.value) - new_epoch)
        rate_error = abs(float(restored.sample_rate.value) - fs)
        scale = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
        same_length = len(restored) == len(values)
        strain_ok = same_length and np.isfinite(restored.value).all() and np.allclose(
            restored.value, values, rtol=1e-7, atol=scale * 1e-12)
        # GWF epochs are stored with finite timestamp precision; allow at most
        # a microsecond and always less than one hundredth of a sample.
        time_tolerance = min(1e-6, .01 / fs)
        if not strain_ok or time_error > time_tolerance or rate_error > fs * 1e-12:
            relative_error = (float(np.max(np.abs(restored.value-values))) / scale
                              if same_length else None)
            raise RuntimeError(f'GWF roundtrip failed: {path}; samples={len(restored)}/{len(values)}, '
                               f'time_error={time_error:.12g}s (allowed {time_tolerance:.12g}s), '
                               f'rate_error={rate_error:.12g}Hz, max_strain_error/peak={relative_error}')
    config.update(duration=(end-start)/fs, start_time=new_epoch,
                  asd_file='noise_asd.txt', injection_parameters_file='injection_parameters.json',
                  gwf_files={d: f'signal_plus_noise/{d}/{d}-event-segment.gwf' for d in config['detectors']})
    (out / 'bilby_analysis_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (out / 'injection_parameters.json').write_text(json.dumps(truth, indent=2), encoding='utf-8')
    shutil.copyfile(event_dir / 'noise_asd.txt', out / 'noise_asd.txt')
    metadata = json.loads((event_dir / 'selected_event.json').read_text(encoding='utf-8'))
    metadata['segment'] = dict(start_time=new_epoch, duration_seconds=(end-start)/fs,
        parent_start_time=epoch, parent_sample_bounds=[start, end],
        coalescence_offset_seconds=truth['geocent_time']-new_epoch,
        padding_seconds=padding, energy_diagnostic_tolerance=tail_fraction,
        retained_time_domain_energy_fraction=retained,
        inspiral_bound_seconds=inspiral, merger_ringdown_bound_seconds=post,
        definition='LAL duration bounds with 10 percent inspiral margin, padding and 50ms detector delay margin',
        note='SNR values refer to the full parent frame; time-domain energy is not noise-weighted SNR')
    (out / 'selected_event.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Short event: {config["duration"]} s, GPS start {new_epoch}; output: {out}', flush=True)
    return out


if __name__ == '__main__':
    extract_segment()
