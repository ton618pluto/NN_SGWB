"""Compare on-event matched-filter SNR before/after noise reduction.

No sampler is run. Edit the settings below, then run this file directly.
"""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
EVENT_DIR = HERE / 'runs/v100_single_event/single_event/pop00000_noise00001'
DENOISED_ROOT = EVENT_DIR / 'denoised_comparison'
OUTPUT_DIR = EVENT_DIR / 'snr_comparison'
NOISE_AMPLITUDE_FACTOR = 0.1  # h + 0.1*n; the injected signal stays unchanged.
GENERATE_DENOISED_IF_MISSING = True  # Full-frame model inference only, no Bilby PE.
DEVICE = 'auto'
PSD_FFT_SECONDS = 8.0
OFFSOURCE_PADDING_SECONDS = 4.0
EDGE_EXCLUSION_SECONDS = 16.0
PEAK_SEARCH_SECONDS = 0.1  # Search +/- this lag relative to the known injection.
TAPER_ALPHA = 0.02  # Taper only the edges of the full frame.


def offsource_regions(n, fs, start, end):
    edge = int(round(EDGE_EXCLUSION_SECONDS*fs))
    pad = int(np.ceil(OFFSOURCE_PADDING_SECONDS*fs))
    return [(a, b) for a, b in [(edge, max(edge, start-pad)),
                                (min(n-edge, end+pad), n-edge)] if b > a]


def estimate_psd(values, fs, regions):
    from scipy.signal import welch
    nperseg = int(round(PSD_FFT_SECONDS*fs))
    if nperseg < 4:
        raise ValueError('PSD FFT length is too short')
    noverlap = nperseg//2
    total, weight = None, 0
    for a, b in regions:
        if b-a < nperseg:
            continue
        f, psd = welch(values[a:b], fs=fs, window='hann', nperseg=nperseg,
                       noverlap=noverlap, detrend='constant', scaling='density')
        segments = 1+(b-a-nperseg)//(nperseg-noverlap)
        total = psd*segments if total is None else total+psd*segments
        weight += segments
    if weight < 8:
        raise ValueError('Need at least 8 off-source Welch segments to estimate noise PSD')
    return f, total/weight, weight


def matched_filter(template, data, fs, psd_f, psd, fmin, fmax):
    # Complex, phase-maximized matched filter. With a template already placed
    # at the injection time, zero lag corresponds to the expected event time.
    from scipy.signal.windows import tukey
    n = len(data)
    if len(template) != n or not np.isfinite(data).all() or not np.isfinite(template).all():
        raise ValueError('Invalid or misaligned template/data')
    window = tukey(n, alpha=TAPER_ALPHA)
    h = np.fft.rfft(template*window)/fs
    d = np.fft.rfft(data*window)/fs
    frequencies = np.fft.rfftfreq(n, 1/fs)
    use = ((frequencies >= fmin) & (frequencies <= fmax)
           & (frequencies > 0) & (frequencies < fs/2))
    if not use.any():
        raise ValueError('Empty matched-filter frequency band')
    noise = np.interp(frequencies[use], psd_f, psd)
    if not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError('Nonpositive residual PSD; cannot assign a finite SNR')
    df = fs/n
    norm2 = float(4*df*np.sum(abs(h[use])**2/noise))
    if not np.isfinite(norm2) or norm2 <= 0:
        raise ValueError('Invalid template norm')
    # Zero negative frequencies: ifft gives both quadratures, unlike irfft.
    integrand = np.zeros(n, dtype=complex)
    integrand[np.flatnonzero(use)] = np.conj(h[use])*d[use]/noise
    rho = np.fft.ifft(integrand)*(4*df*n/np.sqrt(norm2))
    return rho, float(np.sqrt(norm2))


def main():
    from gwpy.timeseries import TimeSeries
    config = json.loads((EVENT_DIR/'bilby_analysis_config.json').read_text(encoding='utf-8'))
    short = json.loads((EVENT_DIR/'short_event/bilby_analysis_config.json').read_text(encoding='utf-8'))
    fs, epoch = config['sampling_frequency'], config['start_time']
    n = round(config['duration']*fs)
    start = round((short['start_time']-epoch)*fs)
    end = start+round(short['duration']*fs)
    if not 0 <= start < end <= n:
        raise ValueError('Short event is outside the full frame')
    if (not 0 < NOISE_AMPLITUDE_FACTOR <= 1 or PEAK_SEARCH_SECONDS < 0
            or OFFSOURCE_PADDING_SECONDS < 0 or EDGE_EXCLUSION_SECONDS < 0
            or not 0 <= TAPER_ALPHA <= 1):
        raise ValueError('Invalid comparison settings')
    if start < max(EDGE_EXCLUSION_SECONDS, TAPER_ALPHA*config['duration']/2)*fs or end > n-max(EDGE_EXCLUSION_SECONDS, TAPER_ALPHA*config['duration']/2)*fs:
        raise ValueError('Event overlaps edge/taper exclusion; adjust settings explicitly')
    files = {d: DENOISED_ROOT/'full_frame'/d/f'{d}-denoised.gwf' for d in config['detectors']}
    if not all(p.is_file() for p in files.values()):
        if not GENERATE_DENOISED_IF_MISSING:
            raise FileNotFoundError('Generate denoised full-frame data first')
        if DENOISED_ROOT.exists():
            raise FileExistsError(f'Incomplete denoised output; inspect or choose a new DENOISED_ROOT: {DENOISED_ROOT}')
        import run_denoised_pe as denoise
        denoise.EVENT_DIR, denoise.OUTPUT_ROOT = EVENT_DIR, DENOISED_ROOT
        denoise.RUN_PE, denoise.DEVICE = False, DEVICE
        denoise.main()
    meta = json.loads((DENOISED_ROOT/'denoising_metadata.json').read_text(encoding='utf-8'))
    args = meta['checkpoint_args']
    if args['fs'] != fs or args['segment_sec'] != config['duration'] or meta['parent_sample_bounds'] != [start, end]:
        raise ValueError('Denoised metadata does not match this event/frame')
    truth_path = config['injection_parameters_file']
    truth = json.loads((EVENT_DIR/truth_path).read_text(encoding='utf-8'))
    if json.loads((DENOISED_ROOT/'short_event/injection_parameters.json').read_text(encoding='utf-8')) != truth:
        raise ValueError('Denoised output belongs to a different injected event')
    asd = np.loadtxt(EVENT_DIR/config['asd_file'])
    fmin = max(config['minimum_frequency'], float(args['fmin']), float(asd[0, 0]))
    fmax = min(config['maximum_frequency'], float(args['fmax']), float(asd[-1, 0]), fs/2)
    if not 0 < fmin < fmax:
        raise ValueError('No common frequency band')
    regions = offsource_regions(n, fs, start, end)
    half_search = int(round(PEAK_SEARCH_SECONDS*fs))
    lags = np.arange(-half_search, half_search+1, dtype=int)
    if half_search >= n//2:
        raise ValueError('Peak search must be shorter than half the frame')
    indexes = lags % n
    cases = ['original', 'reduced_noise', 'denoised']
    curves = {c: {} for c in cases}
    details = {c: {} for c in cases}
    psd_archive = {}

    def read_values(path, detector):
        ts = TimeSeries.read(str(path), channel=config['channels'][detector])
        if (len(ts) != n or float(ts.sample_rate.value) != fs
                or abs(float(ts.t0.value)-epoch) > min(1e-6, .01/fs)
                or not np.isfinite(ts.value).all()):
            raise ValueError(f'Invalid full-frame GWF: {path}')
        return np.asarray(ts.value, dtype=float)

    for detector in config['detectors']:
        h = read_values(EVENT_DIR/f'signal/{detector}/{detector}-single-event-2048s.gwf', detector)
        original = read_values(EVENT_DIR/config['gwf_files'][detector], detector)
        reduced = h+NOISE_AMPLITUDE_FACTOR*(original-h)
        denoised = read_values(files[detector], detector)
        for case, data in zip(cases, [original, reduced, denoised]):
            pf, psd, count = estimate_psd(data, fs, regions)
            rho, norm = matched_filter(h, data, fs, pf, psd, fmin, fmax)
            curves[case][detector] = rho[indexes]
            # Diagnostic only: nonlinear denoising need not yield Gaussian noise.
            real_std = [rho[a:b].real for a, b in regions]
            imag_std = [rho[a:b].imag for a, b in regions]
            details[case][detector] = dict(template_norm=norm, welch_segments=count,
                offsource_rho_real_std=float(np.std(np.concatenate(real_std))),
                offsource_rho_imag_std=float(np.std(np.concatenate(imag_std))))
            psd_archive[f'{case}_{detector}_psd'] = psd
            psd_archive['frequency_hz'] = pf
        print(f'Matched filtering finished: {detector}', flush=True)
    output = []
    for case in cases:
        # Incoherent network combination at one common lag; detector delays
        # are already encoded in each injected detector template.
        network = np.sqrt(sum(abs(curves[case][d])**2 for d in config['detectors']))
        peak = int(np.argmax(network))
        row = dict(case=case, network_snr=float(network[peak]),
                   peak_lag_seconds=float(lags[peak]/fs),
                   network_snr_at_injection=float(network[half_search]))
        for d in config['detectors']:
            row[f'snr_{d}'] = float(abs(curves[case][d][peak]))
        output.append(row)
        print(f'{case}: network SNR={row["network_snr"]:.6f}, lag={row["peak_lag_seconds"]:+.6f}s', flush=True)
    selected = json.loads((EVENT_DIR/'selected_event.json').read_text(encoding='utf-8'))
    report = dict(event_index=selected['event_index'], band_hz=[fmin, fmax],
        sampling_frequency=fs, noise_amplitude_factor=NOISE_AMPLITUDE_FACTOR,
        original_selection_snr=selected['snr_network'],
        original_selection_snr_definition=selected.get('snr_definition'),
        ideal_reduced_noise_selection_snr=selected['snr_network']/NOISE_AMPLITUDE_FACTOR,
        ideal_scaling_note='Optimal SNR at the original selection band; signal unchanged, ASD multiplied by amplitude factor. Not the measured matched-filter peak.',
        method='Known detector templates; complex phase-maximized matched filter; incoherent network magnitude at common lag; off-source Welch PSD for each case.',
        template='Original full-frame pure injected signal; not replaced by model output',
        psd_fft_seconds=PSD_FFT_SECONDS, offsource_sample_regions=regions,
        peak_search_seconds=PEAK_SEARCH_SECONDS, taper_alpha=TAPER_ALPHA,
        coalescence_time=truth['geocent_time'], results=output, diagnostics=details,
        caveat='Denoised SNR is an empirical matched-filter statistic using off-source residual PSD. Nonlinear/nonstationary output and cross-detector correlations can change its noise distribution; this is not a calibrated detection significance.')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR/'snr_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    with (OUTPUT_DIR/'snr_comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for case in cases:
        for d in config['detectors']:
            psd_archive[f'{case}_{d}_rho_near_event'] = curves[case][d]
    psd_archive['lag_seconds'] = lags/fs
    np.savez_compressed(OUTPUT_DIR/'snr_comparison_spectra.npz', **psd_archive)
    print(f'Common band: {fmin:g}--{fmax:g} Hz. Results: {OUTPUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
