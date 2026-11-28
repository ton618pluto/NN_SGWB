"""Select one loud CBC from v100, write 2048s signal and signal+existing noise."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# ==================== 在这里修改运行参数 ====================
VERSION = 'v100'
POPULATION_INDICES = [0]  # 只处理第 0 组；处理全部 10 组时改为 list(range(10))
NOISE_JOB = 1  # 噪声文件编号，从 1 开始；各组复用这一对 H1/L1 噪声
PARAMETER_ROOT = ROOT / 'parameter_sampling_train' / VERSION
NOISE_ROOT = ROOT / 'noise_waveform' / VERSION
ASD_FILE = ROOT / 'O4_mock.txt'
OUTPUT_ROOT = Path(__file__).resolve().parent / 'output'
MINIMUM_FREQUENCY = 10.0  # Hz
REFERENCE_FREQUENCY = 25.0  # Hz
WAVEFORM_APPROXIMANT = 'IMRPhenomXAS'
DURATION = 2048
MAX_NETWORK_SNR = 12.0
SNR_FREQUENCY_POINTS = 1000
# 采样率和起始时间自动读取已有噪声文件。
# ============================================================

FIELDS = 'tc m1 m2 z dL ra dec psi phi_c iota'.split()


def build_snr_network(fmin, fmax):
    # Use the repository-local GWFAST, as calculate_frame_event_snrs_gwfast.py does.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from gwfast import gwfastGlobals as glob
    from gwfast.network import DetNet
    from gwfast.signal import GWSignal
    from gwfast.waveforms import LAL_WF
    waveform = LAL_WF(WAVEFORM_APPROXIMANT, fRef=REFERENCE_FREQUENCY)
    signals = {}
    for name in ('H1', 'L1'):
        d = glob.detectors[name]
        signals[name] = GWSignal(
            waveform, psd_path=str(ASD_FILE), detector_shape=d['shape'],
            det_lat=d['lat'], det_long=d['long'], det_xax=d['xax'],
            verbose=False, is_ASD=True, useEarthMotion=False,
            fmin=fmin, fmax=fmax, IntTablePath=None)
    return DetNet(signals, verbose=False)


def frequency_domain_snrs(network, parameters):
    from gwfast import gwfastUtils as utils
    p = parameters
    m1, m2 = p['mass_1'], p['mass_2']
    values = dict(Mc=(m1*m2)**.6/(m1+m2)**.2, eta=m1*m2/(m1+m2)**2,
                  dL=p['luminosity_distance']/1000., theta=np.pi/2-p['dec'],
                  phi=p['ra'], iota=p['theta_jn'], psi=p['psi'],
                  tcoal=float(np.asarray(utils.GPSt_to_GMST_alt(p['geocent_time']))),
                  Phicoal=p['phase'], chi1z=0., chi2z=0.)
    result = network.SNR({k: np.atleast_1d(v) for k, v in values.items()},
                         res=SNR_FREQUENCY_POINTS, return_all=True)
    snrs = {name: float(np.asarray(result[key]).reshape(-1)[0])
            for name, key in [('snr_H1', 'H1'), ('snr_L1', 'L1'), ('snr_network', 'net')]}
    if not all(np.isfinite(v) and v >= 0 for v in snrs.values()):
        raise ValueError('Invalid GWFAST SNR')
    return snrs


def run_population(population, provenance=None):
    source = PARAMETER_ROOT / f'CBC_params_example{population:05d}.npz'
    paths = {d: NOISE_ROOT / f'noise_waveform_{d}' / f'{d}-STRAIN-{NOISE_JOB:05d}-duration.gwf'
             for d in ('H1', 'L1')}
    for path in [source, ASD_FILE, *paths.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
    import bilby
    from gwpy.timeseries import TimeSeries
    bilby.core.utils.setup_logger(log_level='WARNING')
    noise = {d: TimeSeries.read(str(p), channel=f'{d}:TEST_INJ') for d, p in paths.items()}
    fs, epoch = float(noise['H1'].sample_rate.value), float(noise['H1'].t0.value)
    n = int(round(fs * DURATION))
    for d, series in noise.items():
        if (len(series) != n or float(series.sample_rate.value) != fs or
                float(series.t0.value) != epoch or not np.isfinite(series.value).all()):
            raise ValueError(f'{d}: noise must be finite, aligned and exactly 2048s')
    if MINIMUM_FREQUENCY >= fs / 2:
        raise ValueError('Minimum frequency must be below noise Nyquist frequency')
    if not np.isfinite(MAX_NETWORK_SNR) or MAX_NETWORK_SNR <= 0 or SNR_FREQUENCY_POINTS < 10:
        raise ValueError('Require positive finite MAX_NETWORK_SNR and at least 10 frequency points')
    asd = np.loadtxt(ASD_FILE)
    if (asd.ndim != 2 or asd.shape[1] != 2 or len(asd) < 2 or not np.isfinite(asd).all()
            or np.any(np.diff(asd[:, 0]) <= 0) or np.any(asd[:, 1] <= 0)):
        raise ValueError('ASD must have increasing frequencies and positive amplitudes')
    snr_fmin = max(MINIMUM_FREQUENCY, float(asd[0, 0]))
    snr_fmax = min(fs/2, float(asd[-1, 0]))
    if snr_fmin >= snr_fmax:
        raise ValueError('ASD has no overlap with the SNR band')
    snr_network = build_snr_network(snr_fmin, snr_fmax)
    with np.load(source, allow_pickle=False) as data:
        events = {k: np.asarray(data[k], dtype=float) for k in FIELDS}
        labels = {k: float(data[k]) for k in data.files if k.startswith('true_')}
    count = len(events['tc'])
    if any(v.shape != (count,) or not np.isfinite(v).all() for v in events.values()):
        raise ValueError('CBC arrays must be finite, one-dimensional and aligned')
    out = OUTPUT_ROOT / f'pop{population:05d}_noise{NOISE_JOB:05d}'
    if out.exists() and any(p.name != 'event_snrs.csv' for p in out.iterdir()):
        raise FileExistsError(f'Output already contains data: {out}')
    out.mkdir(parents=True, exist_ok=True)
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
    for ifo in ifos:
        ifo.minimum_frequency = MINIMUM_FREQUENCY
    ifos.set_strain_data_from_zero_noise(sampling_frequency=fs, duration=DURATION, start_time=epoch)
    generator = bilby.gw.WaveformGenerator(
        duration=DURATION, sampling_frequency=fs, start_time=epoch,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=WAVEFORM_APPROXIMANT, reference_frequency=REFERENCE_FREQUENCY,
                                minimum_frequency=MINIMUM_FREQUENCY))
    rows, best, best_signals = [], None, None
    for i in range(count):
        row = dict(event_index=i, snr_H1='', snr_L1='', snr_network='', status='')
        try:
            e = {k: float(v[i]) for k, v in events.items()}
            m1, m2 = e['m1'] * (1 + e['z']), e['m2'] * (1 + e['z'])
            if min(m1, m2, e['dL']) <= 0:
                raise ValueError('Masses and distance must be positive')
            chirp = (m1 * m2) ** .6 / (m1 + m2) ** .2
            inspiral = 5 / 256 * (chirp * 4.925491025543576e-6) ** (-5 / 3) * (np.pi * MINIMUM_FREQUENCY) ** (-8 / 3)
            # Conservative guard against cyclic FFT wrapping at frame boundaries.
            if not (1.5 * inspiral + 2 < e['tc'] < DURATION - 2):
                raise ValueError('Excluded: waveform too close to frame boundary')
            p = dict(mass_1=m1, mass_2=m2, a_1=0., a_2=0., luminosity_distance=e['dL'],
                     psi=e['psi'], phase=e['phi_c'], geocent_time=epoch + e['tc'],
                     ra=e['ra'], dec=e['dec'], theta_jn=e['iota'], tilt_1=0., tilt_2=0.,
                     phi_12=0., phi_jl=0.)
            row.update(frequency_domain_snrs(snr_network, p))
            row['status'] = 'ok'
            if row['snr_network'] > MAX_NETWORK_SNR:
                row['status'] = 'excluded: above maximum network SNR'
            elif best is None or row['snr_network'] > best['snr_network']:
                pol = generator.frequency_domain_strain(p)
                signals = {}
                for ifo in ifos:
                    response = ifo.get_detector_response(pol, p)
                    values = np.fft.irfft(response, n=n) * fs
                    if not np.isfinite(values).all() or not np.any(values):
                        raise ValueError('Invalid generated detector waveform')
                    signals[ifo.name] = TimeSeries(values, sample_rate=fs, t0=epoch,
                                                   channel=f'{ifo.name}:TEST_INJ', unit='strain')
                best = dict(row, source_parameters=e, injection_parameters=p)
                best_signals = signals
        except Exception as exc:
            row['status'] = f'{type(exc).__name__}: {exc}'
        rows.append(row)
        if (i + 1) % 25 == 0:
            print(f'Evaluated {i + 1}/{count}', flush=True)
    with (out / 'event_snrs.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else
                                ['event_index', 'snr_H1', 'snr_L1', 'snr_network', 'status'])
        writer.writeheader()
        writer.writerows(rows)
    if best is None:
        raise RuntimeError(f'No usable event with network SNR <= {MAX_NETWORK_SNR}; '
                           f'inspect {out}/event_snrs.csv for exclusions and generation errors.')
    for d, signal in best_signals.items():
        for category, values in [('signal', signal.value), ('signal_plus_noise', signal.value + noise[d].value)]:
            target = out / category / d
            target.mkdir(parents=True)
            path = target / f'{d}-single-event-2048s.gwf'
            TimeSeries(values, sample_rate=fs, t0=epoch, channel=f'{d}:TEST_INJ', unit='strain').write(str(path), format='gwf')
            restored = TimeSeries.read(str(path), channel=f'{d}:TEST_INJ')
            if len(restored) != n or not np.array_equal(restored.value, values):
                raise RuntimeError(f'GWF roundtrip verification failed: {path}')
    metadata = dict(best, parameters_file=str(source.resolve()),
                    noise_files={d: str(p.resolve()) for d, p in paths.items()}, asd_file=str(ASD_FILE.resolve()),
                    duration_seconds=DURATION, sample_rate_hz=fs, start_time=epoch,
                    minimum_frequency=MINIMUM_FREQUENCY, true_hyperparameters=labels,
                    snr_band_hz=[snr_fmin, snr_fmax],
                    maximum_network_snr=MAX_NETWORK_SNR, snr_frequency_points=SNR_FREQUENCY_POINTS,
                    selection_rule='largest usable network SNR <= maximum_network_snr',
                    successful_events=sum(r['status'] == 'ok' for r in rows),
                    snr_definition='GWFAST DetNet.SNR frequency-domain integration with supplied ASD; H1+L1')
    metadata['provenance'] = provenance or {}
    # Keep the exact ASD alongside the data so later PE does not depend on
    # the original project's file location or a subsequently edited curve.
    np.savetxt(out / 'noise_asd.txt', asd, header='frequency_Hz ASD_strain_per_sqrt_Hz')
    analysis = dict(
        detectors=['H1', 'L1'], duration=DURATION, sampling_frequency=fs,
        start_time=epoch, minimum_frequency=MINIMUM_FREQUENCY,
        maximum_frequency=fs / 2, reference_frequency=REFERENCE_FREQUENCY,
        waveform_approximant=WAVEFORM_APPROXIMANT,
        frequency_domain_source_model='bilby.gw.source.lal_binary_black_hole',
        parameter_conversion='bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters',
        asd_file='noise_asd.txt',
        gwf_files={d: f'signal_plus_noise/{d}/{d}-single-event-2048s.gwf' for d in ('H1', 'L1')},
        channels={d: f'{d}:TEST_INJ' for d in ('H1', 'L1')},
        mass_unit='solar_mass', mass_frame='detector', distance_unit='Mpc',
        angle_unit='radian', time_unit='GPS seconds',
        spin_model='zero spin', noise_model='stationary Gaussian, supplied ASD',
        injection_parameters_file='injection_parameters.json')
    (out / 'injection_parameters.json').write_text(json.dumps(best['injection_parameters'], indent=2), encoding='utf-8')
    (out / 'bilby_analysis_config.json').write_text(json.dumps(analysis, indent=2), encoding='utf-8')
    (out / 'selected_event.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Selected event {best["event_index"]}, network SNR={best["snr_network"]:.4f}; output: {out}')
    return out


def main():
    if MINIMUM_FREQUENCY <= 0:
        raise ValueError('Frequency must be positive')
    if not POPULATION_INDICES or any(i < 0 for i in POPULATION_INDICES) or NOISE_JOB < 1:
        raise ValueError('Set nonnegative POPULATION_INDICES and NOISE_JOB >= 1')
    for population in POPULATION_INDICES:
        run_population(population)


if __name__ == '__main__':
    main()
