"""10 hyperparameter populations x 10 isolated events; edit settings, run directly."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import numpy as np

# ==================== 参数只在这里修改 ====================
HERE = Path(__file__).resolve().parent
SINGLE = HERE.parent
SCRIPTS = SINGLE.parent
RUN_ROOT = HERE / 'runs' / 'v100_10x10'
NUM_POPULATIONS = 10
EVENTS_PER_POPULATION = 10
HYPER_SEED = 42
CBC_SEED = 3333
NOISE_SEED = 42
MAX_CANDIDATE_POOLS = 20  # 不足10个时，保持本组超参数不变，补采候选事件。
MAX_SAMPLING_ATTEMPTS = 200
R0 = 320.0
MAX_SELECTION_SNR = 12.0
SNR_FREQUENCY_POINTS = 1000
DURATION = 2048.0
FS = 2048.0
START_TIME = 0.0
MINIMUM_FREQUENCY = 10.0
REFERENCE_FREQUENCY = 25.0
NOISE_MINIMUM_FREQUENCY = 5.0
WAVEFORM_APPROXIMANT = 'IMRPhenomXAS'
NOISE_AMPLITUDE_FACTOR = 0.1
PSD_FFT_SECONDS = 8.0
OFFSOURCE_PADDING_SECONDS = 4.0
EDGE_EXCLUSION_SECONDS = 16.0
PEAK_SEARCH_SECONDS = 0.1
TAPER_ALPHA = 0.02
EVENT_PADDING_SECONDS = 2.0
DEVICE = 'auto'
RESUME = True  # 相同配置下跳过已经完成的事件；改变设置须换 RUN_ROOT。
SAVE_FULL_ARRAYS = False  # True: 每个事件另存signal/noise/denoised大型NPZ。
ASD_FILE = SCRIPTS / 'O4_mock.txt'
CHECKPOINT = next((p for p in [SCRIPTS / 'best.pt', SCRIPTS.parent / 'best.pt']
                   if p.is_file()), SCRIPTS / 'best.pt')
# =========================================================
sys.path.insert(0, str(SINGLE))
sys.path.insert(0, str(SCRIPTS))
import compare_event_snrs as snr
from compare_noise_background import infer_full_frame
import generate_single_event as select


def write_json(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def parameters_from_event(event):
    e = event
    return dict(mass_1=e['m1'] * (1 + e['z']), mass_2=e['m2'] * (1 + e['z']),
                a_1=0., a_2=0., luminosity_distance=e['dL'], psi=e['psi'],
                phase=e['phi_c'], geocent_time=START_TIME + e['tc'], ra=e['ra'],
                dec=e['dec'], theta_jn=e['iota'], tilt_1=0., tilt_2=0., phi_12=0., phi_jl=0.)


def physical_bounds(p):
    import lal
    import lalsimulation as lalsim
    m1, m2 = p['mass_1'] * lal.MSUN_SI, p['mass_2'] * lal.MSUN_SI
    inspiral = float(lalsim.SimInspiralChirpTimeBound(MINIMUM_FREQUENCY, m1, m2, 0., 0.))
    spin = lalsim.SimInspiralFinalBlackHoleSpinBound(0., 0.)
    post = float(lalsim.SimInspiralMergeTimeBound(m1, m2) +
                 lalsim.SimInspiralRingdownTimeBound(m1 + m2, spin))
    if not np.isfinite([inspiral, post]).all() or min(inspiral, post) < 0:
        raise ValueError('Invalid waveform duration bounds')
    tc = p['geocent_time'] - START_TIME
    lo = int(np.floor((tc - 1.1 * inspiral - EVENT_PADDING_SECONDS - .05) * FS))
    hi = int(np.ceil((tc + post + EVENT_PADDING_SECONDS + .05) * FS))
    edge = int(np.ceil(max(EDGE_EXCLUSION_SECONDS, TAPER_ALPHA * DURATION / 2) * FS))
    half = int(round(PEAK_SEARCH_SECONDS * FS))
    if not edge + half <= lo < hi <= round(DURATION * FS) - edge - half:
        raise ValueError('Waveform/search window overlaps edge or taper')
    return lo, hi


def eligible_candidates(candidates):
    return sorted((c for c in candidates if c['status'] == 'ok'
                   and 0 <= c['selection_snr'] <= MAX_SELECTION_SNR),
                  key=lambda c: (-c['selection_snr'], c['pool'], c['event_index']))


def rank_population(population, hyper, folder, network, cbc):
    cache = folder / 'candidates.json'
    if cache.is_file():
        return json.loads(cache.read_text(encoding='utf-8'))
    candidates = []
    for pool in range(MAX_CANDIDATE_POOLS):
        pool_dir = folder / f'candidate_pool{pool:03d}'
        # Distinct streams for each population and replenishment pool.
        seed = int(np.random.SeedSequence([CBC_SEED, population, pool]).generate_state(1)[0])
        source = pool_dir / 'CBC_params_example00000.npz'
        if not source.is_file():
            cbc.run_parameter_sampling_seconds_no_snr_cut(output_dir=str(pool_dir), sample_id=0,
                total_duration_seconds=DURATION, R0=R0, seed=seed,
                max_attempts=MAX_SAMPLING_ATTEMPTS, **hyper)
        with np.load(source, allow_pickle=False) as data:
            events = {k: np.asarray(data[k], dtype=float) for k in select.FIELDS}
        count = len(events['tc'])
        if any(v.shape != (count,) or not np.isfinite(v).all() for v in events.values()):
            raise ValueError(f'Invalid candidate arrays: {source}')
        for i in range(count):
            e = {k: float(v[i]) for k, v in events.items()}
            item = dict(pool=pool, event_index=i, cbc_seed=seed, source_parameters=e,
                        status='ok', selection_snr=None)
            try:
                p = parameters_from_event(e)
                if min(p['mass_1'], p['mass_2'], p['luminosity_distance']) <= 0:
                    raise ValueError('Nonpositive mass/distance')
                lo, hi = physical_bounds(p)
                item.update(injection_parameters=p, sample_bounds=[lo, hi])
                item['selection_snr'] = select.frequency_domain_snrs(network, p)['snr_network']
                if item['selection_snr'] > MAX_SELECTION_SNR:
                    item['status'] = 'excluded: SNR above cap'
            except Exception as exc:
                item['status'] = f'{type(exc).__name__}: {exc}'
            candidates.append(item)
            if (i + 1) % 25 == 0:
                print(f'  population {population}: pool {pool}, ranked {i+1}/{count}', flush=True)
        usable = eligible_candidates(candidates)
        write_json(folder / 'candidate_diagnostics.json', candidates)
        if len(usable) >= EVENTS_PER_POPULATION:
            write_json(cache, usable)
            return usable
        print(f'  usable candidates {len(usable)}/{EVENTS_PER_POPULATION}; sampling another pool', flush=True)
    raise RuntimeError(f'Population {population}: insufficient eligible events; see {folder}/candidate_diagnostics.json')


def measure_snrs(signal, noise, denoised, fs, bounds, fmin, fmax):
    n = signal.shape[-1]
    half = round(PEAK_SEARCH_SECONDS * fs)
    lags = np.arange(-half, half + 1, dtype=int)
    regions = snr.offsource_regions(n, fs, *bounds)
    networks = {c: np.zeros(len(lags)) for c in ('original', 'manual', 'model')}
    details = {}
    for i, detector in enumerate(('H1', 'L1')):
        for case, data in [('original', signal[i] + noise[i]),
                           ('manual', signal[i] + NOISE_AMPLITUDE_FACTOR * noise[i]),
                           ('model', denoised[i])]:
            pf, psd, count = snr.estimate_psd(data, fs, regions)
            rho, norm = snr.matched_filter(signal[i], data, fs, pf, psd, fmin, fmax)
            networks[case] += abs(rho[lags % n])**2
            details[f'{case}_{detector}'] = dict(template_norm=norm, welch_segments=count)
    result = {}
    for case, squared in networks.items():
        peak = int(np.argmax(squared))
        result[f'snr_{case}'] = float(np.sqrt(squared[peak]))
        result[f'lag_{case}_seconds'] = float(lags[peak] / fs)
    return result, details


def update_tables(rows, expected):
    rows = sorted(rows, key=lambda r: (r['population'], r['event_rank']))
    path = RUN_ROOT / 'snr_results.csv'
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=['population', 'event_rank', 'snr_original',
            'snr_manual', 'snr_model', 'model_over_original', 'manual_over_original',
            'selection_snr_gwfast', 'pool', 'event_index', 'noise_seed',
            'lag_original_seconds', 'lag_manual_seconds', 'lag_model_seconds'])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    summary = dict(completed_events=len(rows), expected_events=expected,
                   complete=len(rows) == expected,
                   note='Selected loud events with GWFAST SNR <= cap; SNR comparison is not a detection-efficiency/background test.')
    if rows:
        summary['model_snr_above_original_count'] = sum(r['snr_model'] > r['snr_original'] for r in rows)
        summary['median_model_over_original'] = float(np.median([r['model_over_original'] for r in rows]))
        summary['median_manual_over_original'] = float(np.median([r['manual_over_original'] for r in rows]))
    write_json(RUN_ROOT / 'summary.json', summary)


def main():
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    import bilby
    import torch
    import draw_hyperparameters_LHS_v7 as lhs
    import draw_CBC_params_diff_seconds_no_snr_cut as cbc
    from denoiser_model import WaveUNetDenoiser, FixedASDWhitening, PreprocessConfig
    if (NUM_POPULATIONS < 1 or EVENTS_PER_POPULATION < 1 or MAX_CANDIDATE_POOLS < 1
            or DURATION != 2048 or FS <= 0 or not 0 < NOISE_AMPLITUDE_FACTOR <= 1
            or not 0 < NOISE_MINIMUM_FREQUENCY <= MINIMUM_FREQUENCY < FS/2
            or not np.isfinite(MAX_SELECTION_SNR) or MAX_SELECTION_SNR <= 0
            or PEAK_SEARCH_SECONDS < 0 or EVENT_PADDING_SECONDS < 0
            or OFFSOURCE_PADDING_SECONDS < 0 or EDGE_EXCLUSION_SECONDS < 0
            or PSD_FFT_SECONDS <= 0 or not 0 <= TAPER_ALPHA <= 1):
        raise ValueError('Invalid batch settings')
    for name in ('PSD_FFT_SECONDS', 'OFFSOURCE_PADDING_SECONDS', 'EDGE_EXCLUSION_SECONDS', 'TAPER_ALPHA'):
        setattr(snr, name, globals()[name])
    asd = np.loadtxt(ASD_FILE)
    if (asd.ndim != 2 or asd.shape[1] != 2 or len(asd) < 2 or not np.isfinite(asd).all()
            or np.any(np.diff(asd[:, 0]) <= 0) or np.any(asd[:, 1] <= 0)):
        raise ValueError('ASD requires increasing frequencies and positive amplitudes')
    ckpt = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=True)
    args = ckpt['args']
    if args['fs'] != FS or args['segment_sec'] != DURATION:
        raise ValueError('Checkpoint requires a different sample rate/duration')
    manifest = {k: v for k, v in globals().items() if k.isupper()
                and isinstance(v, (int, float, str, bool)) and k != 'RESUME'}
    manifest.update(checkpoint_sha256=sha256(CHECKPOINT), asd_sha256=sha256(ASD_FILE),
                    checkpoint_args=args, format_version=1)
    config_path = RUN_ROOT / 'run_config.json'
    if RUN_ROOT.exists():
        if not RESUME or not config_path.is_file():
            raise FileExistsError(f'Choose a new RUN_ROOT: {RUN_ROOT}')
        if json.loads(config_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Saved configuration/checkpoint/ASD differs; choose a new RUN_ROOT')
    else:
        RUN_ROOT.mkdir(parents=True)
        write_json(config_path, manifest)
    snapshot = RUN_ROOT / 'noise_asd.txt'
    np.savetxt(snapshot, asd)
    hyper_path = RUN_ROOT / 'hyperparameters.npz'
    if not hyper_path.exists():
        lhs.save_joint_hyperparameters(hyper_path, n_samples=NUM_POPULATIONS, seed=HYPER_SEED)
    with np.load(hyper_path, allow_pickle=False) as data:
        hypers = [{k: float(data[k][i]) for k in lhs.PARAMETER_NAMES} for i in range(NUM_POPULATIONS)]
    for name in ('MINIMUM_FREQUENCY', 'REFERENCE_FREQUENCY', 'WAVEFORM_APPROXIMANT', 'SNR_FREQUENCY_POINTS'):
        setattr(select, name, globals()[name])
    select.ASD_FILE = snapshot
    selection_low, selection_high = max(MINIMUM_FREQUENCY, asd[0, 0]), min(FS/2, asd[-1, 0])
    fmin, fmax = max(selection_low, args['fmin']), min(selection_high, args['fmax'])
    if not 0 < fmin < fmax:
        raise ValueError('No common frequency band')
    network = select.build_snr_network(selection_low, selection_high)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE)
    model = WaveUNetDenoiser(in_ch=2, out_ch=2, base=args['base_channels'], depth=args['depth'],
                            kernel=args['kernel_size'], use_lstm=args['use_lstm'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    del ckpt
    whitening = FixedASDWhitening(str(snapshot), PreprocessConfig(fs=int(FS), fmin=args['fmin'],
                                  fmax=args['fmax'], use_whitening=args['use_whitening']))
    bilby.core.utils.setup_logger(log_level='WARNING')
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
    for ifo in ifos:
        ifo.minimum_frequency = MINIMUM_FREQUENCY
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=str(snapshot))
    generator = bilby.gw.WaveformGenerator(duration=DURATION, sampling_frequency=FS, start_time=START_TIME,
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=WAVEFORM_APPROXIMANT,
                                reference_frequency=REFERENCE_FREQUENCY, minimum_frequency=MINIMUM_FREQUENCY))
    rows = []
    expected = NUM_POPULATIONS * EVENTS_PER_POPULATION
    for population, hyper in enumerate(hypers):
        folder = RUN_ROOT / f'pop{population:05d}'
        folder.mkdir(exist_ok=True)
        candidates = rank_population(population, hyper, folder, network, cbc)
        completed = 0
        for candidate in candidates:
            if completed >= EVENTS_PER_POPULATION:
                break
            pool, index = candidate['pool'], candidate['event_index']
            event_dir = folder / f'pool{pool:03d}_event{index:05d}'
            receipt = event_dir / 'result.json'
            if receipt.is_file():
                row = json.loads(receipt.read_text(encoding='utf-8'))['row']
                if row['event_rank'] != completed + 1:
                    raise ValueError('Saved event order differs; choose a new RUN_ROOT')
                rows.append(row)
                completed += 1
                update_tables(rows, expected)
                print(f'Resume: population {population}, event {completed}/{EVENTS_PER_POPULATION}', flush=True)
                continue
            p = candidate['injection_parameters']
            noise_seed = int(np.random.SeedSequence([NOISE_SEED, population, pool, index]).generate_state(1)[0])
            # Waveform failures can fall back to the next ranked candidate.
            # Model/PSD/storage failures stop immediately; they must not bias event selection.
            np.random.seed(noise_seed)
            bilby.core.utils.random.seed(noise_seed)
            for ifo in ifos:
                ifo.minimum_frequency = NOISE_MINIMUM_FREQUENCY
            ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=FS,
                                                             duration=DURATION, start_time=START_TIME)
            noise = np.asarray([ifo.time_domain_strain.copy() for ifo in ifos])
            for ifo in ifos:
                ifo.minimum_frequency = MINIMUM_FREQUENCY
            try:
                pol = generator.frequency_domain_strain(p)
                signal = np.asarray([np.fft.irfft(ifo.get_detector_response(pol, p), n=round(FS*DURATION)) * FS
                                     for ifo in ifos])
                if not np.isfinite(signal).all() or not all(np.any(v) for v in signal):
                    raise ValueError('Invalid detector signal')
            except Exception as exc:
                with (folder / 'waveform_failures.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(pool=pool, event_index=index, error=f'{type(exc).__name__}: {exc}')) + chr(10))
                print(f'Skip waveform pool={pool}, event={index}: {exc}', flush=True)
                continue
            print(f'[{len(rows)+1}/{expected}] population {population}, event {completed+1}: full {DURATION:g}s model inference ({device})', flush=True)
            denoised = infer_full_frame(model, signal + noise, whitening, args, device)
            result, diagnostics = measure_snrs(signal, noise, denoised, FS, candidate['sample_bounds'], fmin, fmax)
            if result['snr_original'] <= 0:
                raise ValueError('Zero original SNR cannot be used for ratios')
            row = dict(population=population, event_rank=completed+1, **result,
                       model_over_original=result['snr_model']/result['snr_original'],
                       manual_over_original=result['snr_manual']/result['snr_original'],
                       selection_snr_gwfast=candidate['selection_snr'], pool=pool,
                       event_index=index, noise_seed=noise_seed)
            event_dir.mkdir(exist_ok=True)
            if SAVE_FULL_ARRAYS:
                np.savez_compressed(event_dir / 'full_frame.npz', signal=signal, noise=noise,
                                    denoised=denoised, sampling_frequency=FS, start_time=START_TIME)
            write_json(receipt, dict(row=row, candidate=candidate, hyperparameters=hyper,
                band_hz=[float(fmin), float(fmax)], selection_band_hz=[float(selection_low), float(selection_high)],
                detectors=['H1', 'L1'], diagnostics=diagnostics,
                method='Same original detector templates; common-lag phase-maximized incoherent H1/L1 network peak. '
                       'Each case uses its own off-source Welch PSD. Manual data = h+0.1*n; model data = model(h+n).',
                psd_offsource_sample_regions=snr.offsource_regions(round(FS*DURATION), FS, *candidate['sample_bounds'])))
            rows.append(row)
            completed += 1
            update_tables(rows, expected)
            print(f"  original={row['snr_original']:.6f}, manual={row['snr_manual']:.6f}, model={row['snr_model']:.6f}", flush=True)
            del signal, noise, denoised
        if completed != EVENTS_PER_POPULATION:
            raise RuntimeError(f'Population {population}: only {completed}/{EVENTS_PER_POPULATION} valid waveforms; inspect failures. No complete result claimed.')
    update_tables(rows, expected)
    print(f'Finished {len(rows)}/{expected}. Read: {RUN_ROOT / "snr_results.csv"}', flush=True)


if __name__ == '__main__':
    main()
