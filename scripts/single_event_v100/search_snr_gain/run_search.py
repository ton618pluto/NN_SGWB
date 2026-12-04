"""Independent injection search: stop at first >=10x model SNR, then diagnose."""
from pathlib import Path
import csv
import gc
import json
import sys
import numpy as np

# ==================== 直接修改这里，然后运行本文件 ====================
HERE = Path(__file__).resolve().parent
SINGLE = HERE.parent
SCRIPTS = SINGLE.parent
RUN_ROOT = HERE / 'runs' / 'gain10_search'
NUM_POPULATIONS = 10
EVENTS_PER_POPULATION = 10
REQUIRED_GAIN = 10.0  # 达到此倍数立即停止；不是SNR本身大于10。
MAX_ORIGINAL_SNR = 12.0  # 原始匹配滤波SNR也必须不大于此值。
MAX_SELECTION_SNR = 12.0
HYPER_SEED = 43
CBC_SEED = 4333
NOISE_SEED = 43
DEVICE = 'auto'
ASD_FILE = SCRIPTS / 'O4_mock.txt'
CHECKPOINT = next((p for p in [SCRIPTS / 'best.pt', SCRIPTS.parent / 'best.pt']
                   if p.is_file()), SCRIPTS / 'best.pt')
RESUME = True
# 未命中最多测试 NUM_POPULATIONS × EVENTS_PER_POPULATION 个可用事件。
# 命中后只生成高斯残差、纯噪声背景诊断图；不做PE或corner图。
# ====================================================================
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SINGLE))
sys.path.insert(0, str(SINGLE / 'batch_snr_10x10'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def is_hit(result):
    a, b = float(result['snr_original']), float(result['snr_model'])
    if not np.isfinite([a, b]).all() or a <= 0 or b < 0:
        raise ValueError('Invalid original/model SNR')
    return a <= MAX_ORIGINAL_SNR and b / a >= REQUIRED_GAIN


def save_bundle(batch, candidate, row, signal, noise, denoised, args):
    """Write the exact searched arrays in the format existing diagnostics expect."""
    from gwpy.timeseries import TimeSeries
    event = RUN_ROOT / 'selected_event'
    short = event / 'short_event'
    model_root = event / 'denoised_comparison'
    start, end = candidate['sample_bounds']
    config = dict(detectors=['H1', 'L1'], sampling_frequency=batch.FS,
                  duration=batch.DURATION, start_time=batch.START_TIME,
                  minimum_frequency=batch.MINIMUM_FREQUENCY, maximum_frequency=batch.FS / 2,
                  reference_frequency=batch.REFERENCE_FREQUENCY,
                  waveform_approximant=batch.WAVEFORM_APPROXIMANT,
                  asd_file='noise_asd.txt', injection_parameters_file='injection_parameters.json',
                  channels={d: f'{d}:TEST_INJ' for d in ('H1', 'L1')},
                  gwf_files={d: f'signal_plus_noise/{d}/{d}-single-event-2048s.gwf'
                             for d in ('H1', 'L1')})
    for i, d in enumerate(config['detectors']):
        for path, values, epoch in [
            (event / f'signal/{d}/{d}-single-event-2048s.gwf', signal[i], batch.START_TIME),
            (event / config['gwf_files'][d], signal[i] + noise[i], batch.START_TIME),
            (model_root / f'full_frame/{d}/{d}-denoised.gwf', denoised[i], batch.START_TIME),
            (short / f'signal_plus_noise/{d}/{d}-event-segment.gwf',
             (signal[i] + noise[i])[start:end], batch.START_TIME + start / batch.FS),
            (model_root / f'short_event/{d}/{d}-denoised.gwf',
             denoised[i, start:end], batch.START_TIME + start / batch.FS)]:
            path.parent.mkdir(parents=True, exist_ok=True)
            TimeSeries(values, sample_rate=batch.FS, t0=epoch, unit='strain',
                       channel=config['channels'][d]).write(str(path), format='gwf')
            restored = TimeSeries.read(str(path), channel=config['channels'][d])
            peak = max(float(np.max(np.abs(values))), 1e-300)
            if (len(restored) != len(values)
                    or abs(float(restored.t0.value) - epoch) > min(1e-6, .01 / batch.FS)
                    or float(restored.sample_rate.value) != batch.FS
                    or not np.allclose(restored.value, values, rtol=1e-7, atol=peak * 1e-12)):
                raise RuntimeError(f'GWF verification failed: {path}')
    short_config = dict(config, start_time=batch.START_TIME + start / batch.FS,
        duration=(end - start) / batch.FS,
        gwf_files={d: f'signal_plus_noise/{d}/{d}-event-segment.gwf' for d in ('H1', 'L1')})
    model_config = dict(short_config,
        minimum_frequency=max(config['minimum_frequency'], args['fmin']),
        maximum_frequency=min(config['maximum_frequency'], args['fmax']),
        gwf_files={d: f'{d}/{d}-denoised.gwf' for d in ('H1', 'L1')})
    for folder, cfg in [(event, config), (short, short_config),
                        (model_root / 'short_event', model_config)]:
        folder.mkdir(parents=True, exist_ok=True)
        batch.write_json(folder / 'bilby_analysis_config.json', cfg)
        batch.write_json(folder / 'injection_parameters.json', candidate['injection_parameters'])
        np.savetxt(folder / 'noise_asd.txt', np.loadtxt(ASD_FILE))
    batch.write_json(event / 'selected_event.json', dict(row=row, candidate=candidate,
        note='First searched event meeting model/original matched-filter SNR gain threshold.'))
    batch.write_json(model_root / 'denoising_metadata.json', dict(
        checkpoint_args=args, parent_sample_bounds=[start, end],
        checkpoint_sha256=batch.sha256(CHECKPOINT),
        note='Exact model(h+n) output used in search, without adding back truth.'))
    return event


def diagnose(event, batch):
    import plot_residual_gaussian as residual
    import compare_noise_background as background
    for module in (residual, background):
        module.EVENT_DIR = event
        module.NOISE_AMPLITUDE_FACTOR = batch.NOISE_AMPLITUDE_FACTOR
        module.EDGE_EXCLUSION_SECONDS = batch.EDGE_EXCLUSION_SECONDS
        module.OFFSOURCE_PADDING_SECONDS = batch.OFFSOURCE_PADDING_SECONDS
    residual.DENOISED_ROOT = event / 'denoised_comparison'
    residual.OUTPUT_DIR = event / 'residual_gaussian'
    residual.main()
    background.OUTPUT_DIR = event / 'noise_background'
    background.CHECKPOINT, background.DEVICE = CHECKPOINT, DEVICE
    background.PSD_FFT_SECONDS = batch.PSD_FFT_SECONDS
    background.PEAK_SEARCH_SECONDS = batch.PEAK_SEARCH_SECONDS
    background.TAPER_ALPHA = batch.TAPER_ALPHA
    background.main()
    batch.write_json(RUN_ROOT / 'diagnostics_complete.json', dict(event_dir=str(event.resolve()),
        note='SNR gain selection is biased; background is a single-frame fixed-template diagnostic, not detection efficiency.'))
    print(f'Done. Figures: {event}/residual_gaussian and {event}/noise_background', flush=True)


def main():
    import os
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    import bilby
    import torch
    from gwpy.timeseries import TimeSeries  # Fail before the expensive search if GWF is unavailable.
    import run_batch_snrs as batch
    import draw_hyperparameters_LHS_v7 as lhs
    import draw_CBC_params_diff_seconds_no_snr_cut as cbc
    from denoiser_model import WaveUNetDenoiser, FixedASDWhitening, PreprocessConfig
    if (NUM_POPULATIONS < 1 or EVENTS_PER_POPULATION < 1
            or not np.isfinite([REQUIRED_GAIN, MAX_ORIGINAL_SNR]).all()
            or REQUIRED_GAIN <= 1 or MAX_ORIGINAL_SNR <= 0):
        raise ValueError('Require positive counts, MAX_ORIGINAL_SNR > 0 and REQUIRED_GAIN > 1')
    for name in ('NUM_POPULATIONS', 'EVENTS_PER_POPULATION', 'MAX_SELECTION_SNR',
                 'HYPER_SEED', 'CBC_SEED', 'NOISE_SEED', 'DEVICE', 'ASD_FILE', 'CHECKPOINT'):
        setattr(batch, name, globals()[name])
    for name in ('PSD_FFT_SECONDS', 'OFFSOURCE_PADDING_SECONDS', 'EDGE_EXCLUSION_SECONDS', 'TAPER_ALPHA'):
        setattr(batch.snr, name, getattr(batch, name))
    asd = np.loadtxt(ASD_FILE)
    if (asd.ndim != 2 or asd.shape[1] != 2 or not np.isfinite(asd).all()
            or np.any(np.diff(asd[:, 0]) <= 0) or np.any(asd[:, 1] <= 0)):
        raise ValueError('Invalid ASD')
    ckpt = torch.load(str(CHECKPOINT), map_location='cpu', weights_only=True)
    args = ckpt['args']
    if args['fs'] != batch.FS or args['segment_sec'] != batch.DURATION:
        raise ValueError('Checkpoint requires different sampling frequency or duration')
    manifest = dict(batch_settings={k: v for k, v in vars(batch).items()
        if k.isupper() and isinstance(v, (int, float, str, bool))},
        required_gain=REQUIRED_GAIN, maximum_original_snr=MAX_ORIGINAL_SNR,
        checkpoint_sha256=batch.sha256(CHECKPOINT),
        asd_sha256=batch.sha256(ASD_FILE), checkpoint_args=args)
    config_path = RUN_ROOT / 'run_config.json'
    if RUN_ROOT.exists():
        if not RESUME or not config_path.is_file() or read_json(config_path) != manifest:
            raise ValueError('Existing run configuration differs; use a new RUN_ROOT')
    else:
        RUN_ROOT.mkdir(parents=True)
        batch.write_json(config_path, manifest)
    if (RUN_ROOT / 'diagnostics_complete.json').is_file():
        print(f'Already complete: {RUN_ROOT / "selected_event"}', flush=True)
        return
    hit_file = RUN_ROOT / 'hit.json'
    if hit_file.is_file():
        del ckpt
        diagnose(RUN_ROOT / 'selected_event', batch)
        return
    hyper_path = RUN_ROOT / 'hyperparameters.npz'
    if not hyper_path.is_file():
        lhs.save_joint_hyperparameters(hyper_path, n_samples=NUM_POPULATIONS, seed=HYPER_SEED)
    with np.load(hyper_path, allow_pickle=False) as data:
        hypers = [{k: float(data[k][i]) for k in lhs.PARAMETER_NAMES} for i in range(NUM_POPULATIONS)]
    for name in ('MINIMUM_FREQUENCY', 'REFERENCE_FREQUENCY', 'WAVEFORM_APPROXIMANT', 'SNR_FREQUENCY_POINTS'):
        setattr(batch.select, name, getattr(batch, name))
    batch.select.ASD_FILE = ASD_FILE
    low, high = max(batch.MINIMUM_FREQUENCY, asd[0, 0]), min(batch.FS / 2, asd[-1, 0])
    fmin, fmax = max(low, args['fmin']), min(high, args['fmax'])
    if not 0 < fmin < fmax:
        raise ValueError('No common analysis band')
    network = batch.select.build_snr_network(low, high)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if DEVICE == 'auto' else DEVICE)
    model = WaveUNetDenoiser(in_ch=2, out_ch=2, base=args['base_channels'], depth=args['depth'],
                            kernel=args['kernel_size'], use_lstm=args['use_lstm'])
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device).eval()
    del ckpt
    whitening = FixedASDWhitening(str(ASD_FILE), PreprocessConfig(fs=int(batch.FS),
        fmin=args['fmin'], fmax=args['fmax'], use_whitening=args['use_whitening']))
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
    for ifo in ifos:
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=str(ASD_FILE))
    generator = bilby.gw.WaveformGenerator(duration=batch.DURATION, sampling_frequency=batch.FS,
        start_time=batch.START_TIME, frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=dict(waveform_approximant=batch.WAVEFORM_APPROXIMANT,
            reference_frequency=batch.REFERENCE_FREQUENCY, minimum_frequency=batch.MINIMUM_FREQUENCY))
    log_path = RUN_ROOT / 'search_results.csv'
    old_rows = []
    if log_path.is_file():
        with log_path.open(encoding='utf-8', newline='') as handle:
            old_rows = list(csv.DictReader(handle))
    tried = {(int(r['population']), int(r['pool']), int(r['event_index'])) for r in old_rows}
    for population, hyper in enumerate(hypers):
        folder = RUN_ROOT / f'pop{population:05d}'
        folder.mkdir(exist_ok=True)
        candidates = batch.rank_population(population, hyper, folder, network, cbc)
        tested = sum(int(r['population']) == population for r in old_rows)
        for candidate in candidates:
            if tested >= EVENTS_PER_POPULATION:
                break
            pool, index = candidate['pool'], candidate['event_index']
            if (population, pool, index) in tried:
                continue
            p = candidate['injection_parameters']
            seed = int(np.random.SeedSequence([NOISE_SEED, population, pool, index]).generate_state(1)[0])
            np.random.seed(seed)
            bilby.core.utils.random.seed(seed)
            for ifo in ifos:
                ifo.minimum_frequency = batch.NOISE_MINIMUM_FREQUENCY
            ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=batch.FS,
                duration=batch.DURATION, start_time=batch.START_TIME)
            noise = np.asarray([ifo.time_domain_strain.copy() for ifo in ifos])
            for ifo in ifos:
                ifo.minimum_frequency = batch.MINIMUM_FREQUENCY
            try:
                pol = generator.frequency_domain_strain(p)
                signal = np.asarray([np.fft.irfft(ifo.get_detector_response(pol, p),
                    n=round(batch.FS * batch.DURATION)) * batch.FS for ifo in ifos])
                if not np.isfinite(signal).all() or not all(np.any(v) for v in signal):
                    raise ValueError('Invalid waveform')
            except Exception as exc:
                with (folder / 'waveform_failures.jsonl').open('a', encoding='utf-8') as handle:
                    handle.write(json.dumps(dict(pool=pool, event_index=index, error=str(exc))) + '\n')
                continue
            print(f'Population {population}, event {tested + 1}: full-frame inference ({device})', flush=True)
            denoised = batch.infer_full_frame(model, signal + noise, whitening, args, device)
            scores, _ = batch.measure_snrs(signal, noise, denoised, batch.FS,
                                          candidate['sample_bounds'], fmin, fmax)
            hit = is_hit(scores)
            row = dict(population=population, pool=pool, event_index=index, noise_seed=seed,
                       **scores, model_over_original=scores['snr_model'] / scores['snr_original'])
            print(f'  original={scores["snr_original"]:.6f}, manual={scores["snr_manual"]:.6f}, '
                  f'model={scores["snr_model"]:.6f}, gain={row["model_over_original"]:.3f}', flush=True)
            if hit:
                # Commit the hit only after all selected data is safely written.
                event = save_bundle(batch, candidate, row, signal, noise, denoised, args)
                batch.write_json(hit_file, dict(row=row, candidate=candidate, hyperparameters=hyper,
                    band_hz=[float(fmin), float(fmax)], required_gain=REQUIRED_GAIN,
                    maximum_original_snr=MAX_ORIGINAL_SNR))
            with log_path.open('a', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            tested += 1
            if hit:
                print('Gain and original-SNR conditions met. Search stopped; running diagnostics.', flush=True)
                del model, signal, noise, denoised, ifos, generator, network
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                diagnose(event, batch)
                return
            del signal, noise, denoised
        if tested < EVENTS_PER_POPULATION:
            raise RuntimeError(f'Population {population}: insufficient valid waveforms; inspect failures')
    batch.write_json(RUN_ROOT / 'no_hit.json', dict(tested=NUM_POPULATIONS * EVENTS_PER_POPULATION,
        required_gain=REQUIRED_GAIN, maximum_original_snr=MAX_ORIGINAL_SNR,
        note='No event met both conditions within search budget. No diagnostic plots generated.'))
    print(f'No >= {REQUIRED_GAIN:g}x event with original SNR <= {MAX_ORIGINAL_SNR:g} found. See {log_path}', flush=True)


if __name__ == '__main__':
    main()
