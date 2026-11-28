"""Run this file directly; edit the configuration below before running."""
from pathlib import Path
import importlib
import json
import sys

# ==================== 所有运行参数在这里修改 ====================
VERSION = 'v100'
NUM_POPULATIONS = 1
POPULATION_INDICES = list(range(NUM_POPULATIONS))  # 只做第一组时改成 [0]
HYPER_SEED = 42
CBC_SEED = 3333  # 每组使用 CBC_SEED + population
NOISE_SEED = 42  # 每对噪声使用 NOISE_SEED + noise_job
FIRST_NOISE_JOB = 1  # 每组各生成一对独立噪声
R0 = 320.0
MAX_SAMPLING_ATTEMPTS = 200
DURATION = 2048  # 秒，固定为 2048
SAMPLING_FREQUENCY = 2048.0  # Hz
START_TIME = 0.0  # GPS 秒；沿用现有 v100 的 0 起点，可换成实际 GPS 时间
NOISE_MINIMUM_FREQUENCY = 5.0
MINIMUM_FREQUENCY = 10.0
REFERENCE_FREQUENCY = 25.0
EXTRACT_SHORT_EVENT = True
SHORT_PADDING_SECONDS = 2.0
SHORT_TAIL_ENERGY_FRACTION = 1e-6
WAVEFORM_APPROXIMANT = 'IMRPhenomXAS'
MAX_NETWORK_SNR = 12.0  # Select the largest usable network SNR <= this value.
SNR_FREQUENCY_POINTS = 1000  # GWFAST frequency integration grid.
SCRIPTS = Path(__file__).resolve().parents[1]
ASD_FILE = SCRIPTS / 'O4_mock.txt'
RUN_ROOT = Path(__file__).resolve().parent / 'runs' / f'{VERSION}_single_event'
# RUN_ROOT 必须是新目录；重跑时改成例如 runs / 'v100_run2'。
# ============================================================


def generate_noise(job, root, asd_file):
    import bilby
    import numpy as np
    from gwpy.timeseries import TimeSeries

    seed = NOISE_SEED + job
    np.random.seed(seed)
    # Recent Bilby versions use their own Generator; seed both APIs.
    if hasattr(bilby.core.utils, 'random'):
        bilby.core.utils.random.seed(seed)
    ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
    for ifo in ifos:
        ifo.minimum_frequency = NOISE_MINIMUM_FREQUENCY
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(asd_file=str(asd_file))
    ifos.set_strain_data_from_power_spectral_densities(
        sampling_frequency=SAMPLING_FREQUENCY, duration=DURATION, start_time=START_TIME)
    for ifo in ifos:
        folder = root / f'noise_waveform_{ifo.name}'
        folder.mkdir(parents=True, exist_ok=True)
        TimeSeries(ifo.time_domain_strain, sample_rate=SAMPLING_FREQUENCY,
                   t0=START_TIME, unit='strain', channel=f'{ifo.name}:TEST_INJ').write(
            str(folder / f'{ifo.name}-STRAIN-{job:05d}-duration.gwf'), format='gwf')
    return seed


def main():
    if DURATION != 2048:
        raise ValueError('This pipeline requires DURATION=2048')
    if (not POPULATION_INDICES or len(set(POPULATION_INDICES)) != len(POPULATION_INDICES)
            or any(i < 0 or i >= NUM_POPULATIONS for i in POPULATION_INDICES)):
        raise ValueError('POPULATION_INDICES must be unique indices in NUM_POPULATIONS')
    if not 0 < NOISE_MINIMUM_FREQUENCY <= MINIMUM_FREQUENCY < SAMPLING_FREQUENCY / 2:
        raise ValueError('Invalid frequency configuration')
    if FIRST_NOISE_JOB < 1:
        raise ValueError('Invalid noise job')
    if not ASD_FILE.is_file():
        raise FileNotFoundError(ASD_FILE)
    if RUN_ROOT.exists():
        raise FileExistsError(f'Choose a new RUN_ROOT in the configuration: {RUN_ROOT}')
    # Import functions only; never execute legacy scripts' large main loops.
    sys.path.insert(0, str(SCRIPTS))
    import numpy as np
    import bilby
    from gwpy.timeseries import TimeSeries  # Check dependency before creating output.
    lhs = importlib.import_module('draw_hyperparameters_LHS_v7')
    cbc = importlib.import_module('draw_CBC_params_diff_seconds_no_snr_cut')
    select = importlib.import_module('generate_single_event')
    bilby.core.utils.setup_logger(log_level='WARNING')
    RUN_ROOT.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in globals().items()
              if k.isupper() and isinstance(v, (str, int, float, list, Path))}
    (RUN_ROOT / 'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    # Use a local snapshot of the ASD in every stage.
    asd = np.loadtxt(ASD_FILE)
    snapshot = RUN_ROOT / 'noise_asd.txt'
    np.savetxt(snapshot, asd)
    hyper_path = RUN_ROOT / 'hyperparameters' / f'joint_hyperparams_train_{VERSION}.npz'
    lhs.save_joint_hyperparameters(hyper_path, n_samples=NUM_POPULATIONS, seed=HYPER_SEED)
    print(f'[1/4] Hyperparameters saved: {hyper_path}', flush=True)
    select.PARAMETER_ROOT = RUN_ROOT / 'cbc_parameters'
    select.NOISE_ROOT = RUN_ROOT / 'noise_waveform'
    select.OUTPUT_ROOT = RUN_ROOT / 'single_event'
    select.ASD_FILE = snapshot
    select.MINIMUM_FREQUENCY = MINIMUM_FREQUENCY
    select.REFERENCE_FREQUENCY = REFERENCE_FREQUENCY
    select.WAVEFORM_APPROXIMANT = WAVEFORM_APPROXIMANT
    select.MAX_NETWORK_SNR = MAX_NETWORK_SNR
    select.SNR_FREQUENCY_POINTS = SNR_FREQUENCY_POINTS
    completed = []
    with np.load(hyper_path, allow_pickle=False) as hyper:
        for population in POPULATION_INDICES:
            parameters = {k: float(hyper[k][population]) for k in lhs.PARAMETER_NAMES}
            print(f'[2/4] Sampling CBC population {population}', flush=True)
            cbc.run_parameter_sampling_seconds_no_snr_cut(
                output_dir=str(select.PARAMETER_ROOT), sample_id=population,
                total_duration_seconds=DURATION, R0=R0, seed=CBC_SEED + population,
                max_attempts=MAX_SAMPLING_ATTEMPTS, **parameters)
            job = FIRST_NOISE_JOB + population
            print(f'[3/4] Generating noise pair {job}', flush=True)
            seed = generate_noise(job, select.NOISE_ROOT, snapshot)
            select.NOISE_JOB = job
            print(f'[4/4] Selecting one loud event for population {population}', flush=True)
            output = select.run_population(population, provenance=dict(
                version=VERSION, hyperparameters_file=str(hyper_path.resolve()),
                hyper_seed=HYPER_SEED, cbc_seed=CBC_SEED + population, noise_seed=seed,
                noise_job=job, noise_minimum_frequency=NOISE_MINIMUM_FREQUENCY,
                bilby_version=bilby.__version__, numpy_version=np.__version__))
            if EXTRACT_SHORT_EVENT:
                from extract_event_segment import extract_segment
                extract_segment(output, padding=SHORT_PADDING_SECONDS,
                                tail_fraction=SHORT_TAIL_ENERGY_FRACTION)
            completed.append(dict(population=population, output=str(output.resolve())))
            (RUN_ROOT / 'completed.json').write_text(json.dumps(completed, indent=2), encoding='utf-8')
    print(f'Finished {len(completed)} populations. Output: {RUN_ROOT}', flush=True)


if __name__ == '__main__':
    main()
