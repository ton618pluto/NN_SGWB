from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import bilby
import gwpy
import gwpy.timeseries as ts
import numpy as np
import pandas as pd

import calculate_frame_event_snrs_gwfast as gwfast_tools


bilby.core.utils.setup_logger(log_level="warning")
logging.getLogger("bilby").setLevel(logging.WARNING)
logging.getLogger("bilby.gw").setLevel(logging.WARNING)


@contextmanager
def suppress_c_stderr():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    stderr_fd = os.dup(2)
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)
        os.close(devnull_fd)


# ---------------------------- User controls ----------------------------
SNR_THRESH = 12.0
SAVE_SNR_DIAGNOSTICS = True
PRINT_SNR_ARRAY = True

START_POPULATION = 0
SAMPLING_FREQUENCY = 512
VERSION = "v100"
NUM_POPULATIONS = 300_000
ALL_JOBS = 2  # Number of 2048-s frames + 1.
MAX_WORKERS = 1

SCRIPT_DIR = Path(__file__).resolve().parent
O4_ASD_PATH = SCRIPT_DIR / "O4_mock.txt"
INPUT_DIR = SCRIPT_DIR / "parameter_sampling_train" / VERSION
OUTPUT_BASE_DIR = (
    SCRIPT_DIR
    / "training_set"
    / f"{VERSION}_o4_mock_gwfast_snr"
    / "training_set0"
)

_O4_PSD = None
_GWFAST_NETWORK = None


def get_o4_psd():
    global _O4_PSD
    if _O4_PSD is None:
        if not O4_ASD_PATH.exists():
            raise FileNotFoundError(f"O4 ASD file not found: {O4_ASD_PATH}")
        _O4_PSD = bilby.gw.detector.PowerSpectralDensity(
            asd_file=str(O4_ASD_PATH)
        )
    return _O4_PSD


def get_gwfast_network():
    global _GWFAST_NETWORK
    if _GWFAST_NETWORK is None:
        _GWFAST_NETWORK = gwfast_tools._build_network()
    return _GWFAST_NETWORK


# gwfast计算SNR
def calculate_frame_snrs_gwfast(selected: dict[str, np.ndarray]):
    event_count = len(selected["tc"])
    if event_count == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy()

    gwfast_events = gwfast_tools._build_gwfast_events(selected)
    h1_snr, l1_snr, network_snr = gwfast_tools._calculate_snrs(
        get_gwfast_network(), gwfast_events
    )
    for name, values in {
        "H1": h1_snr,
        "L1": l1_snr,
        "network": network_snr,
    }.items():
        if values.shape != (event_count,) or not np.all(np.isfinite(values)):
            raise RuntimeError(
                f"Invalid GWFAST {name} SNR array: shape={values.shape}, "
                f"expected=({event_count},)"
            )
    return h1_snr, l1_snr, network_snr


def _population_labels(parameters: np.lib.npyio.NpzFile) -> dict[str, float]:
    names = [
        "zp",
        "alpha_z",
        "beta_z",
        "alpha_m",
        "m_max",
        "delta_m",
        "m_min",
        "lambda_peak",
        "mu_m",
        "sigma_m",
        "beta_q",
    ]
    try:
        return {name: float(parameters[f"true_{name}"]) for name in names}
    except KeyError:
        return {name: float(parameters[name]) for name in names}


def _estimated_start_time(tc, m1, m2, minimum_frequency):
    mtsun_si = 4.925491025543576e-6
    f0 = minimum_frequency - 1.0
    chirp_mass = (m1 * m2) ** (3.0 / 5.0) / (m1 + m2) ** (1.0 / 5.0)
    coefficient = 5.0 ** (3.0 / 8.0) / (8.0 * np.pi)
    return tc - (f0 / coefficient) ** (-8.0 / 3.0) * (
        chirp_mass * mtsun_si
    ) ** (-5.0 / 3.0)


def _save_snr_diagnostics(
    output_base_dir: str,
    sample_id: str,
    event_indices: np.ndarray,
    h1_snr: np.ndarray,
    l1_snr: np.ndarray,
    network_snr: np.ndarray,
    frame_start: float,
    frame_end: float,
    overlapping_event_count: int,
) -> None:
    output_dir = Path(output_base_dir) / "snr_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{sample_id}_gwfast_snr"
    array_path = output_dir / f"{stem}.npy"
    archive_path = output_dir / f"{stem}.npz"
    text_path = output_dir / f"{stem}.txt"

    np.save(array_path, network_snr)
    np.savez_compressed(
        archive_path,
        event_index=event_indices,
        snr_H1=h1_snr,
        snr_L1=l1_snr,
        snr_network=network_snr,
        frame_start_seconds=np.asarray(frame_start),
        frame_end_seconds=np.asarray(frame_end),
        snr_threshold=np.asarray(SNR_THRESH),
        waveform_model=np.asarray("IMRPhenomXAS"),
        snr_backend=np.asarray("GWFAST"),
        asd_path=np.asarray(str(O4_ASD_PATH)),
        frequency_points=np.asarray(gwfast_tools.SNR_FREQUENCY_POINTS),
    )

    minimum = float(network_snr.min()) if network_snr.size else None
    maximum = float(network_snr.max()) if network_snr.size else None
    lines = [
        f"Sample ID: {sample_id}",
        f"Frame interval [s]: [{frame_start:.6f}, {frame_end:.6f})",
        "Frame waveform generation/injection backend: Bilby",
        "Optimal-SNR selection backend: GWFAST",
        "Waveform model: IMRPhenomXAS",
        "Detector network: H1 + L1",
        f"ASD: {O4_ASD_PATH}",
        f"Frequency range [Hz]: {gwfast_tools.MINIMUM_FREQUENCY_HZ:g}-"
        f"{gwfast_tools.MAXIMUM_FREQUENCY_HZ:g}",
        f"Frequency integration points: {gwfast_tools.SNR_FREQUENCY_POINTS}",
        f"SNR threshold: {SNR_THRESH:.6f}",
        f"Number of overlapping events: {overlapping_event_count}",
        f"Number of valid SNR values: {network_snr.size}",
        (
            f"Minimum network SNR: {minimum:.10f}"
            if minimum is not None
            else "Minimum network SNR: N/A"
        ),
        (
            f"Maximum network SNR: {maximum:.10f}"
            if maximum is not None
            else "Maximum network SNR: N/A"
        ),
        "",
        "Network SNR array:",
        np.array2string(
            network_snr,
            precision=10,
            separator=", ",
            threshold=network_snr.size + 1,
            max_line_width=120,
        ),
        "",
        "event_index snr_H1 snr_L1 snr_network",
    ]
    for event_index, rho_h1, rho_l1, rho_network in zip(
        event_indices, h1_snr, l1_snr, network_snr
    ):
        lines.append(
            f"{int(event_index):d} {rho_h1:.10f} {rho_l1:.10f} "
            f"{rho_network:.10f}"
        )
    text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[{sample_id}] saved network SNR array: {array_path}")
    print(f"[{sample_id}] saved detailed SNR archive: {archive_path}")
    print(f"[{sample_id}] saved SNR report: {text_path}")


def process_population(population_index, input_dir, output_base_dir, config):
    duration = config["duration"]
    sampling_frequency = config["sampling_frequency"]
    minimum_frequency = config["minimum_frequency"]
    reference_frequency = config["reference_frequency"]
    all_jobs = config["all_jobs"]

    parameter_path = Path(input_dir) / f"CBC_params_example{population_index:05d}.npz"
    if not parameter_path.exists():
        return {
            "rows": [],
            "errored_event_entries": [],
            "pop_labels": None,
            "pop_idx": population_index,
        }

    results = []
    errored_event_entries = []
    with np.load(parameter_path, allow_pickle=False) as parameters:
        population_labels = _population_labels(parameters)
        parameter_arrays = {
            name: np.asarray(parameters[name], dtype=np.float64)
            for name in (
                "tc",
                "m1",
                "m2",
                "dL",
                "z",
                "ra",
                "dec",
                "psi",
                "phi_c",
                "iota",
            )
        }

    for sample_index, job_number in enumerate(range(1, all_jobs)):
        sample_id = f"pop{population_index:05d}_sample{sample_index:05d}"
        h1_path = Path(output_base_dir) / "H1" / f"H1-{sample_id}.gwf"
        l1_path = Path(output_base_dir) / "L1" / f"L1-{sample_id}.gwf"
        if h1_path.exists() and l1_path.exists():
            continue

        frame_start = (job_number - 1) * duration
        frame_end = frame_start + duration
        estimated_start = _estimated_start_time(
            parameter_arrays["tc"],
            parameter_arrays["m1"],
            parameter_arrays["m2"],
            minimum_frequency,
        )
        mask = (parameter_arrays["tc"] > frame_start) & (
            estimated_start < frame_end
        )
        selected = {
            name: values[mask] for name, values in parameter_arrays.items()
        }
        event_count = len(selected["tc"])

        h1_snr, l1_snr, network_snr = calculate_frame_snrs_gwfast(selected)
        event_indices = np.arange(event_count, dtype=np.int64)

        interferometers = bilby.gw.detector.InterferometerList(["H1", "L1"])
        o4_psd = get_o4_psd()
        for interferometer in interferometers:
            interferometer.minimum_frequency = minimum_frequency
            interferometer.sampling_frequency = sampling_frequency
            interferometer.duration = duration
            interferometer.power_spectral_density = o4_psd
        interferometers.set_strain_data_from_zero_noise(
            sampling_frequency=sampling_frequency,
            duration=duration,
            start_time=frame_start,
        )

        waveform_arguments = {
            "waveform_approximant": "IMRPhenomXAS",
            "reference_frequency": reference_frequency,
            "minimum_frequency": minimum_frequency,
        }
        skipped_strong = 0
        injected_weak = 0
        errored = 0

        for event_index in range(event_count):
            if network_snr[event_index] >= SNR_THRESH:
                skipped_strong += 1
                continue

            tc = selected["tc"][event_index]
            injection_parameters = {
                "mass_1": selected["m1"][event_index],
                "mass_2": selected["m2"][event_index],
                "a_1": 0.0,
                "a_2": 0.0,
                "luminosity_distance": selected["dL"][event_index],
                "psi": selected["psi"][event_index],
                "phase": selected["phi_c"][event_index],
                "geocent_time": tc,
                "ra": selected["ra"][event_index],
                "dec": selected["dec"][event_index],
                "theta_jn": selected["iota"][event_index],
                "tilt_1": 0.0,
                "tilt_2": 0.0,
                "phi_12": 0.0,
                "phi_jl": 0.0,
            }

            try:
                waveform_generator = bilby.gw.WaveformGenerator(
                    duration=duration,
                    sampling_frequency=sampling_frequency,
                    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
                    waveform_arguments=waveform_arguments,
                    parameter_conversion=(
                        bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters
                    ),
                )
                with suppress_c_stderr():
                    time_domain_strain = waveform_generator.time_domain_strain(
                        parameters=injection_parameters
                    )
                plus = np.roll(time_domain_strain["plus"], -512)
                cross = np.roll(time_domain_strain["cross"], -512)
                time = waveform_generator.time_array
                dt = time[1] - time[0]

                if tc <= frame_end:
                    event_duration = int((tc - frame_start) / dt)
                    plus_temp = np.zeros_like(plus)
                    cross_temp = np.zeros_like(cross)
                    plus_temp[-event_duration:] = plus[-event_duration:]
                    cross_temp[-event_duration:] = cross[-event_duration:]
                    plus, cross = plus_temp, cross_temp

                if tc >= frame_end:
                    index = int(abs(tc - frame_end) / dt)
                    remaining = plus.size - index
                    plus_temp = np.zeros_like(plus)
                    cross_temp = np.zeros_like(cross)
                    plus_temp[:remaining] = plus[:remaining]
                    cross_temp[:remaining] = cross[:remaining]
                    plus, cross = plus_temp, cross_temp

                frequency_domain_strain = {
                    "plus": np.fft.rfft(plus) * dt,
                    "cross": np.fft.rfft(cross) * dt,
                }
                interferometers.inject_signal(
                    injection_parameters,
                    injection_polarizations=frequency_domain_strain,
                    raise_error=False,
                )
                injected_weak += 1

                for interferometer in interferometers:
                    cut_index = int((tc - frame_start) * sampling_frequency)
                    if cut_index < len(interferometer.time_domain_strain):
                        interferometer.time_domain_strain[cut_index:] = 0
            except Exception as exc:
                errored += 1
                errored_event_entries.append(
                    f"pop_idx={population_index:05d}, sample_id={sample_id}, "
                    f"job={job_number}, event={event_index}, tc={tc:.10f}, "
                    f"m1={selected['m1'][event_index]:.10f}, "
                    f"m2={selected['m2'][event_index]:.10f}, "
                    f"dL={selected['dL'][event_index]:.10f}, error={exc}"
                )

        print(
            f"[{sample_id}] events={event_count}, errors={errored}, "
            f"injected={injected_weak}, skipped_strong={skipped_strong}"
        )
        if network_snr.size:
            if PRINT_SNR_ARRAY:
                print(
                    f"[{sample_id}] network SNR array:\n"
                    + np.array2string(
                        network_snr,
                        precision=10,
                        separator=", ",
                        threshold=network_snr.size + 1,
                        max_line_width=120,
                    )
                )
            print(f"[{sample_id}] minimum network SNR: {network_snr.min():.10f}")
            print(f"[{sample_id}] maximum network SNR: {network_snr.max():.10f}")
        else:
            print(f"[{sample_id}] no overlapping events")

        if SAVE_SNR_DIAGNOSTICS:
            _save_snr_diagnostics(
                output_base_dir,
                sample_id,
                event_indices,
                h1_snr,
                l1_snr,
                network_snr,
                frame_start,
                frame_end,
                event_count,
            )

        for interferometer in interferometers:
            channel_name = f"{interferometer.name}:TEST_INJ"
            channel = gwpy.detector.Channel(channel_name)
            injected_series = ts.TimeSeries(
                interferometer.time_domain_strain,
                times=interferometer.time_array,
                name=channel_name,
                channel=channel,
                dtype=float,
            )
            output_path = (
                Path(output_base_dir)
                / interferometer.name
                / f"{interferometer.name}-{sample_id}.gwf"
            )
            injected_series.write(output_path)

        results.append(
            {"sample_id": sample_id, "st": frame_start, **population_labels}
        )

    return {
        "rows": results,
        "errored_event_entries": errored_event_entries,
        "pop_labels": population_labels,
        "pop_idx": population_index,
    }


def generate_samples(max_workers=MAX_WORKERS):
    if SAMPLING_FREQUENCY != 512:
        raise ValueError(
            "The reused GWFAST configuration integrates to 256 Hz and therefore "
            "requires SAMPLING_FREQUENCY=512."
        )
    if not O4_ASD_PATH.exists():
        raise FileNotFoundError(f"O4 ASD file not found: {O4_ASD_PATH}")

    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    for detector_name in ("H1", "L1"):
        (OUTPUT_BASE_DIR / detector_name).mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_BASE_DIR / "train_idx.csv"
    error_log_path = OUTPUT_BASE_DIR / "errored_events_log.txt"
    config = {
        "duration": 2048,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "minimum_frequency": 10.0,
        "reference_frequency": 25.0,
        "all_jobs": ALL_JOBS,
    }

    print("Frame waveform generation/injection backend: Bilby")
    print("Optimal-SNR selection backend: GWFAST")
    print(f"O4 ASD: {O4_ASD_PATH}")
    print(f"Output directory: {OUTPUT_BASE_DIR}")
    print(f"Starting multiprocessing with max_workers={max_workers}")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_population,
                population_index,
                str(INPUT_DIR),
                str(OUTPUT_BASE_DIR),
                config,
            ): population_index
            for population_index in range(START_POPULATION, NUM_POPULATIONS)
        }
        for future in as_completed(futures):
            population_index = futures[future]
            try:
                worker_result = future.result()
                error_entries = worker_result["errored_event_entries"]
                if error_entries:
                    with error_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"pop_idx={worker_result['pop_idx']:05d}\n")
                        labels = worker_result["pop_labels"]
                        if labels is not None:
                            handle.write(
                                "hyperparameters: "
                                + ", ".join(
                                    f"{name}={value:.10f}"
                                    for name, value in labels.items()
                                )
                                + "\n"
                            )
                        for entry in error_entries:
                            handle.write(entry + "\n")
                        handle.write("\n")

                rows = worker_result["rows"]
                if rows:
                    frame = pd.DataFrame(rows)
                    frame.to_csv(
                        csv_path,
                        index=False,
                        mode="a" if csv_path.exists() else "w",
                        header=not csv_path.exists(),
                    )
                    print(f"population {population_index:05d} finished")
            except Exception as exc:
                print(f"population {population_index:05d} failed: {exc}")


if __name__ == "__main__":
    generate_samples()
