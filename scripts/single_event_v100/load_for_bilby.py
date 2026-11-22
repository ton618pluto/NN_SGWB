"""Load a generated event for subsequent Bilby parameter estimation."""
import json
from pathlib import Path

# 修改为要分析的那一组目录，直接运行本文件即可检查读取结果。
EVENT_DIR = Path(__file__).resolve().parent / 'runs/v100_single_event/single_event/pop00000_noise00001/short_event'


def load_event(event_dir=EVENT_DIR):
    import bilby
    from gwpy.timeseries import TimeSeries

    event_dir = Path(event_dir)
    config = json.loads((event_dir / 'bilby_analysis_config.json').read_text(encoding='utf-8'))
    injection_parameters = json.loads((event_dir / config['injection_parameters_file']).read_text(encoding='utf-8'))
    ifos = bilby.gw.detector.InterferometerList(config['detectors'])
    for ifo in ifos:
        series = TimeSeries.read(str(event_dir / config['gwf_files'][ifo.name]),
                                 channel=config['channels'][ifo.name])
        if (float(series.sample_rate.value) != config['sampling_frequency']
                or abs(float(series.t0.value) - config['start_time']) > min(1e-6, .01/config['sampling_frequency'])
                or len(series) != round(config['duration'] * config['sampling_frequency'])):
            raise ValueError(f'{ifo.name}: GWF metadata disagrees with saved configuration')
        # Normalize sub-microsecond GWF timestamp rounding to the saved grid.
        series.t0 = config['start_time']
        ifo.minimum_frequency = config['minimum_frequency']
        ifo.maximum_frequency = config['maximum_frequency']
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
            asd_file=str(event_dir / config['asd_file']))
        ifo.strain_data.set_from_gwpy_timeseries(series)
    generator = bilby.gw.WaveformGenerator(
        duration=config['duration'], sampling_frequency=config['sampling_frequency'],
        start_time=config['start_time'],
        frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments={k: config[k] for k in
                            ('waveform_approximant', 'reference_frequency', 'minimum_frequency')})
    return ifos, generator, injection_parameters, config


if __name__ == '__main__':
    interferometers, waveform_generator, injection_parameters, analysis_config = load_event()
    print('Loaded detectors:', [ifo.name for ifo in interferometers])
    print('Injection parameters:', injection_parameters)
    print('Ready to define priors and a Bilby likelihood; no sampler has been run.')
