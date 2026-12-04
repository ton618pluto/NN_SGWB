from pathlib import Path
import importlib.util
import sys
import types
import json
import tempfile
import numpy as np

path = Path('scripts/single_event_v100/search_snr_gain/run_search.py')
spec = importlib.util.spec_from_file_location('search_gain_check', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
assert not m.is_hit(dict(snr_original=2., snr_model=19.99))
assert m.is_hit(dict(snr_original=2., snr_model=20.))
assert m.is_hit(dict(snr_original=2., snr_model=20.01))
for x in [0, float('nan'), -1]:
    try:
        m.is_hit(dict(snr_original=x, snr_model=20))
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid SNR accepted')

storage = {}
class Series:
    def __init__(self, values, sample_rate, t0, **kwargs):
        self.value = np.array(values, copy=True)
        self.sample_rate = types.SimpleNamespace(value=sample_rate)
        self.t0 = types.SimpleNamespace(value=t0)
    def __len__(self):
        return len(self.value)
    def write(self, path, **kwargs):
        storage[path] = self
    @classmethod
    def read(cls, path, **kwargs):
        return storage[path]

sys.modules['gwpy'] = types.ModuleType('gwpy')
sys.modules['gwpy.timeseries'] = types.SimpleNamespace(TimeSeries=Series)
def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')

with tempfile.TemporaryDirectory() as tmp:
    m.RUN_ROOT = Path(tmp)
    m.ASD_FILE = Path(tmp) / 'asd.txt'
    np.savetxt(m.ASD_FILE, [[1, 1], [4, 1]])
    batch = types.SimpleNamespace(FS=8., START_TIME=100., DURATION=2.,
        MINIMUM_FREQUENCY=1., REFERENCE_FREQUENCY=2., WAVEFORM_APPROXIMANT='test',
        write_json=write_json, sha256=lambda path: 'testhash', NOISE_AMPLITUDE_FACTOR=.1,
        EDGE_EXCLUSION_SECONDS=16., OFFSOURCE_PADDING_SECONDS=4., PSD_FFT_SECONDS=8.,
        PEAK_SEARCH_SECONDS=.1, TAPER_ALPHA=.02)
    signal = np.arange(32.).reshape(2, 16)
    noise = np.full_like(signal, 2.)
    denoised = signal * .7
    candidate = dict(sample_bounds=[4, 12], injection_parameters=dict(geocent_time=101.))
    event = m.save_bundle(batch, candidate, {}, signal, noise, denoised,
        dict(fmin=1., fmax=4., fs=8., segment_sec=2.))
    assert len(storage) == 10
    assert np.array_equal(storage[str(event / 'signal_plus_noise/H1/H1-single-event-2048s.gwf')].value,
                          signal[0] + noise[0])
    assert np.array_equal(storage[str(event / 'denoised_comparison/full_frame/L1/L1-denoised.gwf')].value,
                          denoised[1])
    short = json.loads((event / 'short_event/bilby_analysis_config.json').read_text())
    assert short['start_time'] == 100.5 and short['duration'] == 1.
    assert str(event / 'short_event' / short['gwf_files']['H1']) in storage
    calls = []
    residual = types.SimpleNamespace(main=lambda: calls.append('residual'))
    background = types.SimpleNamespace(main=lambda: calls.append('background'))
    sys.modules['plot_residual_gaussian'] = residual
    sys.modules['compare_noise_background'] = background
    m.diagnose(event, batch)
    assert calls == ['residual', 'background']
    assert (m.RUN_ROOT / 'diagnostics_complete.json').is_file()
    assert background.EVENT_DIR == event and residual.EVENT_DIR == event
print('PASS: >=10 boundary, invalid scores, bundle/crop contents, diagnostic dispatch')
