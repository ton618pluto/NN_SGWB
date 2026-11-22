"""Resume PE after run_denoised_pe has saved the denoised data bundle."""
from pathlib import Path
import run_bilby_pe as pe

EVENT_DIR = Path(__file__).resolve().parent / 'runs/v100_single_event/single_event/pop00000_noise00001/denoised_comparison/short_event'
NPOOL = 4

if __name__ == '__main__':
    pe.EVENT_DIR=EVENT_DIR
    pe.OUTPUT_DIR=EVENT_DIR/'bilby_pe_dynesty30'
    pe.LABEL='denoised_exploratory'
    pe.NPOOL=NPOOL
    pe.main()
