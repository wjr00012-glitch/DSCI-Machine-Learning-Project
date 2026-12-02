"""Reproduce the core MNE-Python MEG/EEG overview workflow.

Uses MNE's public sample dataset. The first run downloads a large dataset.
"""
from pathlib import Path
import mne

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    print("MNE version:", mne.__version__)
    sample_data_path = mne.datasets.sample.data_path()
    raw_fname = sample_data_path / "MEG" / "sample" / "sample_audvis_raw.fif"
    raw = mne.io.read_raw_fif(raw_fname, preload=False)
    print(raw)
    print("Channel types:", raw.get_channel_types(unique=True))
    print("Sampling frequency:", raw.info["sfreq"])
    print("Duration (seconds):", raw.times[-1])

    # Basic inspection, filtering, event extraction, epoching, and averaging.
    raw.plot(duration=5, n_channels=20, show=False)
    import matplotlib.pyplot as plt
    plt.savefig(OUT / "raw_overview.png", dpi=140)
    plt.close("all")

    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    event_id = {"auditory/left": 1, "auditory/right": 2,
                "visual/left": 3, "visual/right": 4}
    picks = mne.pick_types(raw.info, meg=True, eeg=False, stim=False, eog=True,
                           exclude="bads")
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=-0.2, tmax=0.5,
                        baseline=(None, 0), picks=picks, preload=True,
                        reject_by_annotation=True, verbose=False)
    evoked = epochs.average()
    print(epochs)
    print(evoked)
    evoked.plot(show=False)
    plt.savefig(OUT / "evoked_response.png", dpi=140)
    plt.close("all")
    print("Saved overview plots to", OUT.resolve())

if __name__ == "__main__":
    main()
