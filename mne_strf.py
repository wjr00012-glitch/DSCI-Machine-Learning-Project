"""Starting point for MNE's STRF estimation tutorial.

The linked MNE tutorial uses a specific continuous-data example and may change
between MNE releases. This script verifies the environment and points to the
official tutorial. Follow the tutorial cells locally to reproduce its exact
STRF result rather than silently substituting a different analysis.
"""
import mne

def main():
    print("MNE version:", mne.__version__)
    print("Open the official tutorial:")
    print("https://mne.tools/stable/auto_tutorials/machine-learning/30_strf.html")
    print("\nSTRF = spectro-temporal receptive field. The tutorial models how")
    print("stimulus features across time relate to a neural response.")
    print("\nRun the tutorial cells in a notebook, save the notebook in this")
    print("folder, and record any version/API changes you needed to make.")

if __name__ == "__main__":
    main()
