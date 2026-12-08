"""Export the recorded initialization fixture when run explicitly."""

from pathlib import Path

import numpy as np

if __name__ == "__main__":
    np.savetxt("box_init_pose.txt", np.load(Path(__file__).with_suffix(".npy")))
