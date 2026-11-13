"""src/common/plot_theme.py

The thesis plot theme that ten figure scripts each set up with the same four lines
(font size 11, top and right spines off, 200 dpi). One definition now; the palette the scripts
share (SVM orange, RF light orange, ResNet-SE blue, ensemble green) is recorded here as well.
"""
import matplotlib.pyplot as plt

THESIS_RCPARAMS = {"font.size": 11, "axes.spines.top": False,
                   "axes.spines.right": False, "figure.dpi": 200}

SVM, RF, RESNET_SE, ENSEMBLE = "#e07b39", "#f0a860", "#2e6f9e", "#3a923a"


def thesis_style():
    """Apply the thesis rcParams (identical to the four-key update the scripts used to carry)."""
    plt.rcParams.update(THESIS_RCPARAMS)
