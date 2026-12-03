"""Display names for the patient prototypes shown in the app.

The prototypes are stored under the names used in the modelling notebooks
(for example "Ideal"). Some names read better differently in the app, so they
are renamed here, in one place, when the data are loaded. This avoids
retraining or re-running notebooks just to change a label.
"""

RENAMED = {"Ideal": "Highly Thrombolysable"}
DEFAULT_PROTOTYPE = RENAMED["Ideal"]   # The prototype each page starts from


def display_name(name):
    """App name for a prototype stored under its notebook name."""
    return RENAMED.get(name, name)


def rename_prototypes(prototypes):
    """Copy of a {notebook name: details} dict, keyed by app names, in the same order."""
    return {display_name(name): details for name, details in prototypes.items()}
