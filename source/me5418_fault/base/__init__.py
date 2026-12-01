"""The base Go2 task the agent builds on: environment, reward terms and weights, randomization, robot and motor model.

Taken from iit-DLSLab/fault-locomotion-isaaclab v2.3.2 (commit a85654c, BSD-3-Clause, see LICENSE in this folder;
pace_actuator*.py are Apache-2.0, see their headers and LICENSE_APACHE-2.0). Formulas and values are unchanged. Only what this
project uses is kept: the other robots and the hyperparameter tuner are removed, the folders are flattened and the imports
adjusted. The docstrings and most comments describing the terms were added by us. Our own task, in the parent package, subclasses these files.

Importing this package needs no Isaac Lab; its modules do.
"""
