from mpi4py import MPI
from model import SelfSustainedPushPull
from experiments import create_experiment_of_StaticImages, create_optostim_experiment
from mozaik.controller import run_workflow
import os
import pyNN.nest  # Register the PyNN NEST backend before loading the native module.
from mozaik.sheets.direct_stimulator import DirectStimulator, OpticalStimulatorArrayChR

mpi_comm = MPI.COMM_WORLD

# Worker datastores have no recordings, so their stimulus deduplication cannot
# work. Keep auxiliary stimulation arrays on the recording rank.
if mpi_comm.rank != 0:
    OpticalStimulatorArrayChR.save_to_datastore = DirectStimulator.save_to_datastore

import nest

nest.Install("stepcurrentmodule")

if int(os.environ.get("STIM_SHIFT", "0")):
    from shifts import sampled_image
    import mozaik.sheets.direct_stimulator as ds

    ds.image_stim = lambda x, y, p: sampled_image(x, y, p, int(os.environ["STIM_SHIFT"]))

data_store, model = run_workflow(
    "LSV1M",
    SelfSustainedPushPull,
    create_experiment_of_StaticImages
    if os.environ["STIM_KIND"] == "visual"
    else create_optostim_experiment,
)

# The workflow saves the completed datastore on rank zero.
mpi_comm.Barrier()
