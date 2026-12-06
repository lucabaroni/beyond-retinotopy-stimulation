"""Export spike times in the original [0, 560) ms analysis window."""
import argparse
import gc
import pickle
from pathlib import Path
import h5py
import numpy as np
from mpi4py import MPI

SHEETS = {"V1_Exc_L2/3": "V1_Exc_L23", "V1_Inh_L2/3": "V1_Inh_L23"}


def load_block(directory):
    with (directory / "datastore.recordings.pickle").open("rb") as stream:
        block = pickle.load(stream)
    for segment in block.segments:
        segment.full = False
        segment.datastore_path = str(directory)
    return block


def align(values, actual_ids, expected_ids):
    actual_ids, expected_ids = np.asarray(actual_ids), np.asarray(expected_ids)
    if len(np.unique(actual_ids)) != len(actual_ids):
        raise ValueError("Duplicate recorded neuron identities")
    if len(np.unique(expected_ids)) != len(expected_ids):
        raise ValueError("Duplicate reference neuron identities")
    if not np.array_equal(np.sort(actual_ids), np.sort(expected_ids)):
        raise ValueError("Recorded neuron identities differ from reference")
    lookup = {int(value): index for index, value in enumerate(actual_ids)}
    return np.asarray(values)[[lookup[int(value)] for value in expected_ids]]


def stimulus_segments(block):
    from mozaik.tools.mozaik_parametrized import MozaikParametrized

    result = {}
    for segment in block.segments:
        if segment.null or segment.annotations["sheet_name"] not in SHEETS:
            continue
        stimulus = MozaikParametrized.idd(segment.annotations["stimulus"])
        if stimulus.direct_stimulation_name != "OpticalStimulatorArrayChR":
            continue
        signal = stimulus.direct_stimulation_parameters.stimulating_signal_parameters
        key = (segment.annotations["sheet_name"], Path(signal.image_path).stem, int(stimulus.trial))
        if key in result:
            raise ValueError(f"Duplicate segment: {key}")
        result[key] = segment
    return result


def visual_segments(block):
    from mozaik.tools.mozaik_parametrized import MozaikParametrized

    segments = {}
    for segment in block.segments:
        sheet = segment.annotations["sheet_name"]
        if segment.null or sheet not in SHEETS:
            continue
        stimulus = MozaikParametrized.idd(segment.annotations["stimulus"])
        if stimulus.name != "StaticImage":
            continue
        key = (sheet, Path(stimulus.image_path).stem, int(stimulus.trial))
        if key in segments:
            raise ValueError(f"Duplicate visual segment {key}")
        segments[key] = segment
    return segments


def window_rates(task, expected_ids):
    directory = Path(task["datastore_path"])
    with (directory / (task["identifier"] + ".pickle")).open("rb") as stream:
        main = pickle.load(stream)
    main_stop = main.t_stop
    duration = float((main.t_stop - main.t_start).rescale("ms").magnitude)
    if not np.isclose(duration, 560, rtol=0, atol=1e-8):
        raise ValueError(f"Unexpected stimulus duration {duration}")
    counts = np.zeros(len(expected_ids), dtype=np.int64)
    for identifier in (task["identifier"], task["preceding"], task["following"]):
        if identifier == task["identifier"]:
            raw = main
            offset_ms = 0.0
        else:
            with (directory / (identifier + ".pickle")).open("rb") as stream:
                raw = pickle.load(stream)
            offset = -raw.t_stop if identifier == task["preceding"] else main_stop
            offset_ms = float(offset.rescale("ms").magnitude)
        raw_ids = [train.annotations["source_id"] for train in raw.spiketrains]
        # PyNN stores these recordings in ms. Keeping the archived operation
        # order preserves its floating-point behavior at the window endpoints.
        if any(str(train.units) != "1.0 ms" for train in raw.spiketrains):
            raise ValueError("Expected the archived millisecond spike time units")
        shifted = (train.magnitude + offset_ms for train in raw.spiketrains)
        observed = np.fromiter(
            (np.count_nonzero((times >= 0) & (times < 560)) for times in shifted),
            dtype=np.int64,
            count=len(raw_ids),
        )
        counts += align(observed, raw_ids, expected_ids)
    return counts / 560 * 1000


def tasks_for(directory, kind, trials, names):
    current = load_block(directory)
    segments = (visual_segments if kind == "visual" else stimulus_segments)(current)
    expected = {
        (sheet, name, trial) for sheet in SHEETS for name in names for trial in range(trials)
    }
    if set(segments) != expected:
        raise ValueError(f"Unexpected stimulus or trial coverage in {directory}")
    from mozaik.tools.mozaik_parametrized import MozaikParametrized

    neighbors = {}
    selected_identifiers = {segment.identifier for segment in segments.values()}
    for sheet in SHEETS:
        ordered = [
            segment
            for segment in current.segments
            if segment.identifier in selected_identifiers
            and segment.annotations["sheet_name"] == sheet
        ]
        blanks = {
            (segment.annotations["sheet_name"], segment.annotations["stimulus"]): segment
            for segment in current.segments
            if segment.null
        }
        preceding = [blanks[(sheet, segment.annotations["stimulus"])] for segment in ordered]
        internal = []
        for segment in current.segments:
            if segment.null or segment.annotations["sheet_name"] != sheet:
                continue
            stimulus = MozaikParametrized.idd(segment.annotations["stimulus"])
            if stimulus.name == "InternalStimulus" and stimulus.direct_stimulation_name is None:
                internal.append(segment)
        # Optical trials also use InternalStimulus. The archived visual
        # fallback denotes the unstimulated initialization segment.
        following = preceding[1:] + [internal[-1]]
        for before, segment, after in zip(preceding, ordered, following):
            neighbors[segment.identifier] = (before.identifier, after.identifier)
    tasks = [
        dict(
            key=key,
            datastore_path=str(directory),
            identifier=segments[key].identifier,
            preceding=neighbors[segments[key].identifier][0],
            following=neighbors[segments[key].identifier][1],
        )
        for key in sorted(segments)
    ]
    return tasks, {sheet: np.asarray(current.annotations["neuron_ids"][sheet]) for sheet in SHEETS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datastore", type=Path)
    parser.add_argument("kind", choices=("visual", "optical"))
    parser.add_argument("trials", type=int)
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    suffix = "*.png" if args.kind == "visual" else "*.npy"
    names = sorted(p.stem for p in args.images.glob(suffix))
    prepared = tasks_for(args.datastore, args.kind, args.trials, names) if comm.rank == 0 else None
    tasks, ids = comm.bcast(prepared)
    local = []
    for task in tasks[comm.rank :: comm.size]:
        key = task["key"]
        local.append((key, window_rates(task, ids[key[0]])))
        gc.collect()
    gathered = comm.gather(local)
    if comm.rank == 0:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        temporary = args.output.with_suffix(".partial.h5")
        with h5py.File(temporary, "w") as f:
            f.attrs["units"] = "Hz"
            f.create_dataset("stimulus_names", data=names, dtype=h5py.string_dtype())
            f.create_dataset("trial_ids", data=np.arange(args.trials))
            for sheet, label in SHEETS.items():
                f.create_dataset(label + "_neuron_ids", data=ids[sheet])
                f.create_dataset(
                    label,
                    (args.trials, len(names), len(ids[sheet])),
                    dtype="f8",
                    compression="gzip",
                    compression_opts=1,
                )
            for batch in gathered:
                for (sheet, name, trial), rates in batch:
                    f[SHEETS[sheet]][trial, names.index(name)] = rates
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
