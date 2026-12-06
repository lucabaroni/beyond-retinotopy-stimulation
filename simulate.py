"""Submit one paper condition held, or run its simulator and spike export under Slurm."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOBS = json.loads((ROOT / "conditions.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=JOBS)
    parser.add_argument(
        "--first-image", action="store_true", help="One presentation for an installation check"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    job = JOBS[args.condition]
    work = Path(os.environ["STIM_WORK"]).resolve()
    data = Path(os.environ["STIM_DATA"]).resolve()
    images = data / job["images"]
    run = work / (args.condition + ("-smoke" if args.first_image else ""))
    response = (
        run / "response.h5"
        if args.first_image
        else Path(os.environ["STIM_EXPORT"]).resolve() / job["response"]
    )
    if response.exists():
        raise FileExistsError(response)
    suffix = "*.png" if job["kind"] == "visual" else "*.npy"
    files = sorted(images.glob(suffix))
    if len(files) != job["stimuli"]:
        raise ValueError(f"Incomplete input directory {images}")
    if not args.worker:
        state = Path(os.environ["STIM_BUDGET"])
        state.mkdir(parents=True, exist_ok=True)
        run.mkdir(parents=True, exist_ok=False)
        command = [
            "sbatch",
            "--hold",
            "--parsable",
            "--nodes=1",
            "--exclusive",
            "--ntasks=16",
            "--cpus-per-task=1",
            "--hint=nomultithread",
            "--mem=512000",
            "--job-name=stim-" + args.condition,
            "--output=" + str(run / "slurm-%j.log"),
            str(ROOT / "LSV1M/job.sh"),
            sys.executable,
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--worker",
        ]
        job_id = subprocess.check_output(command, text=True).strip().split(";")[0]
        (state / job_id).touch()
        print("Submitted held job", job_id, flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "optostim_energy/node_budget.py"), "start"], check=True
        )
        return
    if int(os.environ["SLURM_NTASKS"]) != 16 or int(os.environ["SLURM_JOB_NUM_NODES"]) != 1:
        raise ValueError("Expected 16 MPI ranks on one exclusive node")
    trials = job["trials"]
    if args.first_image:
        trials = 1
        images = run / "image"
        images.mkdir()
        (images / files[0].name).symlink_to(files[0])
    os.environ.update(
        STIM_IMAGES=str(images),
        STIM_KIND=job["kind"],
        STIM_SHIFT=str(job.get("shift_um", 0)),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    model = ROOT / "LSV1M"
    launcher = ["srun", "--mpi=" + os.environ.get("STIM_MPI", "pmix_v5"), sys.executable]
    command = [
        *launcher,
        str(model / "run.py"),
        "nest",
        "1",
        "param_nat_img/defaults",
        "trial",
        "0",
        "experiments.duration",
        "560",
        "experiments.num_trials",
        str(trials),
    ]
    if job["kind"] == "visual":
        command += [
            "experiments.images_dir",
            "1",
            "experiments.num_images",
            str(1 if args.first_image else len(files)),
            "experiments.num_skipped_images",
            "0",
        ]
    else:
        command += [
            "experiments.images_path",
            "1",
            "experiments.sheets",
            "0",
            "experiments.intensities",
            repr([job["intensity"]]),
        ]
    command += ["results_dir", repr(str(run) + "/"), "ParameterSearch"]
    subprocess.run(command, cwd=model, check=True)
    (datastore,) = run.glob("LSV1M_*")
    subprocess.run(
        [
            *launcher,
            str(model / "export.py"),
            str(datastore),
            job["kind"],
            str(trials),
            str(images),
            str(response),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
