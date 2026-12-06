import os
from mozaik.experiments import NoStimulation
from mozaik.experiments.vision import MeasureStaticImages
from mozaik.experiments.optogenetic import OptogeneticArrayImageStimulus
from mozaik.tools.distribution_parametrization import MozaikExtendedParameterSet
from parameters import ParameterSet


def create_experiment_of_StaticImages(model, experiment_parameters):
    images_dir = os.environ["STIM_IMAGES"]
    num_images = experiment_parameters["num_images"]
    num_trials = experiment_parameters["num_trials"]
    num_skipped_images = experiment_parameters["num_skipped_images"]
    duration = experiment_parameters["duration"]

    return [
        NoStimulation(model, ParameterSet({"duration": 270})),
        # Measure response to sequence of static natural images
        MeasureStaticImages(
            model,
            ParameterSet(
                {
                    "duration": duration,
                    "images_dir": images_dir,
                    "num_images": num_images,
                    "image_display_duration": duration,
                    "num_trials": num_trials,
                    "num_skipped_images": num_skipped_images,
                    "size": 11,
                    "shuffle_stimuli": True,
                }
            ),
        ),
    ]


def create_optostim_experiment(model, experiment_parameters):
    images_path = os.environ["STIM_IMAGES"]
    duration = experiment_parameters["duration"]
    intensities = experiment_parameters["intensities"]
    return [
        NoStimulation(model, ParameterSet({"duration": 270})),
        # Measure response to sequence of static natural images
        OptogeneticArrayImageStimulus(
            model,
            ParameterSet(
                {
                    "sheet_list": ["V1_Exc_L2/3"],
                    "sheet_intensity_scaler": [1.0],
                    "sheet_transfection_proportion": [1.0],
                    "num_trials": experiment_parameters.get("num_trials", 1),
                    "stimulator_array_parameters": MozaikExtendedParameterSet(
                        {
                            "size": 5000,  # micrometers
                            "spacing": 10.0,  # micrometers
                            "depth_sampling_step": 10,  # micrometers
                            "light_source_light_propagation_data": "light_scattering_radial_profiles_lsd10.pickle",
                            "update_interval": 1,  # ms
                        }
                    ),
                    "intensities": intensities,
                    "duration": duration,  # ms
                    "onset_time": 0,  # ms
                    "offset_time": duration,  # ms
                    "images_path": images_path,
                }
            ),
        ),
    ]
