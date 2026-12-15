import numpy as np
import SimpleITK as sitk
from scipy import ndimage

def max_mean_probability(lesion_ids, probability_array):
    """
    Potprocessing method that gets the average of the probability per class
    Along the entire lesion and assigns the class with the highest probability
    on average
    """

    lesion_classifications = {}
    num_lesions = lesion_ids.max()
    for lesion_id in range(1, num_lesions + 1):

        # Get the voxels belonging to this lesion
        lesion_mask = lesion_ids == lesion_id

        # Extract probabilities for those voxels
        lesion_probs = probability_array[:, lesion_mask]

        # Calculate average probability per class
        mean_probs = lesion_probs.mean(axis=1)

        # Assign severity severity Offset of 2 class 1 is not considered
        predicted_class = np.argmax(mean_probs) + 1

        lesion_classifications[lesion_id] = {
            "class": predicted_class,
            "probabilities": mean_probs
        }

        """print(
            f"Lesion {lesion_id}: "
            f"Predicted class = {predicted_class}, "
            f"Probabilities = {mean_probs}"
        )"""
    return lesion_classifications

def majority_voting(lesion_ids, probability_array):
    """
    Potprocessing method that assigns to a lesion the class most voted
    along it
    """
    voxel_predictions = np.argmax(probability_array, axis=0)
    lesion_classifications = {}
    num_lesions = lesion_ids.max()

    for lesion_id in range(1, num_lesions + 1):

        lesion_mask = lesion_ids == lesion_id

        predicted_voxels = voxel_predictions[lesion_mask]

        class_counts = np.bincount(
            predicted_voxels,
            minlength=probability_array.shape[0]
        )

        predicted_class = np.argmax(class_counts) + 1
        lesion_classifications[lesion_id] = {
            "class": predicted_class,
            "class_counts": class_counts
        }

        """print(
            f"Lesion {lesion_id}: "
            f"Predicted class = {predicted_class}, "
            f"class_counts = {class_counts}"
        )"""
    return lesion_classifications


def mean_voting(lesion_ids, probability_array):
    """
    Postprocessing method that calculates the average voxel-level
    predicted class within each lesion.

    Returns a continuous severity score based on the average
    of the predicted voxel classes.
    """

    lesion_classifications = {}
    num_lesions = lesion_ids.max()

    # Get voxel-level predictions (class indices start at 1)
    voxel_predictions = np.argmax(probability_array, axis=0) + 1

    for lesion_id in range(1, num_lesions + 1):

        lesion_mask = lesion_ids == lesion_id

        lesion_predictions = voxel_predictions[lesion_mask]

        mean_class = lesion_predictions.mean()

        class_counts = np.bincount(
            lesion_predictions,
            minlength=probability_array.shape[0] + 1
        )[1:]

        class_probabilities = class_counts / len(lesion_predictions)

        lesion_classifications[lesion_id] = {
            "class": mean_class,
            "probabilities": class_probabilities
        }

        """print(
            f"Lesion {lesion_id}: "
            f"Mean class = {mean_class:.3f}, "
            f"Vote distribution = {class_probabilities}"
        )"""

    return lesion_classifications


from scipy import ndimage
import numpy as np


def center_weighted_probability(lesion_ids, probability_array):
    """
    Postprocessing method that calculates a weighted average
    of class probabilities within each lesion.

    Voxels near the lesion center receive higher weights
    than voxels near its boundaries.
    """

    lesion_classifications = {}
    num_lesions = lesion_ids.max()

    for lesion_id in range(1, num_lesions + 1):

        lesion_mask = lesion_ids == lesion_id

        # Calculate distance from each voxel to the lesion boundary
        distance_map = ndimage.distance_transform_edt(lesion_mask)

        # Extract distances corresponding to lesion voxels
        distances = distance_map[lesion_mask]

        # Normalize weights between 0 and 1
        weights = distances / distances.max()

        lesion_probs = probability_array[:, lesion_mask]

        weighted_probs = np.average(
            lesion_probs,
            axis=1,
            weights=weights
        )

        predicted_class = np.argmax(weighted_probs) + 1

        lesion_classifications[lesion_id] = {
            "class": predicted_class,
            "probabilities": weighted_probs
        }

        """print(
            f"Lesion {lesion_id}: "
            f"Predicted class = {predicted_class}, "
            f"Probabilities = {weighted_probs}"
        )"""

    return lesion_classifications


if __name__ == "__main__":
    example_im_folder = "results/New_segmentation/augmented_with_k_folds_suv_interpolated_masks_regularized/all_class_segmentation_5_folds_64_filters_5_blocks_dropout_0.05/evaluation_kfold/fold_1/val/predicted_segmentations/patient_63/"
    example_im_path = example_im_folder + "prediction.nii.gz"
    example_im_prob_2_path = example_im_folder + "score_2_probability.nii.gz"
    example_im_prob_3_path = example_im_folder + "score_3_probability.nii.gz"
    example_im_prob_4_path = example_im_folder + "score_4_probability.nii.gz"
    example_im_prob_5_path = example_im_folder + "score_5_probability.nii.gz"
    lesions_im_path = "lesions_id_test_patient_63.nii.gz"

    image = sitk.ReadImage(example_im_path)  
    array = sitk.GetArrayFromImage(image)  

    prob_2_map = sitk.ReadImage(example_im_prob_2_path)  
    prob_2_array = sitk.GetArrayFromImage(prob_2_map)

    prob_3_map = sitk.ReadImage(example_im_prob_3_path)  
    prob_3_array = sitk.GetArrayFromImage(prob_3_map)

    prob_4_map = sitk.ReadImage(example_im_prob_4_path)  
    prob_4_array = sitk.GetArrayFromImage(prob_4_map)

    prob_5_map = sitk.ReadImage(example_im_prob_5_path)  
    prob_5_array = sitk.GetArrayFromImage(prob_5_map)

    probability_array = np.stack([prob_2_array, prob_3_array, prob_4_array, prob_5_array])

    lesions_map = sitk.ReadImage(lesions_im_path)  
    lesion_ids= sitk.GetArrayFromImage(lesions_map)

    lesion_classifications = max_mean_probability(lesion_ids, probability_array)

    final_segmentation = np.zeros_like(lesion_ids)

    for lesion_id, classification in lesion_classifications.items():

        predicted_class = classification["class"]

        final_segmentation[lesion_ids == lesion_id] = predicted_class

    final_segmentation_image = sitk.GetImageFromArray(final_segmentation)
    final_segmentation_image.CopyInformation(image)
    sitk.WriteImage(final_segmentation_image, "max_mean_postprocess_test_patient_63.nii.gz")

    print()
    lesion_classifications = center_weighted_probability(lesion_ids, probability_array)

    final_segmentation = np.zeros_like(lesion_ids)

    for lesion_id, classification in lesion_classifications.items():

        predicted_class = classification["class"]

        final_segmentation[lesion_ids == lesion_id] = predicted_class

    final_segmentation_image = sitk.GetImageFromArray(final_segmentation)
    final_segmentation_image.CopyInformation(image)
    sitk.WriteImage(final_segmentation_image, "center_weighting_postprocess_test_patient_63.nii.gz")

    print()

    lesion_classifications = mean_voting(lesion_ids, probability_array)

    final_segmentation = np.zeros_like(lesion_ids)

    for lesion_id, classification in lesion_classifications.items():

        predicted_class = classification["class"]

        final_segmentation[lesion_ids == lesion_id] = predicted_class

    final_segmentation_image = sitk.GetImageFromArray(final_segmentation)
    final_segmentation_image.CopyInformation(image)
    sitk.WriteImage(final_segmentation_image, "mean_voting_postprocess_test_patient_63.nii.gz")

    print()

    lesion_classifications = majority_voting(lesion_ids, probability_array)

    final_segmentation = np.zeros_like(lesion_ids)

    for lesion_id, classification in lesion_classifications.items():

        predicted_class = classification["class"]

        final_segmentation[lesion_ids == lesion_id] = predicted_class

    final_segmentation_image = sitk.GetImageFromArray(final_segmentation)
    final_segmentation_image.CopyInformation(image)
    sitk.WriteImage(final_segmentation_image, "majority_voting_postprocess_test_patient_63.nii.gz")