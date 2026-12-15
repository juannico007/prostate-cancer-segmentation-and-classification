import numpy as np
import SimpleITK as sitk
from scipy import ndimage

def binarize_mask(prob_maps):
    """
    Function to convert a probability map of many channels into a binary mask 
    to get the lesions outputed by the network

    Recieves:
    - prob_maps: np 4D array where the first dimension are the channels, its assumed that 
        the background is not given
    """
    added_probabilities = prob_maps.sum(axis = 0)
    mask = (added_probabilities > 0.5).astype(np.uint8)
    
    return mask

def get_connected_components(binary_mask):
    """
    Function to get the connected components from the binary mask
    It extracts the label and 
    
    """
    # Use 26-connectivity in 3D:
    # Voxels are considered connected even if they touch diagonally.
    # Initialization
    structure = ndimage.generate_binary_structure(3, 3)

    # Labeling
    lesion_ids, num_lesions = ndimage.label(
        binary_mask,
        structure=structure
    )

    #Delete the small lesions identified by the network that can be false positives
    min_lesion_size = 100  # Example threshold in voxels
    lesion_sizes = np.bincount(lesion_ids.ravel())
    for lesion_id in range(1, num_lesions + 1):
        if lesion_sizes[lesion_id] < min_lesion_size:
            lesion_ids[lesion_ids == lesion_id] = 0

    # Relabel after removing small components
    lesion_ids, num_lesions = ndimage.label(
        lesion_ids > 0,
        structure=structure
    )

    return lesion_ids, num_lesions

example_im_folder = "results/New_segmentation/augmented_with_k_folds_suv_interpolated_masks_regularized/all_class_segmentation_5_folds_64_filters_5_blocks_dropout_0.05/evaluation_kfold/fold_1/val/predicted_segmentations/patient_63/"
example_im_path = example_im_folder + "prediction.nii.gz"
example_im_prob_2_path = example_im_folder + "score_2_probability.nii.gz"
example_im_prob_3_path = example_im_folder + "score_3_probability.nii.gz"
example_im_prob_4_path = example_im_folder + "score_4_probability.nii.gz"
example_im_prob_5_path = example_im_folder + "score_5_probability.nii.gz"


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

mask = binarize_mask(probability_array)
lesion_ids, num_lesions = get_connected_components(mask)

print(f"Detected {num_lesions} lesions")
print(lesion_ids)

mask_image = sitk.GetImageFromArray(mask)
mask_image.CopyInformation(image)
sitk.WriteImage(mask_image, "binary_test_patient_63.nii.gz")

lesions_image = sitk.GetImageFromArray(lesion_ids)
lesions_image.CopyInformation(image)
sitk.WriteImage(lesions_image, "lesions_id_test_patient_63.nii.gz")