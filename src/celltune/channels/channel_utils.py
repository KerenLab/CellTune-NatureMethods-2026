import os
from glob import glob
from natsort import natsorted, ns
import warnings
from celltune.utils.files import resolve_path


def get_image_type(image_path):
	image_path = resolve_path(image_path)
	if image_path.lower().endswith(".zarr"):
		if os.path.isfile(os.path.join(image_path, "OME", "METADATA.ome.xml")):
			image_type = "bioformats-zarr"
		else:
			image_type = "zarr"
	elif image_path.lower().endswith(".qptiff"):
		image_type = "qptiff"
	elif image_path.lower().endswith(".ome.tif") or image_path.lower().endswith(".ome.tiff"):
		image_type = "ome-tiff"
	elif image_path.lower().endswith(".tif") or image_path.lower().endswith(".tiff"):
		image_type = "multi" 
	elif os.path.isdir(image_path):
		image_type = "single"
	else:
		raise ValueError(f"Invalid image path: {image_path}. Must end with .zarr, .qptiff, .ome.tif, .ome.tiff, .tif, .tiff, or be a directory.")
	return image_type

def get_channel_indices(channel_names, curr_channels):
      return [channel_names.index(name) for name in curr_channels]

########################################################
# ALL CHANNEL NAMES FROM SINGLE TIFF DIRECTORY
def get_unique_tif_names(images_dir, image_names=None, tif_subfolder_nm=None, show_tif_ext=False):
	"""
	Returns all unique .tif and .tiff filenames without extensions from a directory structure.
	
	Args:
		images_dir (str): Path to the main image directory.
		image_names (list): List of subfolder names (e.g., ["FOV1", "FOV2"]).
		tif_subfolder_nm (str): Optional subfolder name within each image folder where .tif files are located (e.g., "TIFs").
		show_tif_ext (bool): Whether to include the file extension in the returned names.
	
	Returns:
		set: A set of unique .tif and .tiff filenames without extensions.
	"""
	unique_tif_names = set()
	if image_names is None:
		image_names = [""] # empty string means all images in the directory
	for image_name in image_names:
		# Construct the base path for the image folder
		image_path = os.path.join(images_dir, image_name)
		# Add the optional subfolder if provided
		if tif_subfolder_nm:
			image_path = os.path.join(image_path, tif_subfolder_nm)
		
		# Use glob to find all .tif and .tiff files in the directory
		for tif_file in glob(os.path.join(image_path, '*.tif')) + glob(os.path.join(image_path, '*.tiff')):
			
			if show_tif_ext:
				unique_tif_names.add(os.path.basename(tif_file))
			else:
				# Remove the extension and add only the base name to the set
				base_name = os.path.splitext(os.path.basename(tif_file))[0]
				unique_tif_names.add(base_name)
	
	return natsorted(unique_tif_names, alg=ns.IGNORECASE)



########################################################

# GET CHANNEL NAMES FROM IMAGE

def get_channel_names_from_image(image_path, image_type="auto", segmentation_name="segmentation_labels", exclude_patterns=["segmentation"]):
	if image_type == "auto":
		image_type = get_image_type(image_path)
	if image_type == "single":
		channel_names =  get_channel_names_from_single_tiff_dir(image_path)
	else:
		raise ValueError(f"Invalid image type: {image_type}.")
	if segmentation_name is not None:
		if segmentation_name.lower() in channel_names:
			channel_names.remove(segmentation_name)
		else:
			warnings.warn(f"Segmentation name {segmentation_name} not found in channel names: {channel_names}")
			segmentation_name = None
	for exclude_pattern in exclude_patterns:
		channel_names = [channel_name for channel_name in channel_names if not exclude_pattern.lower() in channel_name.lower()]
	
	return channel_names, image_type

def get_channel_names_from_single_tiff_dir(image_path):
	channel_names = get_unique_tif_names(image_path)
	return channel_names