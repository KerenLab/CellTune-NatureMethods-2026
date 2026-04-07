import os
import cv2
import numpy as np
import warnings
from glob import glob

import dask.array as da
from dask import delayed
from tifffile import imread, TiffFile


from celltune.utils.validation import matches_any_pattern, ensure_list
from celltune.utils.files import resolve_path
from celltune.channels.channel_utils import get_channel_names_from_image
from celltune.images.image_utils import get_image_type, get_tiff_info, strip_image_extension


# TODO - retain metadata - specifically for scalebars and OME-XML (bioformats)
# TODO - get raw2ometiff working for our zarrs 
# TODO - write ome-tiff - see save_tiff at https://github.com/FrancisCrickInstitute/OmeSliCC/blob/e9ebf102796cf7e1c22eed946db8ff4b9866fde9/src/conversion.py
# TODO - replace channels 

MIN_LAYER_SIZE = 512 # used to determine max_layer for image scaler (number of pyramid levels)
TIFF_EXTENSIONS = ('.tif', '.tiff', '.qptiff', '.ome.tiff', '.ome.tif')
ZARR_EXTENSIONS = ('.zarr', '.ome.zarr')
SINGLE_IMAGE_TYPES = ["single"] # single-TIFFs (e.g. .tif, .tiff)
MULTI_IMAGE_TYPES = ["multi", "ome-tiff", "qptiff"] # multi-TIFFs (e.g. .tif, .tiff, .qptiff, .ome.tiff, .ome.tif)
ZARR_IMAGE_TYPES = ["zarr", "bioformats-zarr"] # OME Zarrs (e.g. .zarr, .ome.zarr)
IMAGE_TYPES = SINGLE_IMAGE_TYPES + MULTI_IMAGE_TYPES + ZARR_IMAGE_TYPES # all image types



############################
# READ IMAGE DIR 
def read_image_dir_items(images_dir, extension=None):
	if not os.path.isdir(images_dir):
		raise FileNotFoundError(f"The directory '{images_dir}' does not exist.")
	images_dir = os.path.normpath(images_dir) # remove trailing slash
	images_dir = resolve_path(images_dir)
	items = [item for item in os.listdir(images_dir) if not item.startswith(".")] # get list of items in the directory, filter out items that start with "."
	
	# filter by extension
	if extension is not None:
		items = [item for item in items if item.lower().endswith(extension)]
	
	tiff_items = [item for item in items if item.lower().endswith(TIFF_EXTENSIONS) and os.path.isfile(os.path.join(images_dir, item))]
	zarr_items = [item for item in items if item.lower().endswith(ZARR_EXTENSIONS) and os.path.isdir(os.path.join(images_dir, item))]
	dir_items = [item for item in items if os.path.isdir(os.path.join(images_dir, item)) and not item in zarr_items]
	return items, tiff_items, zarr_items, dir_items


###################################### 
# READING IMAGE INFO

def get_image_names(images_dir, image_type="auto", image_subdir="auto", extension=None, exclude_patterns=[], include_patterns=[], return_same_length_lists=False):
	"""
	Retrieve a list of image names from a directory, supporting single-TIFF folder names, multi-TIFF image names, and OME Zarrs.
	
	Parameters:
		images_dir (str): Path to the images directory.
		image_type (str, optional): Type of image to retrieve. Options are "auto", "single", "multi", "zarr", "ome-tiff", "qptiff", "bioformats-zarr". Default is "auto".
		image_subdir (str, optional): Subdirectory containing channel files. Only relevant for single-TIFF mode.
		extension (str, optional): Extension of images to retrieve. If None, all extensions are retrieved. Not relevant for single-TIFF (directories)
		exclude_patterns (list of str, optional): List of patterns to exclude from results.
		include_patterns (list of str, optional): List of patterns to include in results. If empty, all are included.
	
	Returns:
		image_names, image_type, image_paths, image_filenames, image_subdir, extension
	"""
	items, tiff_items, zarr_items, dir_items = read_image_dir_items(images_dir, extension=extension)
	if image_type == "auto":
		if len(zarr_items) > 0:
			_, image_type = get_channel_names_from_image(os.path.join(images_dir, zarr_items[0])) # TODO - efficiently check for all images not just first one (could be mixed types)
		elif len(tiff_items) > 0:
			_, image_type = get_channel_names_from_image(os.path.join(images_dir, tiff_items[0])) # TODO - same as above
		elif len(dir_items) > 0:
			image_type = "single"
		else:
			raise ValueError(f"No images found in {images_dir}")
	
	if image_type == "single" and len(dir_items) > 0:
		if image_subdir == "auto":
			first_level_tiff_items = glob(os.path.join(images_dir, "*", "*.tif*"))
			second_level_tiff_items = glob(os.path.join(images_dir, "*", "*", "*.tif*"))
			if len(first_level_tiff_items) == 0 and len(second_level_tiff_items) > 0:
				image_subdir_list = [os.path.basename(os.path.dirname(item)) for item in second_level_tiff_items]
				image_subdir_unique, image_subdir_counts = np.unique(image_subdir_list, return_counts=True)
				image_subdir = image_subdir_unique[np.argmax(image_subdir_counts)]
			else:
				image_subdir = None
		if image_subdir is None:
			image_filenames = dir_items
		else:
			image_filenames = [item for item in dir_items if os.path.isdir(os.path.join(images_dir, item, image_subdir))]
	elif image_type in MULTI_IMAGE_TYPES and len(tiff_items) > 0:
		image_filenames = tiff_items
		image_subdir = None
	elif image_type in ZARR_IMAGE_TYPES and len(zarr_items) > 0:
		image_filenames = zarr_items
		image_subdir = None
	else:
		if image_type not in IMAGE_TYPES:
			raise ValueError(f"Unsupported image type: {image_type}")
		else:
			raise ValueError(f"No images found in {images_dir} of type {image_type}")
	
	print(f"image_filenames: {image_filenames}")
	# Apply exclusion patterns
	if exclude_patterns:
		image_filenames = [image_filename for image_filename in image_filenames if not matches_any_pattern(image_filename, exclude_patterns)]
	
	# Apply inclusion patterns
	if include_patterns:
		image_filenames = [image_filename for image_filename in image_filenames if matches_any_pattern(image_filename, include_patterns)]
	
	# Sort the final list
	image_filenames.sort()
	
	if not image_filenames:
		raise FileNotFoundError("No matching images found.")
	
	if image_type == "single" and image_subdir is not None:
		image_paths = [os.path.join(images_dir, image_filename, image_subdir) for image_filename in image_filenames] # filename is just the image name for single-TIFFs
	else:
		image_paths = [os.path.join(images_dir, image_filename) for image_filename in image_filenames]
	image_names, extensions = zip(*(strip_image_extension(fname) for fname in image_filenames))
	if isinstance(image_names, tuple) or isinstance(image_names, str):
		image_names = list(image_names)
	extensions = [ext for ext in extensions if ext is not None]
	if extensions is not None and len(extensions) > 0:
		extensions_unique = np.unique(extensions)
		if len(extensions_unique) > 1:
			raise ValueError(f"Multiple extensions found in image filenames: {extensions_unique}")
		extension = extensions_unique[0]
		if extension not in TIFF_EXTENSIONS and extension not in ZARR_EXTENSIONS:
			warnings.warn(f"Extension {extension} not in TIFF_EXTENSIONS or ZARR_EXTENSIONS: image_type = {image_type}, e.g. {image_filenames[0]}")
	else:
		extension = None
	if return_same_length_lists:
		image_type = ensure_list(image_type) * len(image_names)
		if image_subdir is None or len(image_subdir) == 0:
			image_subdir = [None] * len(image_names)
		else:
			image_subdir = ensure_list(image_subdir) * len(image_names)
		if extension is None or len(extension) == 0:
			extension = [None] * len(image_names)
		else:
			extension = ensure_list(extension) * len(image_names)
	return image_names, image_type, image_paths, image_filenames, image_subdir, extension


def get_image_axes(image_path, image_type="auto"):
	image_path = resolve_path(image_path)
	if image_type == "auto":
		image_type = get_image_type(image_path)
	if image_type in SINGLE_IMAGE_TYPES:
		image_axes = ["Y", "X"]
	elif image_type in MULTI_IMAGE_TYPES:
		tif = TiffFile(image_path)
		image_axes = ['C' if ax == 'S' else ax for ax in tif.series[0].axes.upper()]
	elif image_type in ZARR_IMAGE_TYPES:
		image_axes = ["C", "Z", "Y", "X"] # TODO - check if this is always correct
	else:
		raise ValueError(f"Unsupported image type: {image_type}")
	return image_axes

###################################### 
# READING IMAGES
def get_image_stack(image_dir, channel_names): # TODO - update / replace this
	channel_images = []
	for channel_name in channel_names:
		# Try both .tif and .tiff extensions
		for ext in ['.tif', '.tiff']:
			file_path = os.path.join(image_dir, channel_name + ext)
			if os.path.exists(file_path):
				try:
					image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
					if image is not None:
						channel_images.append(image)
						break
				except Exception as e:
					print(f"Error reading {file_path}: {e}")
				break
		else:
			print(f"No image file found in {image_dir} for channel {channel_name} with .tif or .tiff extension")
	
	if len(channel_images) == len(channel_names):
		if len(channel_images) == 0:
			return None
		image_stack = np.stack(channel_images, axis=-1) # TODO - potential issue with different dtypes
		return image_stack
	else:
		print("Could not read all channel images. Stack not created.")
		return None

def read_single_tiffs_to_dask_arrays(image_dir, channel_filenames, warn_on_different_shapes=True, warn_on_different_dtypes=True):
	if len(channel_filenames) == 0:
		raise ValueError("No channel filenames provided.")
	dask_arrays, shapes, dtypes = [], [], []
	for filename in channel_filenames:
		if not os.path.isfile(os.path.join(image_dir, filename)):
			if os.path.isfile(os.path.join(image_dir, filename + ".tif")):
				filename = filename + ".tif"
			elif os.path.isfile(os.path.join(image_dir, filename + ".tiff")):
				filename = filename + ".tiff"
			else:
				raise FileNotFoundError(f"File {filename} not found in {image_dir}")
		shape, dtype = get_tiff_info(os.path.join(image_dir, filename))
		shapes.append(shape)
		dtypes.append(dtype)
		delayed_array = delayed(imread)(os.path.join(image_dir, filename))
		dask_arrays.append(da.from_delayed(delayed_array, shape=shape, dtype=dtype))
	if len(set(shapes)) > 1 and warn_on_different_shapes:
		warnings.warn(f"Different shapes found in channel images:")
	print(shapes)
	if len(set(dtypes)) > 1 and warn_on_different_dtypes:
		warnings.warn(f"Different dtypes found in channel images:")
	print(dtypes)
	return dask_arrays, shapes, dtypes

def read_single_tiffs_to_dask_stack(image_dir, channel_filenames, chunk_size=512, image_axes=None):
	dask_arrays, shapes, dtypes = read_single_tiffs_to_dask_arrays(image_dir, channel_filenames)
	if image_axes is None:
		image_axes = None # TODO - check if this is correct
	dask_image_stack = dask_arrays_to_stack(dask_arrays, chunk_size=chunk_size, image_axes=image_axes, allow_different_dtypes=True)
	return dask_image_stack, shapes, dtypes


###################################### 
# CONVERTING DASK ARRAYS TO STACKS

def dask_arrays_to_stack(dask_arrays, chunk_size=512, image_axes=None, allow_different_dtypes=False):
	shapes = [dask_array.shape for dask_array in dask_arrays]
	dtypes = [dask_array.dtype for dask_array in dask_arrays]
	if len(set(shapes)) > 1:
		raise ValueError(f"Different shapes found in channel images: {shapes}. All channel images should have the same shape.")
	if len(set(dtypes)) > 1:
		if allow_different_dtypes:
			if np.uint32 in dtypes or np.int32 in dtypes:
				max_dtype = np.uint32
			elif np.uint16 in dtypes or np.int16 in dtypes:
				max_dtype = np.uint16
			else:
				max_dtype = np.uint8
			dask_arrays = [dask_array.astype(max_dtype) for dask_array in dask_arrays]
		else:
			raise ValueError(f"Different dtypes found in channel images: {dtypes}. All channel images should have the same dtype.")
	dask_image_stack = expand_dims_and_rechunk(da.stack(dask_arrays, axis=0), chunk_size=chunk_size, image_axes=image_axes)
	return dask_image_stack


def expand_dims_and_rechunk(dask_stack, chunk_size=512, image_axes=None): # TODO - update this to use image_axes
	if image_axes is not None:
		dask_stack = reorder_axes(dask_stack, image_axes)
	if dask_stack.ndim == 2: # (Y, X)
		current_chunks = dask_stack.chunks
		if current_chunks[0][0] > chunk_size or current_chunks[1][0] > chunk_size:
			dask_stack = dask_stack.rechunk((chunk_size, chunk_size))
		dask_stack = da.expand_dims(dask_stack, axis=0) # (C, Y, X)
	if dask_stack.ndim == 3: # (C, Y, X)
		current_chunks = dask_stack.chunks
		if current_chunks[0][0] > 1 or current_chunks[1][0] > chunk_size or current_chunks[2][0] > chunk_size:
			dask_stack = dask_stack.rechunk((1, chunk_size, chunk_size))
		dask_stack = da.expand_dims(dask_stack, axis=1) # (C, Z, Y, X)
		image_axes = ["C", "Z", "Y", "X"]
	if dask_stack.ndim != 4:
		raise ValueError(f"Dask stack should have 3 or 4 dimensions, but has {dask_stack.ndim} dimensions.")
	dask_stack = dask_stack.rechunk((1,1,chunk_size,chunk_size)) # (C, Z, Y, X)
	return dask_stack

def reorder_axes(dask_stack, image_axes, target_order = ["C", "Z", "Y", "X"]):
	used_order = [ax for ax in target_order if ax in image_axes]
	# if len(used_order) != len(target_order):
	# 	raise ValueError(f"Invalid image axes: {image_axes}. Target order: {target_order}")
	if image_axes == used_order:
		return dask_stack
	transpose_indices = [image_axes.index(ax) for ax in used_order]
	return dask_stack.transpose(transpose_indices)