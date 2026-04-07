import os
from tifffile import TiffFile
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

def get_tiff_info(tiff_path):
	with TiffFile(tiff_path) as tif:
		shape = tif.series[0].shape
		dtype = tif.series[0].dtype
	return shape, dtype

def strip_image_extension(image_name):
	try:
		stripped_image_name, image_extension = image_name.split(".", 1)
		image_extension = "." + image_extension
		return stripped_image_name, image_extension
	except:
		return image_name, None