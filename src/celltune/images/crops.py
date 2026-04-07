import numpy as np
import pandas as pd
from celltune.channels.channel_utils import get_channel_indices

def get_crop_ranges(size, crop_size):
	'''Define crop logic with residual handling'''
	'''merges small residual crops to previous crops to avoid tiny crops'''
	ranges = []
	start = 0
	while start + crop_size < size:
		next_start = start + crop_size
		remaining = size - next_start
		if remaining < crop_size // 2:
			ranges.append((start, size))  # merge small residual
			return ranges
		else:
			ranges.append((start, next_start))
			start = next_start
	ranges.append((start, size))
	return ranges


def crop_image_from_pyramidal(multiscale_pyramid, full_channel_names, seg_multiscale_pyramid, channels, image_name, crop_size=1024, border_size=150):
	print(f"Generating crops for {image_name}...")
	channel_indices = get_channel_indices(full_channel_names, channels)
	H, W = seg_multiscale_pyramid[0].shape[2], seg_multiscale_pyramid[0].shape[3]
	y_ranges = get_crop_ranges(H, crop_size)
	x_ranges = get_crop_ranges(W, crop_size)

	keep_cells_all = np.array([], dtype = seg_multiscale_pyramid[0].dtype)
	crop_names = []
	crop_images = []
	crop_segs = []
	crop_keep_cells = []
	crop_coords = []

	relevant_cells_df = pd.DataFrame()

	for y_start, y_end in y_ranges:
		for x_start, x_end in x_ranges:
			crop_name = f"{image_name}_crop_{y_start}_{x_start}"
			crop_names.append(crop_name)
			# Border-safe padded coordinates
			y_s = max(y_start - border_size, 0)
			y_e = min(y_end + border_size, H)
			x_s = max(x_start - border_size, 0)
			x_e = min(x_end + border_size, W)
			crop_coords.append((y_s, x_s, y_e, x_e))

			crop_image = multiscale_pyramid[0][channel_indices, 0, y_s:y_e, x_s:x_e]
			crop_image = crop_image.transpose(1, 2, 0)
			crop_images.append(crop_image)
			crop_seg = seg_multiscale_pyramid[0][0][0][y_s:y_e, x_s:x_e]
			crop_segs.append(crop_seg)

			crop_region = seg_multiscale_pyramid[0][0][0][y_start:y_end, x_start:x_end]
			keep_cells = np.unique(crop_region[crop_region > 0]).compute()
			keep_cells = keep_cells[~np.isin(keep_cells, keep_cells_all)] # Remove values in keep_cells that are also in keep_cells_all
			crop_keep_cells.append(keep_cells)
			keep_cells_all = np.concatenate((keep_cells_all, keep_cells))
			# keep track of relevant cells in crop
			relevant_cells_crop_df = pd.DataFrame({'crop': crop_name, 'fov': image_name, 'cellID': keep_cells})
			relevant_cells_df = pd.concat([relevant_cells_df, relevant_cells_crop_df])

	return crop_names, crop_images, crop_segs, crop_coords, crop_keep_cells, relevant_cells_df, channel_indices
	
	
