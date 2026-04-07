import numpy as np


def get_seg_borders(seg_label_img):
	if seg_label_img is not None:
		# Pad the image with zeros to simplify border comparison
		padded_img = np.pad(seg_label_img, pad_width=1, mode='constant', constant_values=0)
		
		# Initialize an empty array for the border image
		border_img = np.zeros_like(seg_label_img, dtype=bool)
		
		# Check for borders: compare each cell with its neighbors
		for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # Directions: up, down, left, right
			# Shift and compare the padded image to itself, slicing off the padded edges to match original size
			border_mask = padded_img[1 + dx:padded_img.shape[0] - 1 + dx,
									1 + dy:padded_img.shape[1] - 1 + dy] != padded_img[1:-1, 1:-1]
			# Mark borders in the border image
			border_img |= border_mask
		
		border_img &= seg_label_img > 0 # Ensure border pixels are within labeled regions
		border_label_img = seg_label_img * border_img
		# Convert logical array to uint8
		border_img = border_img.astype(np.uint8) * 255
		return border_img, border_label_img
	else:
		raise ValueError("Segmentation image is None.")
	



