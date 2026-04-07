import numpy as np
from scipy.spatial.distance import squareform, pdist


def get_neighbor_mask(cellTable, max_neigh_gap=10, centroid_x_col="Centroid_X__Cell__RegionProps", centroid_y_col="Centroid_Y__Cell__RegionProps", area_col="Area__Cell__RegionProps", use_radii_est=True):
    centroids = cellTable[[centroid_x_col, centroid_y_col]].to_numpy()
    dist_cell = squareform(pdist(centroids))
    if use_radii_est:
        eff_r = np.sqrt(cellTable[area_col].to_numpy() / np.pi)
        sum_eff_r = eff_r[:, None] + eff_r[None, :]
        neighbor_mask = (dist_cell - sum_eff_r) < max_neigh_gap
    else:
        neighbor_mask = dist_cell < max_neigh_gap
    np.fill_diagonal(neighbor_mask, False)  # Exclude self from neighbors
    return neighbor_mask

def get_cols_with_tag(cellTable, tag="__Cell"):
    return [col for col in cellTable.columns if col.endswith(tag) or f"{tag}__" in col]

def get_region_props_cols(cellTable, region_props_tag="__Cell__RegionProps", specific_cols=[]):
    if specific_cols:
        specific_cols_with_tag = [col+region_props_tag for col in specific_cols if col+region_props_tag in cellTable.columns] 
        if len(specific_cols_with_tag) == len(specific_cols):
            return specific_cols_with_tag
        else:
            raise ValueError(f"Some of the specified columns {specific_cols} do not exist in the cellTable.")
    else:
        return get_cols_with_tag(cellTable, tag=region_props_tag)

def get_excluded_cols(cellTable, image_col="fov", cellID_col="cellID", exclude_region_props=True, exclude_cols=[]):
    if exclude_region_props:
        region_props_cols = get_region_props_cols(cellTable)
        exclude_cols = exclude_cols + [image_col, cellID_col] + region_props_cols
    else:
        exclude_cols = exclude_cols + [image_col, cellID_col] 
    return exclude_cols

def get_feature_display_names(feature_names):
    # modifies feature names to for display
    # for example: 'CD8_Mean_Cell' will be displayed as 'CD8'
    # replaces underscores with spaces
    # Input = list of feature names
    # Output = list of feature display names
    if isinstance(feature_names, str):
        isString = True
        feature_names = [feature_names]
    else:
        isString = False
    feature_display_names = feature_names.copy()
    for i in range(len(feature_names)):
        
        if feature_names[i].endswith('__Mean__Cell'):
            display_name = feature_names[i].removesuffix('__Mean__Cell').replace('__', ' ')
            # check if there is a duplicate in the list
            if display_name in feature_display_names:
                dup_index = feature_display_names.index(display_name)
                feature_display_names[dup_index] = feature_display_names[dup_index].replace('__', ' ')
                display_name = feature_display_names[i].replace('__', ' ')
            
            feature_display_names[i] = display_name
        elif feature_names[i].endswith('__Imported'):
            #feature_display_names[i] = feature_display_names[i].removesuffix('__Imported').replace('__', ' ')
            feature_display_names[i] = feature_display_names[i].replace('__', ' ')
        elif feature_names[i].endswith('__Cell__RegionProps'):
            feature_display_names[i] = feature_display_names[i].removesuffix('__Cell__RegionProps').replace('__', ' ')
            #feature_display_names[i] = feature_display_names[i].replace('__', ' ')
        else:
            feature_display_names[i] = feature_display_names[i].replace('__', ' ')
    
    if isString:
        return feature_display_names[0]
    else:
        return feature_display_names