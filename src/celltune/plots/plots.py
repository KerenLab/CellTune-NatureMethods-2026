import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd

def cm_summary(cm, axis):
    TP = cm.diagonal()
    pred_TP = TP/cm.sum(axis = axis)
    pred_FP = (cm.sum(axis = axis) - TP)/cm.sum(axis = axis)
    pred_summary = np.matrix([pred_TP, pred_FP])
    return pred_summary

def plot_confusion_matrix(pred1, pred2, save = False, save_path = None, labels=None):
    # Plot confusion matrix
    if not isinstance(pred1, pd.DataFrame):
        pred1 = pd.DataFrame({"class": pred1})
    if not isinstance(pred2, pd.DataFrame):
        pred2 = pd.DataFrame({"class": pred2})
    
    if labels is None:
        labels = np.sort(np.unique(pred1['class'].unique().tolist() + pred2['class'].unique().tolist()))
    
    cm = confusion_matrix(pred1['class'], pred2['class'], labels = labels)
    
    off_diag_mask = np.eye(*cm.shape, dtype=bool)
    vmax_off_diag = np.max(cm[~off_diag_mask])
    vmax_on_diag = np.max(cm[off_diag_mask])

    pred1_summary = cm_summary(cm, axis = 1)
    pred2_summary = cm_summary(cm, axis = 0)

    num_classes = len(labels)

    gridkw = dict(height_ratios=[26, 1], width_ratios = [30,1])
    # _, ax = plt.subplots(2, 2, gridspec_kw=gridkw, figsize = (15,10))
    fig_size = max(5, num_classes * 0.5)
    fig, ax = plt.subplots(2, 2, gridspec_kw=gridkw, figsize=(fig_size, fig_size))
    # 
    red_cmap = sns.color_palette("blend:snow,orangered", as_cmap=True)
    cm = np.where(cm==0, np.nan, cm)
    pred1_summary[pred1_summary == 0] = np.nan
    pred2_summary[pred2_summary == 0] = np.nan
    
    fontsize = max(8, min(18, 200 / num_classes))
    
    sns.heatmap(cm, annot=True, mask=~off_diag_mask, cmap='Blues', vmin=0, vmax=vmax_on_diag, cbar = False, ax = ax[0,0], 
                linecolor='black', linewidths=0.5, fmt='g', xticklabels=[], yticklabels=[], annot_kws={"size": fontsize}, clip_on = False)
    sns.heatmap(cm, annot=True, mask=off_diag_mask, cmap=red_cmap, vmin=0, vmax=vmax_off_diag, cbar_kws=dict(ticks=[]), cbar = False, ax = ax[0,0], 
                linecolor='black', linewidths=0.5, fmt='g', xticklabels=[], yticklabels = labels, annot_kws={"size": fontsize}, clip_on = False)
    
    sns.heatmap(pred1_summary.transpose()[:,0], annot=True, cmap='Blues', vmin=0, annot_kws={"size": fontsize}, 
                vmax=1, cbar = False, ax = ax[0,1], fmt=".0%", linecolor='black', linewidths=0.5, yticklabels=[], xticklabels=[], clip_on = False)
    sns.heatmap(pred2_summary[0,:], annot=True, cmap='Blues', vmin=0, annot_kws={"size": fontsize}, 
                vmax=1, cbar = False, ax = ax[1,0], fmt=".0%", linecolor='black', linewidths=0.5, yticklabels=[], xticklabels = labels, clip_on = False)    

    fontsize2 = max(12, min(8,num_classes/2))
    ax[0,0].tick_params(axis='x', labelsize=fontsize2)  # Change x-axis tick label size
    ax[0,0].tick_params(axis='y', rotation=0, labelsize=fontsize2)  # Change y-axis tick label size
    ax[0,0].set_ylabel('Model 1', fontsize=fontsize2)

    ax[1,0].tick_params(axis='x', labelsize=fontsize2)  # Change x-axis tick label size
    ax[1,0].tick_params(axis='y', rotation=90, labelsize=fontsize2)  # Change y-axis tick label size
    ax[1,0].set_xlabel('Model 2', fontsize=fontsize2)
    ax[1,1].axis('off')
    
    plt.subplots_adjust()

    if save:
        fig.savefig(save_path, bbox_inches='tight')

    # plt.show(block=False)
    return plt.gcf()
