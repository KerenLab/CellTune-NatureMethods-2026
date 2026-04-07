from setuptools import setup, find_packages

setup(
	name='celltune',
	version='0.3.0',
	description='Active learning for cell classification in multiplexed images',
	long_description=open('README.md').read(),
	long_description_content_type='text/markdown', 
	url='https://github.com/KerenLab/CellTune-NatureMethods-2026',
	packages=find_packages(where='src'),
	package_dir={'': 'src'},
	install_requires=[
		'anndata',
		'numpy',
		'pandas',
		'xgboost',
		'catboost',
		'lightgbm>=4.5.0',
		'seaborn',
		'ipykernel',
		'scikit-learn',
		'dask[dataframe]',
		'dask[distributed]',
		'fastparquet',
		'opencv-python',
		'tifffile',
		'tqdm',
		'scikit-image',
        'natsort',
	],
	python_requires='>=3.9',
	zip_safe=False,
	extras_require={
        "cpu": ["torch>=2.4,<3"],  # CPU torch
        "gpu": [],                 # no torch; user installs CUDA wheel manually
    },
)

