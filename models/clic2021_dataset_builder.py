"""clic2021 dataset."""

import tensorflow_datasets as tfds
import numpy as np
from os import listdir
from pathlib import Path

class Builder(tfds.core.GeneratorBasedBuilder):
  """DatasetBuilder for clic2021 dataset."""

  VERSION = tfds.core.Version('1.0.0')
  RELEASE_NOTES = {
      '1.0.0': 'Initial release.',
  }
  MANUAL_DOWNLOAD_INSTRUCTIONS = """\
    tfds build --manual_dir /home/kevin/Research/DB/clic2021 --overwrite

    Assumptions:
    - Images are stored in /home/kevin/Research/DB/clic2021/(0 through f)
    """

  def _info(self) -> tfds.core.DatasetInfo:
    """Returns the dataset metadata."""
    return self.dataset_info_from_configs(
        features=tfds.features.FeaturesDict({
            'image': tfds.features.Image(shape=(784, 784, 3), dtype=np.uint8),
        }),
        # If there's a common (input, target) tuple from the
        # features, specify them here. They'll be used if
        # `as_supervised=True` in `builder.as_dataset`.
        supervised_keys=None,
        homepage='https://dataset-homepage/',
    )

  def _split_generators(self, dl_manager: tfds.download.DownloadManager):
    """Returns SplitGenerators."""
    path = dl_manager.manual_dir

    return [
        tfds.core.SplitGenerator(
            name=tfds.Split.TRAIN, gen_kwargs={"path": path}
        )
    ]


  def _generate_examples(self, path):
    """Yields examples."""
    for d in listdir(path):
      for f in (path / d).glob('*.png'):
        yield str(f), {
            'image': f,
        }
