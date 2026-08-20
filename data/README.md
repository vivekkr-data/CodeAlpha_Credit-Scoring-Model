# Data Folder

The dataset is not permanently bundled into this repository.

Running either:

```bash
python -m src.train
```

or the Google Colab notebook automatically downloads the official **UCI South German Credit** dataset.

UCI Dataset ID: `522`  
DOI: `10.24432/C5X89F`  
License: `CC BY 4.0`

The local training pipeline saves the normalized dataset as:

```text
data/south_german_credit.csv
```

That generated CSV is ignored by Git because it can be reproduced from the official source.
