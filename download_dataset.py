import io
import zipfile
from pathlib import Path
from urllib.request import urlopen


DATASET_URL = 'https://www.kaggle.com/api/v1/datasets/download/tmdb/tmdb-movie-metadata'
OUTPUT_NAME = 'tmdb_5000_movies.csv'


def download_dataset(destination=Path(__file__).resolve().parent):
    destination = Path(destination)
    output = destination / OUTPUT_NAME
    if output.is_file():
        print(f'Dataset already exists: {output}')
        return output

    print(f'Downloading TMDB 5000 Movie Dataset from Kaggle...')
    with urlopen(DATASET_URL, timeout=120) as response:
        archive = io.BytesIO(response.read())

    with zipfile.ZipFile(archive) as zipped:
        if OUTPUT_NAME not in zipped.namelist():
            raise RuntimeError(f'{OUTPUT_NAME} was not found in the downloaded archive.')
        output.write_bytes(zipped.read(OUTPUT_NAME))

    print(f'Dataset saved: {output}')
    return output


if __name__ == '__main__':
    download_dataset()
