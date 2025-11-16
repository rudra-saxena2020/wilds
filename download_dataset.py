"""
Downloader helper for the Elmadafri Wildfire dataset.

Behavior:
- Try to use `kagglehub` if available and its convenience method `dataset_download`.
- Otherwise try the Kaggle Python API (`kaggle` package).
- If the Kaggle API is not available, try to call the `kaggle` CLI using subprocess.

Usage:
    python download_dataset.py --output data --unzip

Note: You still need to provide a Kaggle API token if using the Kaggle API/CLI:
Place `kaggle.json` in `%USERPROFILE%\\.kaggle\\kaggle.json` on Windows.

"""
import argparse
import os
import sys
import shutil
import zipfile
import subprocess

DATASET_SLUG = "elmadafri/the-wildfire-dataset"


def unzip_file(zip_path, dest_dir):
    print(f"Unzipping {zip_path} -> {dest_dir}")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(dest_dir)


def try_kagglehub(output_dir):
    try:
        import kagglehub
    except Exception:
        return False

    try:
        print("Using kagglehub.dataset_download()")
        path = kagglehub.dataset_download(DATASET_SLUG, download_path=output_dir)
        print("kagglehub returned:", path)
        return True
    except Exception as e:
        print("kagglehub failed:", e)
        return False


def try_kaggle_api(output_dir):
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("kaggle package not installed")
        return False

    try:
        print("Using Kaggle API (kaggle package)")
        api = KaggleApi()
        api.authenticate()
        dest = output_dir
        api.dataset_download_files(DATASET_SLUG, path=dest, unzip=False, quiet=False)
        # Kaggle API will create a zip file named after dataset; find it
        # The filename is not strictly defined; find the first zip in dest
        for f in os.listdir(dest):
            if f.endswith('.zip'):
                zip_path = os.path.join(dest, f)
                unzip_file(zip_path, dest)
                return True
        return True
    except Exception as e:
        print("Kaggle Python API failed:", e)
        return False


def try_kaggle_cli(output_dir):
    # Check if `kaggle` is on PATH
    try:
        res = subprocess.run(["kaggle", "--version"], capture_output=True, text=True)
        if res.returncode != 0:
            print("kaggle CLI not available")
            return False
    except FileNotFoundError:
        print("kaggle CLI not found")
        return False

    try:
        print("Using kaggle CLI to download dataset")
        subprocess.check_call(["kaggle", "datasets", "download", "-d", DATASET_SLUG, "-p", output_dir])
        # find zip
        for f in os.listdir(output_dir):
            if f.endswith('.zip'):
                unzip_file(os.path.join(output_dir, f), output_dir)
                break
        return True
    except Exception as e:
        print("kaggle CLI download failed:", e)
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", "-o", default="data", help="Output directory")
    parser.add_argument("--unzip", action="store_true", help="Unzip downloaded archive (if any)")
    args = parser.parse_args()

    out = os.path.abspath(args.output)
    os.makedirs(out, exist_ok=True)

    # Try kagglehub first
    if try_kagglehub(out):
        print("Downloaded with kagglehub")
        return

    # Try Kaggle API
    if try_kaggle_api(out):
        print("Downloaded with Kaggle API")
        return

    # Try CLI
    if try_kaggle_cli(out):
        print("Downloaded with kaggle CLI")
        return

    print("All download attempts failed. Ensure you have Kaggle credentials or install 'kagglehub' or 'kaggle' package.")
    print("Place your 'kaggle.json' in %USERPROFILE%\\.kaggle\\kaggle.json and try again.")


if __name__ == '__main__':
    main()
