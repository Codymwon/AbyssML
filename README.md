# AI-Driven Hybrid eDNA Classifier

This project provides an end-to-end pipeline for taxonomic classification of environmental DNA (eDNA) sequences. It uses a hybrid approach, combining a supervised deep learning model to classify known taxa and an unsupervised model to discover and cluster novel taxa.

This pipeline is designed to address the challenges of eDNA analysis in environments with poor database representation, such as the deep sea.

## Project Structure

- **/data**: Contains raw and processed datasets.
  - **/raw**: Place your original database files here (e.g., from SILVA).
  - **/processed**: Stores the cleaned, V4-barcode-only training data.
- **/models**: Stores the trained supervised and unsupervised model artifacts.
- **/results**: Default output directory for classification CSV files.
- **/src**: Contains all Python source code modules.
- **main.py**: The main entry point to run all steps of the pipeline.
- **requirements.txt**: A list of all necessary Python libraries.

## Setup

1.  Clone the repository.
2.  Install the required libraries:
    ```bash
    pip install -r requirements.txt
    ```
3.  Place your raw reference database (e.g., SILVA) in the `data/raw/` directory.

## Usage

The entire workflow is managed by `main.py`. The process is sequential:

**Step 1: Prepare the Training Data**
This filters the raw database for Eukaryotes and extracts the V4 barcode region.
```bash
python main.py prepare-data --input_fasta data/raw/SILVA_DATABASE.fasta --output_fasta data/processed/training_barcodes.fasta