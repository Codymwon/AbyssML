"""
Main entry point for the AI-Driven Hybrid eDNA Classifier pipeline.
This script orchestrates the data preparation, model training, and 
classification steps, providing a clean command-line interface.
"""
import argparse
import os
import pandas as pd
import logging

# Setup clean logging for the main controller
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# To allow imports from the 'src' directory
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preparation import prepare_data
from supervised_model import SupervisedEDNAClassifier
from unsupervised_model import UnsupervisedEDNAExplorer
from pipeline import HybridClassifier

def main():
    parser = argparse.ArgumentParser(
        description="AI-Driven Hybrid eDNA Classifier Pipeline",
        formatter_class=argparse.RawTextHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="Available commands")

    # --- Command to prepare training data ---
    parser_prep = subparsers.add_parser(
        'prepare-data', 
        help="Filter a raw FASTA database for Eukaryotes and extract V4 barcodes."
    )
    parser_prep.add_argument('--input_fasta', required=True, help="Path to the raw input FASTA database (e.g., from SILVA).")
    parser_prep.add_argument('--output_fasta', required=True, help="Path to save the processed V4 barcode FASTA file.")
    
    # --- Command to train the supervised model ---
    parser_train_sup = subparsers.add_parser(
        'train-supervised', 
        help="Train the supervised hierarchical classifier."
    )
    parser_train_sup.add_argument('--fasta_file', required=True, help="Path to the processed training FASTA (V4 barcodes).")
    parser_train_sup.add_argument('--model_path', default="models/supervised", help="Directory to save the trained supervised model.")
    parser_train_sup.add_argument('--epochs', type=int, default=200, help="Maximum number of training epochs.")
    parser_train_sup.add_argument('--batch_size', type=int, default=64, help="Training batch size.")

    # --- Command to train the unsupervised model ---
    parser_train_unsup = subparsers.add_parser(
        'train-unsupervised', 
        help="Train the unsupervised autoencoder for novelty discovery."
    )
    parser_train_unsup.add_argument('--fasta_file', required=True, help="Path to the processed training FASTA (V4 barcodes).")
    parser_train_unsup.add_argument('--model_path', default="models/unsupervised", help="Directory to save the trained unsupervised model.")
    parser_train_unsup.add_argument('--epochs', type=int, default=100, help="Maximum number of training epochs.")
    parser_train_unsup.add_argument('--batch_size', type=int, default=64, help="Training batch size.")
    
    # --- Command to run the full pipeline on a sample ---
    parser_run = subparsers.add_parser(
        'run-pipeline', 
        help="Run the full hybrid classification pipeline on a sample FASTA file."
    )
    parser_run.add_argument('--fasta_file', required=True, help="Path to the raw input sample FASTA file.")
    parser_run.add_argument('--output_file', required=True, help="Path to save the output CSV results file.")
    parser_run.add_argument('--sup_model_path', default="models/supervised", help="Path to the trained supervised model directory.")
    parser_run.add_argument('--unsup_model_path', default="models/unsupervised", help="Path to the trained unsupervised model directory.")
    parser_run.add_argument('--confidence_threshold', type=float, default=0.5, help="Confidence threshold for supervised classification.")
    parser_run.add_argument('--min_cluster_size', type=int, default=3, help="Minimum sequences to form a novel cluster.")

    args = parser.parse_args()

    # --- Command Execution Logic ---
    if args.command == 'prepare-data':
        os.makedirs(os.path.dirname(args.output_fasta), exist_ok=True)
        prepare_data(args.input_fasta, args.output_fasta)
        
    elif args.command == 'train-supervised':
        classifier = SupervisedEDNAClassifier()
        classifier.train(
            fasta_file=args.fasta_file,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        classifier.save(model_path=args.model_path)
        
    elif args.command == 'train-unsupervised':
        explorer = UnsupervisedEDNAExplorer()
        explorer.train(
            fasta_file=args.fasta_file,
            epochs=args.epochs,
            batch_size=args.batch_size
        )
        explorer.save_model(model_path=args.model_path)

    elif args.command == 'run-pipeline':
        os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
        engine = HybridClassifier(
            supervised_path=args.sup_model_path,
            unsupervised_path=args.unsup_model_path,
            confidence_threshold=args.confidence_threshold
        )
        # Note: The QC parameters are hardcoded in the pipeline module for simplicity, but could also be args
        results, removed_report = engine.classify_fasta(
            fasta_file=args.fasta_file,
            min_cluster_size=args.min_cluster_size
        )
        
        # --- Clean Reporting Logic ---
        if results:
            df = pd.DataFrame(results)
            df.to_csv(args.output_file, index=False)
            
            print("\n" + "="*60)
            print("              CLASSIFICATION RESULTS SUMMARY")
            print("="*60)
            print(f"Total sequences processed (after QC): {len(df)}")
            print(df['Status'].value_counts().to_string())
            print("-"*60)
            print(f"\nShowing a preview of the results:")
            print(df.head(10).to_string())
            print("\n...")
            print(f"Full results for all {len(df)} sequences have been saved to:")
            print(f"==> {os.path.abspath(args.output_file)}")
            print("="*60)
        else:
            logger.info("Processing finished with no high-quality sequences to analyze.")

        if removed_report:
            print("\n" + "="*60)
            print("      SEQUENCES REMOVED BY QUALITY FILTER")
            print("="*60)
            removed_df = pd.DataFrame(removed_report)
            print(removed_df.to_string(index=False))
            print("="*60)

if __name__ == "__main__":
    main()