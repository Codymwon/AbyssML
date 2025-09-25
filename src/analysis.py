"""
Module for Ecological Analysis & Biodiversity Assessment
Takes classification results and calculates key ecological metrics.
"""
import os
import logging
import pandas as pd
import matplotlib.pyplot as plt
import skbio
from skbio.diversity import alpha_diversity, beta_diversity
from skbio.stats.ordination import pcoa

logger = logging.getLogger(__name__)

def run_analysis(result_files, output_dir):
    """
    Main function to run the full analysis pipeline on one or more result files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Create abundance matrix
    logger.info("Creating abundance matrix...")
    all_dfs = []
    for file_path in result_files:
        sample_name = os.path.basename(file_path).replace('_results.csv', '').replace('.csv', '')
        df = pd.read_csv(file_path)
        df['Sample'] = sample_name
        all_dfs.append(df)
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    abundance_matrix = pd.crosstab(combined_df['Sample'], combined_df['Prediction'])
    matrix_path = os.path.join(output_dir, "abundance_matrix.csv")
    abundance_matrix.to_csv(matrix_path)
    logger.info(f"Abundance matrix saved to {matrix_path}")

    # --- START OF FIX ---
    # 2. Calculate and save alpha diversity one metric at a time
    logger.info("Calculating alpha diversity...")
    adiv_results = {}
    metrics_to_calc = ['observed_otus', 'shannon', 'simpson']
    for metric in metrics_to_calc:
        adiv_results[metric] = alpha_diversity(
            metric, abundance_matrix.values, ids=abundance_matrix.index.tolist()
        )
    
    alpha_div_df = pd.DataFrame(adiv_results)
    # --- END OF FIX ---

    alpha_path = os.path.join(output_dir, "alpha_diversity.csv")
    alpha_div_df.to_csv(alpha_path)
    logger.info(f"Alpha diversity metrics saved to {alpha_path}")

    # 3. Calculate beta diversity and generate PCoA plot (if multiple samples)
    if len(abundance_matrix) >= 2:
        logger.info("Calculating beta diversity and generating PCoA plot...")
        bc_dist_matrix = beta_diversity("braycurtis", abundance_matrix.values, abundance_matrix.index.tolist())
        pcoa_results = pcoa(bc_dist_matrix)
        fig = pcoa_results.plot(figsize=(8, 8))
        pcoa_path = os.path.join(output_dir, "beta_diversity_pcoa.png")
        fig.savefig(pcoa_path, dpi=300)
        plt.close(fig)
        logger.info(f"PCoA plot saved to {pcoa_path}")
    
    # 4. Generate taxonomic composition plot
    logger.info("Plotting taxonomic composition...")
    relative_abundance = abundance_matrix.div(abundance_matrix.sum(axis=1), axis=0) * 100
    top_n = 20
    if len(relative_abundance.columns) > top_n:
        top_taxa = relative_abundance.sum().sort_values(ascending=False).index[:top_n]
        plot_data = relative_abundance[top_taxa].copy()
        plot_data['Other'] = 100 - plot_data.sum(axis=1)
    else:
        plot_data = relative_abundance

    fig, ax = plt.subplots(figsize=(12, 8))
    plot_data.plot(kind='bar', stacked=True, ax=ax, cmap='tab20')
    ax.set_ylabel("Relative Abundance (%)")
    ax.set_xlabel("Sample")
    ax.set_title("Taxonomic Composition of Samples")
    ax.legend(title='Taxa', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    comp_path = os.path.join(output_dir, "taxonomic_composition.png")
    fig.savefig(comp_path, dpi=300)
    plt.close(fig)
    logger.info(f"Taxonomic composition plot saved to {comp_path}")