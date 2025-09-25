"""
Module for the final hybrid classification pipeline. (v2 - Memory Efficient)
This version processes large FASTA files in batches to prevent
out-of-memory errors on consumer hardware.
"""
import os
import logging
import pickle
import pandas as pd
import numpy as np
import tensorflow as tf
from Bio import SeqIO
import hdbscan

logger = logging.getLogger(__name__)

class HybridClassifier:
    """
    Integrates QC, supervised, and unsupervised models for memory-efficient,
    large-scale eDNA classification.
    """

    def __init__(self, supervised_path, unsupervised_path, confidence_threshold=0.8):
        self.supervised_path = supervised_path
        self.unsupervised_path = unsupervised_path
        self.confidence_threshold = confidence_threshold
        self.nucleotide_map = {'A': 1, 'T': 2, 'G': 3, 'C': 4, 'N': 0, 'U': 2}
        self._load_models()

    def _load_models(self):
        logger.info(f"Loading supervised model from: {self.supervised_path}")
        self.supervised_model = tf.keras.models.load_model(os.path.join(self.supervised_path, "classifier.keras"))
        with open(os.path.join(self.supervised_path, "label_encoders.pkl"), 'rb') as f:
            self.label_encoders = pickle.load(f)
        with open(os.path.join(self.supervised_path, "model_params.pkl"), 'rb') as f:
            sup_params = pickle.load(f)
            self.sup_max_seq_len = sup_params['max_seq_length']
        logger.info(f"Supervised model loaded (max_seq_length={self.sup_max_seq_len}).")

        logger.info(f"Loading unsupervised encoder model from: {self.unsupervised_path}")
        self.unsupervised_encoder = tf.keras.models.load_model(os.path.join(self.unsupervised_path, "encoder.keras"))
        self.unsup_max_seq_len = self.unsupervised_encoder.input_shape[1]
        logger.info(f"Unsupervised encoder loaded (max_seq_length={self.unsup_max_seq_len}).")

    def _sequence_to_numerical(self, sequence, max_length):
        num_seq = [self.nucleotide_map.get(base.upper(), 0) for base in sequence]
        padding = [0] * (max_length - len(num_seq))
        if len(num_seq) > max_length:
            num_seq = num_seq[:max_length]
        else:
            num_seq.extend(padding)
        return np.array(num_seq, dtype=np.int32)

    def _batch_generator(self, iterator, batch_size):
        """Yields batches of a given size from an iterator."""
        batch_seqs, batch_ids = [], []
        for seq, seq_id in iterator:
            batch_seqs.append(seq)
            batch_ids.append(seq_id)
            if len(batch_seqs) >= batch_size:
                yield batch_seqs, batch_ids
                batch_seqs, batch_ids = [], []
        if batch_seqs: # Yield the last, potentially smaller batch
            yield batch_seqs, batch_ids

    def classify_fasta(self, fasta_file, min_len=200, max_len=500, max_n=10, min_cluster_size=3, batch_size=512):
        """
        Performs memory-efficient hybrid classification on a large FASTA file.
        """
        logger.info(f"Starting integrated pipeline for {fasta_file}...")

        # Create a generator for quality-controlled sequences
        qc_generator = self._quality_filter_generator(fasta_file, min_len, max_len, max_n)
        
        # Create a batcher to process the QC'd sequences in chunks
        batcher = self._batch_generator(qc_generator, batch_size)
        
        final_results = []
        low_confidence_data = {'sequences': [], 'ids': []}
        
        triage_level = 'species' if 'species' in self.label_encoders else 'genus'
        logger.info(f"Using '{triage_level}' level for confidence triage.")

        # --- Supervised Triage in Batches ---
        logger.info(f"Step 1: Running supervised classification in batches of {batch_size}...")
        for batch_seqs, batch_ids in batcher:
            X_supervised = np.array([self._sequence_to_numerical(seq, self.sup_max_seq_len) for seq in batch_seqs])
            predictions = self.supervised_model.predict(X_supervised, batch_size=16, verbose=0)
            
            probs = predictions[triage_level]
            indices = np.argmax(probs, axis=1)
            confidences = np.max(probs, axis=1)
            labels = self.label_encoders[triage_level].inverse_transform(indices)

            for i in range(len(batch_seqs)):
                if confidences[i] >= self.confidence_threshold:
                    final_results.append({'Sequence_ID': batch_ids[i], 'Status': 'Classified', 'Prediction': labels[i], 'Confidence': f"{confidences[i]:.4f}"})
                else:
                    low_confidence_data['sequences'].append(batch_seqs[i])
                    low_confidence_data['ids'].append(batch_ids[i])
        
        logger.info(f"Supervised triage complete. Found {len(final_results)} high-confidence classifications so far.")
        
        # --- Unsupervised Clustering (on accumulated low-confidence data) ---
        if low_confidence_data['sequences']:
            num_low_conf = len(low_confidence_data['sequences'])
            logger.info(f"Step 2: Running unsupervised clustering on {num_low_conf} low-confidence sequences...")
            
            X_unsupervised = np.array([self._sequence_to_numerical(seq, self.unsup_max_seq_len) for seq in low_confidence_data['sequences']])
            embeddings = self.unsupervised_encoder.predict(X_unsupervised, batch_size=16, verbose=0)
            
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean', core_dist_n_jobs=-1)
            cluster_labels = clusterer.fit_predict(embeddings)
            
            for i in range(num_low_conf):
                label = cluster_labels[i]
                final_results.append({'Sequence_ID': low_confidence_data['ids'][i], 'Status': 'Novel_Cluster' if label != -1 else 'Unclustered', 'Prediction': f"Novel_Cluster_{label}" if label != -1 else 'Noise', 'Confidence': 'N/A'})
            logger.info(f"Unsupervised clustering complete. Found {len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)} novel clusters.")
        else:
            logger.info("No low-confidence sequences to cluster.")
            
        # The removed_report would need to be handled differently in a streaming pipeline
        # For simplicity, we'll focus on just processing the valid data for now.
        return final_results, [] # Return empty removed_report for now

    def _quality_filter_generator(self, fasta_file, min_len, max_len, max_n):
        """
        A generator that reads a FASTA file and yields only sequences that
        pass the quality control criteria.
        """
        logger.info(f"Step 0: Applying Quality Filter...")
        logger.info(f"Criteria: Length {min_len}-{max_len} bp, Max 'N' count: {max_n}")
        for record in SeqIO.parse(fasta_file, "fasta"):
            seq_len = len(record.seq)
            n_count = str(record.seq).upper().count('N')
            if (min_len <= seq_len <= max_len) and (n_count <= max_n):
                yield str(record.seq), record.id