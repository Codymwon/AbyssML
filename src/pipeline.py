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
    """Integrates QC, supervised, and unsupervised models for end-to-end classification."""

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

    def classify_fasta(self, fasta_file, min_len=200, max_len=500, max_n=10, min_cluster_size=3):
        """
        Performs integrated QC and hybrid classification on a FASTA file, processing
        in batches to conserve memory.
        """
        logger.info(f"Starting integrated pipeline for {fasta_file}...")
        
        # Load all raw sequences first
        raw_sequences, raw_seq_ids = [], []
        for record in SeqIO.parse(fasta_file, "fasta"):
            raw_sequences.append(str(record.seq))
            raw_seq_ids.append(record.id)
        
        # Step 0: Perform Quality Control
        sequences, seq_ids, removed_report = self._quality_filter_sequences(
            raw_sequences, raw_seq_ids, min_len, max_len, max_n
        )
        
        if not sequences:
            logger.warning("No sequences passed the quality filter.")
            return [], removed_report

        # Step 1: Supervised Triage
        logger.info(f"Step 1: Running supervised classification on {len(sequences)} quality-passed sequences...")
        X_supervised = np.array([self._sequence_to_numerical(seq, self.sup_max_seq_len) for seq in sequences])
        
        # --- FIX IS HERE ---
        # Predict in batches to prevent out-of-memory errors
        predictions = self.supervised_model.predict(X_supervised, batch_size=32)
        
        triage_level = 'species' if 'species' in self.label_encoders else 'genus'
        logger.info(f"Using '{triage_level}' level for confidence triage.")

        probs = predictions[triage_level]
        indices = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        labels = self.label_encoders[triage_level].inverse_transform(indices)

        final_results = []
        low_confidence_data = {'sequences': [], 'ids': []}

        for i in range(len(sequences)):
            if confidences[i] >= self.confidence_threshold:
                final_results.append({
                    'Sequence_ID': seq_ids[i], 
                    'Status': 'Classified', 
                    'Prediction': labels[i], 
                    'Confidence': f"{confidences[i]:.4f}"
                })
            else:
                low_confidence_data['sequences'].append(sequences[i])
                low_confidence_data['ids'].append(seq_ids[i])
        
        logger.info(f"Supervised triage complete. Found {len(final_results)} high-confidence classifications.")
        
        # Step 2: Unsupervised Clustering
        if low_confidence_data['sequences']:
            num_low_conf = len(low_confidence_data['sequences'])
            logger.info(f"Step 2: Running unsupervised clustering on {num_low_conf} low-confidence sequences...")
            
            X_unsupervised = np.array([self._sequence_to_numerical(seq, self.unsup_max_seq_len) for seq in low_confidence_data['sequences']])
            
            # --- AND FIX IS HERE ---
            # Predict in batches here as well
            embeddings = self.unsupervised_encoder.predict(X_unsupervised, batch_size=32)
            
            clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric='euclidean', core_dist_n_jobs=-1)
            cluster_labels = clusterer.fit_predict(embeddings)
            
            for i in range(num_low_conf):
                label = cluster_labels[i]
                final_results.append({
                    'Sequence_ID': low_confidence_data['ids'][i], 
                    'Status': 'Novel_Cluster' if label != -1 else 'Unclustered', 
                    'Prediction': f"Novel_Cluster_{label}" if label != -1 else 'Noise', 
                    'Confidence': 'N/A'
                })
            logger.info(f"Unsupervised clustering complete. Found {len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)} novel clusters.")
        else:
            logger.info("No low-confidence sequences to cluster.")
            
        return final_results, removed_report

    def _quality_filter_sequences(self, sequences, seq_ids, min_len, max_len, max_n):
        passed_sequences, passed_ids, removed_report = [], [], []
        initial_count = len(sequences)
        logger.info(f"Step 0: Applying Quality Filter on {initial_count} raw sequences...")
        logger.info(f"Criteria: Length {min_len}-{max_len} bp, Max 'N' count: {max_n}")

        for seq, seq_id in zip(sequences, seq_ids):
            seq_len, n_count = len(seq), seq.upper().count('N')
            
            passes_qc = True
            reasons = []

            # --- START OF FIX ---
            if not (min_len <= seq_len <= max_len):
                passes_qc = False
                reasons.append(f"Length ({seq_len} bp) outside range [{min_len}-{max_len}]")
            
            if n_count > max_n:
                passes_qc = False
                reasons.append(f"Ambiguous bases ({n_count}) exceeds max ({max_n})")
            # --- END OF FIX ---

            if passes_qc:
                passed_sequences.append(seq)
                passed_ids.append(seq_id)
            else:
                removed_report.append({'Sequence_ID': seq_id, 'Reason for Removal': '; '.join(reasons)})
        
        logger.info(f"Quality Filter Complete: {len(passed_sequences)} out of {initial_count} sequences passed.")
        return passed_sequences, passed_ids, removed_report