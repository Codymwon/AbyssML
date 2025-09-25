"""
Module for the supervised hierarchical eDNA classifier.
Contains the SupervisedEDNAClassifier class for building, training,
and using the model.
"""
import os
import logging
import pickle
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Conv1D, BatchNormalization, ReLU, Add, GlobalAveragePooling1D, Dense, Dropout, Attention)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from Bio import SeqIO
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

logger = logging.getLogger(__name__)

class SupervisedEDNAClassifier:
    """
    A robust supervised model with an advanced architecture and class weighting
    to produce accurate, reliable hierarchical classifications.
    """
    def __init__(self, max_seq_length=352, embedding_dim=128, dropout_rate=0.5, l2_lambda=1e-4):
        self.max_seq_length = max_seq_length
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout_rate
        self.l2_lambda = l2_lambda
        self.vocab_size = 5
        self.nucleotide_map = {'A': 1, 'T': 2, 'G': 3, 'C': 4, 'N': 0, 'U': 2}
        self.taxonomy_levels = ['kingdom', 'phylum', 'class', 'order', 'family', 'genus', 'species']
        self.label_encoders = {level: LabelEncoder() for level in self.taxonomy_levels}
        self.model = None
        self.history = None

    @staticmethod
    def _augment_sequence(num_seq, mutation_rate=0.02):
        seq_len = len(num_seq)
        num_mutations = int(seq_len * mutation_rate)
        mutated_seq = np.copy(num_seq)
        for _ in range(num_mutations):
            pos = random.randint(0, seq_len - 1)
            if mutated_seq[pos] != 0:
                original_base = mutated_seq[pos]
                possible_mutations = [1, 2, 3, 4]
                possible_mutations.remove(original_base)
                mutated_seq[pos] = random.choice(possible_mutations)
        return mutated_seq.astype(np.int32)

    def _create_tf_dataset(self, X, y, sample_weights, batch_size, validation_split=0.1, augment=False):
        dataset = tf.data.Dataset.from_tensor_slices((X, y, sample_weights))
        dataset = dataset.shuffle(buffer_size=len(X), reshuffle_each_iteration=True)
        val_size = int(len(X) * validation_split)
        train_ds = dataset.skip(val_size)
        val_ds = dataset.take(val_size)

        if augment:
            @tf.function
            def tf_augment(x, y_dict, w_dict):
                y_flat_in = [y_dict[level] for level in self.taxonomy_levels]
                flat_tout = [tf.int32] + [tf.int64] * len(self.taxonomy_levels)
                def augment_py_func(x, *y_flat):
                    x_aug = self._augment_sequence(x.numpy())
                    return (x_aug,) + y_flat
                flat_outputs = tf.py_function(augment_py_func, [x] + y_flat_in, flat_tout)
                x_aug = flat_outputs[0]
                y_labels = flat_outputs[1:]
                y_out_dict = {level: label for level, label in zip(self.taxonomy_levels, y_labels)}
                x_aug.set_shape([self.max_seq_length])
                for level in self.taxonomy_levels:
                    y_out_dict[level].set_shape([])
                return x_aug, y_out_dict, w_dict
            
            train_ds = train_ds.map(tf_augment, num_parallel_calls=tf.data.AUTOTUNE)
        
        train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return train_ds, val_ds

    def build_model(self, num_classes_per_level):
        inputs = Input(shape=(self.max_seq_length,))
        x = Embedding(input_dim=self.vocab_size, output_dim=self.embedding_dim)(inputs)
        x = Conv1D(128, 7, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        res_input = x
        x = Conv1D(128, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Dropout(self.dropout_rate / 2)(x)
        x = Conv1D(128, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = Add()([res_input, x])
        x = ReLU()(x)
        x = Attention()([x, x])
        x = GlobalAveragePooling1D()(x)
        x = Dense(512, activation='relu', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        outputs = {}
        for level in self.taxonomy_levels:
            num_classes = num_classes_per_level.get(level)
            if num_classes and num_classes > 1:
                outputs[level] = Dense(num_classes, activation='softmax', name=level)(x)
        self.model = Model(inputs=inputs, outputs=outputs)

    def train(self, fasta_file, max_sequences=None, epochs=100, batch_size=64):
        logger.info(f"Loading data from {fasta_file} for preprocessing...")
        sequences, taxonomies = [], []
        for i, record in enumerate(SeqIO.parse(fasta_file, "fasta")):
            if max_sequences is not None and i >= max_sequences:
                break
            if len(record.seq) > 50 and ' ' in record.description:
                sequences.append(str(record.seq).upper())
                taxonomies.append(record.description.split(' ', 1)[1])
        
        X = np.array([self._sequence_to_numerical(seq) for seq in sequences])
        parsed_taxonomy = self._parse_taxonomy(taxonomies)
        
        y_encoded_dict, num_classes, sample_weights_dict = {}, {}, {}
        logger.info("Calculating sample weights to handle data imbalance...")
        for level in self.taxonomy_levels:
            labels = [t[level] for t in parsed_taxonomy]
            le = self.label_encoders[level]
            y_encoded = le.fit_transform(labels)
            y_encoded_dict[level] = y_encoded.astype(np.int64)
            classes = np.unique(y_encoded)
            num_classes[level] = len(classes)
            if len(classes) > 1:
                class_weights = compute_class_weight('balanced', classes=classes, y=y_encoded)
                class_weight_map = {int(c): w for c, w in zip(classes, class_weights)}
                sample_weights_dict[level] = np.array([class_weight_map[label] for label in y_encoded], dtype=np.float32)
            else:
                sample_weights_dict[level] = np.ones(len(y_encoded), dtype=np.float32)

        train_ds, val_ds = self._create_tf_dataset(X, y_encoded_dict, sample_weights_dict, batch_size, augment=True)
        self.build_model(num_classes)
        if not self.model.outputs:
            logger.error("Model has no outputs. Check data.")
            return

        lr_schedule = ExponentialDecay(initial_learning_rate=1e-3, decay_steps=len(train_ds) * 10, decay_rate=0.7)
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        loss_dict = {name: 'sparse_categorical_crossentropy' for name in self.model.output_names}
        metrics_dict = {name: 'accuracy' for name in self.model.output_names}
        weighted_metrics_dict = {name: 'accuracy' for name in self.model.output_names}
        self.model.compile(optimizer=optimizer, loss=loss_dict, metrics=metrics_dict, weighted_metrics=weighted_metrics_dict)
        self.model.summary()
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, monitor='val_loss', restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint('revised_best_model.keras', save_best_only=True, monitor='val_loss')
        ]
        logger.info("Starting model training with baked-in sample weights...")
        self.history = self.model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=1)

    def save(self, model_path="models/supervised"):
        os.makedirs(model_path, exist_ok=True)
        self.model.save(os.path.join(model_path, "classifier.keras"))
        with open(os.path.join(model_path, "label_encoders.pkl"), 'wb') as f:
            pickle.dump(self.label_encoders, f)
        params = {'max_seq_length': self.max_seq_length}
        with open(os.path.join(model_path, "model_params.pkl"), 'wb') as f:
            pickle.dump(params, f)
        logger.info(f"Supervised model saved to {model_path}")

    def _sequence_to_numerical(self, seq):
        num_seq = [self.nucleotide_map.get(base.upper(), 0) for base in seq]
        if len(num_seq) > self.max_seq_length:
            num_seq = num_seq[:self.max_seq_length]
        else:
            num_seq.extend([0] * (self.max_seq_length - len(num_seq)))
        return np.array(num_seq, dtype=np.int32)

    def _parse_taxonomy(self, taxonomy_strings):
        hierarchical_data = []
        for tax_string in taxonomy_strings:
            taxonomy = {level: 'Unknown' for level in self.taxonomy_levels}
            parts = [p.strip() for p in tax_string.split(';') if p.strip()]
            for i, part in enumerate(parts):
                if i < len(self.taxonomy_levels):
                    taxonomy[self.taxonomy_levels[i]] = part
            hierarchical_data.append(taxonomy)
        return hierarchical_data