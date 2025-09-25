"""
Module for the unsupervised eDNA sequence explorer.
Contains the UnsupervisedEDNAExplorer class which wraps a sequence
autoencoder and HDBSCAN for clustering.
"""
import os
import logging
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Embedding, Conv1D, BatchNormalization, ReLU, Add, MaxPooling1D, UpSampling1D, Dense, Dropout, Flatten, Reshape)
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from Bio import SeqIO
import hdbscan

logger = logging.getLogger(__name__)

class UnsupervisedEDNAExplorer:
    """
    Manages the training and use of a sequence autoencoder for embedding
    and a HDBSCAN model for clustering.
    """
    def __init__(self, max_seq_length=352, embedding_dim=64, dropout_rate=0.4, l2_lambda=1e-5):
        self.max_seq_length = max_seq_length
        self.vocab_size = 5
        self.embedding_dim = embedding_dim
        self.dropout_rate = dropout_rate
        self.l2_lambda = l2_lambda
        self.nucleotide_map = {'A': 1, 'T': 2, 'G': 3, 'C': 4, 'N': 0, 'U': 2}
        self.autoencoder = None
        self.encoder = None

    def build_autoencoder(self):
        inputs = Input(shape=(self.max_seq_length,))
        x = Embedding(input_dim=self.vocab_size, output_dim=128)(inputs)
        x = Conv1D(64, 7, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = MaxPooling1D(2)(x)
        res_input = x
        x = Conv1D(64, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Conv1D(64, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = Add()([res_input, x])
        x = ReLU()(x)
        x = MaxPooling1D(2)(x)
        x = Flatten()(x)
        x = Dense(256, activation='relu', kernel_regularizer=l2(self.l2_lambda))(x)
        x = Dropout(self.dropout_rate)(x)
        bottleneck = Dense(self.embedding_dim, name='bottleneck_embedding')(x)
        self.encoder = Model(inputs, bottleneck, name='encoder')

        decoder_input = Input(shape=(self.embedding_dim,))
        x = Dense(256, activation='relu', kernel_regularizer=l2(self.l2_lambda))(decoder_input)
        pre_flatten_shape = (88, 64) 
        x = Dense(np.prod(pre_flatten_shape), activation='relu')(x)
        x = Reshape(pre_flatten_shape)(x)
        x = UpSampling1D(2)(x)
        res_input_dec = x
        x = Conv1D(64, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        x = Conv1D(64, 5, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = Add()([res_input_dec, x])
        x = ReLU()(x)
        x = UpSampling1D(2)(x)
        x = Conv1D(64, 7, padding='same', kernel_regularizer=l2(self.l2_lambda))(x)
        x = BatchNormalization()(x)
        x = ReLU()(x)
        outputs = Conv1D(self.vocab_size, 3, activation='softmax', padding='same')(x)
        decoder = Model(decoder_input, outputs, name='decoder')
        self.autoencoder = Model(inputs, decoder(self.encoder(inputs)), name='autoencoder')
        
    def train(self, fasta_file, max_sequences=None, epochs=100, batch_size=64):
        logger.info(f"Loading sequences from {fasta_file}...")
        sequences = []
        for i, record in enumerate(SeqIO.parse(fasta_file, "fasta")):
            if max_sequences is not None and i >= max_sequences:
                break
            sequences.append(str(record.seq).upper())
        
        X = np.array([self._sequence_to_numerical(seq) for seq in sequences])
        dataset = tf.data.Dataset.from_tensor_slices((X, X))
        dataset = dataset.shuffle(buffer_size=len(X)).batch(batch_size).prefetch(tf.data.AUTOTUNE)
        
        self.build_autoencoder()

        num_batches = len(dataset)
        val_size = int(num_batches * 0.1)
        train_dataset = dataset.skip(val_size)
        val_dataset = dataset.take(val_size)
        steps_per_epoch = len(train_dataset)

        lr_schedule = ExponentialDecay(initial_learning_rate=1e-3, decay_steps=steps_per_epoch * 15, decay_rate=0.5)
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        self.autoencoder.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        self.autoencoder.summary()

        callbacks = [tf.keras.callbacks.EarlyStopping(patience=10, monitor='val_loss', restore_best_weights=True)]
        
        logger.info(f"Starting autoencoder training for up to {epochs} epochs...")
        self.autoencoder.fit(train_dataset, validation_data=val_dataset, epochs=epochs, callbacks=callbacks, verbose=1)
        logger.info("Training complete.")

    def save_model(self, model_path="models/unsupervised"):
        """Saves the autoencoder and encoder models."""
        os.makedirs(model_path, exist_ok=True)
        self.autoencoder.save(os.path.join(model_path, "autoencoder.keras"))
        self.encoder.save(os.path.join(model_path, "encoder.keras"))
        logger.info(f"Unsupervised models saved to {model_path}")
        
    def _sequence_to_numerical(self, seq):
        num_seq = [self.nucleotide_map.get(base.upper(), 0) for base in seq]
        if len(num_seq) > self.max_seq_length:
            num_seq = num_seq[:self.max_seq_length]
        else:
            num_seq.extend([0] * (self.max_seq_length - len(num_seq)))
        return np.array(num_seq, dtype=np.int32)