# Stage 3 Final Model: Macro-Temporal Anomaly Detection (LSTM-AE)

Place the final trained LSTM Autoencoder checkpoint in this directory.

## Expected Filename
`stage3_lstm_ae_final.pt`

## Specifications
- **Architecture**: PyTorch LSTM Autoencoder with Latent Bottleneck (16 dimensions)
- **Input Dimensions**: $(B, 32, 12)$ — 32 timesteps of 12 spatial/kinematic features
- **Output**: Reconstruction loss (MSE) computed against the input sequence
- **Expected Keys in Checkpoint**:
  - `model_state_dict`: Weight tensors for Encoder and Decoder LSTMs
  - `threshold`: Cutoff anomaly reconstruction error (e.g., 99th percentile)
  - `feature_names`: List of 12 feature names
  - `means`: Feature normalization mean vector
  - `stds`: Feature normalization std vector
  - `config`: Hyperparameters dictionary

## Fallback
If this file is not found, the pipeline falls back to:
`backend/stage3_anomaly/models/stage3_lstm_ae.pt`
