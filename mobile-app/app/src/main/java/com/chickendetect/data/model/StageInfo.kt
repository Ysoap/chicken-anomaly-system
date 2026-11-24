package com.chickendetect.data.model

data class Stage1Status(
    val name: String = "Bird Detection & Tracking",
    val model: String = "RT-DETRv2-S (PResNet-18)",
    val tracker: String = "ByteTrack",
    val fps: Double = 0.0,
    val latency_ms: Double = 0.0,
    val active_tracks: Int = 0,
    val status: String = "IDLE", // "HEALTHY", "WARNING", "OFFLINE"
    val updated_at: Long = 0L
)

data class Stage2Status(
    val name: String = "Micro-Temporal Behavior Classification",
    val model: String = "VideoMAE-Small",
    val window_size: Int = 16,
    val throughput_clips_per_sec: Double = 0.0,
    val last_classified_count: Int = 0,
    val status: String = "IDLE",
    val updated_at: Long = 0L
)

data class Stage3Status(
    val name: String = "Macro-Temporal Anomaly Detection",
    val model: String = "LSTM Autoencoder (Unsupervised)",
    val cadence_sec: Double = 1.0,
    val threshold_percentile: Int = 99,
    val reconstruction_loss: Double = 0.0,
    val threshold: Double = 2.268, // LSTM-AE reconstruction-error scale (backend scorer, mu+3sigma)
    val status: String = "IDLE",
    val updated_at: Long = 0L
)

data class AllStagesStatus(
    val stage1: Stage1Status = Stage1Status(),
    val stage2: Stage2Status = Stage2Status(),
    val stage3: Stage3Status = Stage3Status()
)
