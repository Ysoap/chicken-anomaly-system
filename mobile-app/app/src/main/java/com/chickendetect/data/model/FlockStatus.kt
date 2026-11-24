package com.chickendetect.data.model

data class BehaviorDistribution(
    val ingestive_pct: Double = 0.0,
    val active_pct: Double = 0.0,
    val resting_pct: Double = 0.0
)

data class FlockStatus(
    val flock_count: Int = 0,
    val active_tracks: Int = 0,
    val anomaly_score: Double = 0.0,
    val anomaly_threshold: Double = 2.268, // LSTM-AE reconstruction-error scale (backend scorer, mu+3sigma)
    val status: String = "NORMAL", // "NORMAL", "WARNING", "CRITICAL"
    val behavior_distribution: BehaviorDistribution = BehaviorDistribution(),
    val updated_at: Long = 0L
)
