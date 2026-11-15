package com.chickendetect.data.model

data class AnomalyIncident(
    val incident_id: String = "",
    val timestamp: Long = 0L,
    val time_str: String = "",
    val track_id: Int = 0,
    val severity: String = "WARNING", // "LOW", "WARNING", "CRITICAL"
    val anomaly_score: Double = 0.0,
    val duration_sec: Int = 0,
    val primary_cue: String = "Abnormal Movement Pattern",
    val snapshot_url: String = ""
)

data class BehaviorHours(
    val ingestive_hours: Double = 0.0,
    val active_hours: Double = 0.0,
    val resting_hours: Double = 0.0
)

data class DailySummary(
    val date: String = "",
    val total_anomalies: Int = 0,
    val peak_anomaly_score: Double = 0.0,
    val peak_time: String = "--:--",
    val avg_flock_count: Int = 0,
    val behavior_breakdown: BehaviorHours = BehaviorHours(),
    val updated_at: Long = 0L
)

data class HourlyActivity(
    val hour: Int = 0,
    val anomaly_count: Int = 0,
    val avg_score: Double = 0.0,
    val active_pct: Double = 0.0
)

data class DailyLog(
    val date: String = "",
    val summary: DailySummary = DailySummary(),
    val hourly_activity: Map<String, HourlyActivity> = emptyMap(),
    val incidents: List<AnomalyIncident> = emptyList()
)
