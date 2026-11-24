package com.chickendetect.data.firebase

import android.util.Log
import com.chickendetect.data.model.*
import com.google.firebase.FirebaseApp
import com.google.firebase.database.*
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flow
import java.text.SimpleDateFormat
import java.util.*

class FirebaseRepository {

    private val TAG = "FirebaseRepository"
    private var isFirebaseAvailable = false
    private var database: FirebaseDatabase? = null

    /** True when Firebase is unreachable: the flows below emit SIMULATED demo data. */
    val isDemoMode: Boolean
        get() = !isFirebaseAvailable

    init {
        try {
            val app = FirebaseApp.getInstance()
            if (app != null) {
                database = FirebaseDatabase.getInstance().apply {
                    try { setPersistenceEnabled(true) } catch (_: Exception) {}
                }
                isFirebaseAvailable = true
                Log.i(TAG, "FirebaseDatabase successfully initialized.")
            }
        } catch (e: Throwable) {
            Log.w(TAG, "Firebase unavailable or unconfigured, running in offline demo mode: ${e.message}")
            isFirebaseAvailable = false
            database = null
        }
    }

    /**
     * Observes real-time status of the flock from /status/current (or simulated flow in demo mode).
     *
     * DEMO MODE: values are SIMULATED, rescaled to the backend's reconstruction-error
     * scale (threshold 2.268). They are labelled as demo in the UI — never real flock data.
     */
    fun observeCurrentStatus(): Flow<FlockStatus> {
        val db = database
        if (!isFirebaseAvailable || db == null) {
            return flow {
                var tick = 0
                while (true) {
                    val score = 1.47 + (Math.sin(tick * 0.2) * 0.49)
                    val status = if (score > 2.268) "WARNING" else "NORMAL"
                    emit(
                        FlockStatus(
                            flock_count = 34,
                            active_tracks = 32,
                            anomaly_score = score,
                            anomaly_threshold = 2.268,
                            status = status,
                            behavior_distribution = BehaviorDistribution(
                                ingestive_pct = 28.0,
                                active_pct = 32.0,
                                resting_pct = 40.0
                            ),
                            updated_at = System.currentTimeMillis() / 1000
                        )
                    )
                    tick++
                    delay(2000)
                }
            }
        }

        return callbackFlow {
            val ref = db.getReference("status/current")
            val listener = object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val status = snapshot.getValue(FlockStatus::class.java)
                    if (status != null) {
                        trySend(status)
                    } else {
                        trySend(FlockStatus(status = "NORMAL", flock_count = 34, active_tracks = 32))
                    }
                }

                override fun onCancelled(error: DatabaseError) {
                    Log.e(TAG, "Current status listener cancelled: ${error.message}")
                }
            }
            ref.addValueEventListener(listener)
            awaitClose { ref.removeEventListener(listener) }
        }
    }

    /**
     * Observes live camera stream info (RTSP, HLS, Snapshot) from /stream/info.
     */
    fun observeStreamInfo(): Flow<StreamInfo> {
        val db = database
        if (!isFirebaseAvailable || db == null) {
            return flow {
                emit(
                    StreamInfo(
                        is_online = true,
                        camera_id = "cam_01",
                        camera_name = "Barn 1 - Feeder Line",
                        rtsp_url = "rtsp://farm.local:8554/live/barn1",
                        hls_url = "",
                        snapshot_url = "https://images.unsplash.com/photo-1548550023-2bdb3c5beed7?auto=format&fit=crop&w=800&q=80",
                        updated_at = System.currentTimeMillis() / 1000
                    )
                )
            }
        }

        return callbackFlow {
            val ref = db.getReference("stream/info")
            val listener = object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val info = snapshot.getValue(StreamInfo::class.java)
                    trySend(info ?: StreamInfo(is_online = true, camera_name = "Barn 1 - Feeder Line"))
                }

                override fun onCancelled(error: DatabaseError) {
                    Log.e(TAG, "Stream info listener cancelled: ${error.message}")
                }
            }
            ref.addValueEventListener(listener)
            awaitClose { ref.removeEventListener(listener) }
        }
    }

    /**
     * Observes diagnostic status of Stage 1, Stage 2, and Stage 3 from /stages.
     */
    fun observeStagesStatus(): Flow<AllStagesStatus> {
        val db = database
        if (!isFirebaseAvailable || db == null) {
            return flow {
                emit(
                    AllStagesStatus(
                        stage1 = Stage1Status(
                            name = "Bird Detection & Tracking",
                            model = "RT-DETRv2-S (PResNet-18)",
                            tracker = "ByteTrack",
                            fps = 29.4,
                            latency_ms = 34.0,
                            active_tracks = 32,
                            status = "HEALTHY",
                            updated_at = System.currentTimeMillis() / 1000
                        ),
                        stage2 = Stage2Status(
                            name = "Micro-Temporal Behavior Classification",
                            model = "VideoMAE-Small",
                            window_size = 16,
                            throughput_clips_per_sec = 10.2,
                            last_classified_count = 120,
                            status = "HEALTHY",
                            updated_at = System.currentTimeMillis() / 1000
                        ),
                        stage3 = Stage3Status(
                            name = "Macro-Temporal Anomaly Detection",
                            model = "LSTM Autoencoder (Unsupervised)",
                            cadence_sec = 1.0,
                            threshold_percentile = 99,
                            reconstruction_loss = 1.65,
                            threshold = 2.268,
                            status = "HEALTHY",
                            updated_at = System.currentTimeMillis() / 1000
                        )
                    )
                )
            }
        }

        return callbackFlow {
            val ref = db.getReference("stages")
            val listener = object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val stage1 = snapshot.child("stage1").getValue(Stage1Status::class.java) ?: Stage1Status(status = "HEALTHY", fps = 29.2)
                    val stage2 = snapshot.child("stage2").getValue(Stage2Status::class.java) ?: Stage2Status(status = "HEALTHY", throughput_clips_per_sec = 10.0)
                    val stage3 = snapshot.child("stage3").getValue(Stage3Status::class.java) ?: Stage3Status(status = "HEALTHY", reconstruction_loss = 1.65)
                    trySend(AllStagesStatus(stage1, stage2, stage3))
                }

                override fun onCancelled(error: DatabaseError) {
                    Log.e(TAG, "Stages listener cancelled: ${error.message}")
                }
            }
            ref.addValueEventListener(listener)
            awaitClose { ref.removeEventListener(listener) }
        }
    }

    /**
     * Observes daily logs for a given date string (YYYY-MM-DD) from /daily_logs/{date}.
     */
    fun observeDailyLog(dateStr: String): Flow<DailyLog> {
        val db = database
        if (!isFirebaseAvailable || db == null) {
            return flow {
                val demoIncidents = listOf(
                    AnomalyIncident(
                        incident_id = "inc_101",
                        timestamp = System.currentTimeMillis() - 3600000,
                        time_str = "10:15:20",
                        track_id = 14,
                        severity = "WARNING",
                        anomaly_score = 3.00,
                        duration_sec = 35,
                        primary_cue = "Prolonged Stillness (Lethargy)",
                        snapshot_url = "https://images.unsplash.com/photo-1548550023-2bdb3c5beed7?auto=format&fit=crop&w=400&q=80"
                    ),
                    AnomalyIncident(
                        incident_id = "inc_102",
                        timestamp = System.currentTimeMillis() - 7200000,
                        time_str = "09:20:11",
                        track_id = 22,
                        severity = "CRITICAL",
                        anomaly_score = 4.72,
                        duration_sec = 60,
                        primary_cue = "Abnormal Flock Crowding",
                        snapshot_url = "https://images.unsplash.com/photo-1516467508483-a7212febe31a?auto=format&fit=crop&w=400&q=80"
                    )
                )

                emit(
                    DailyLog(
                        date = dateStr,
                        summary = DailySummary(
                            date = dateStr,
                            total_anomalies = 2,
                            peak_anomaly_score = 4.72,
                            peak_time = "09:20:11",
                            avg_flock_count = 33,
                            behavior_breakdown = BehaviorHours(
                                ingestive_hours = 5.5,
                                active_hours = 6.2,
                                resting_hours = 12.3
                            )
                        ),
                        incidents = demoIncidents
                    )
                )
            }
        }

        return callbackFlow {
            val ref = db.getReference("daily_logs").child(dateStr)
            val listener = object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val summary = snapshot.child("summary").getValue(DailySummary::class.java) ?: DailySummary(date = dateStr)
                    
                    val hourlyMap = mutableMapOf<String, HourlyActivity>()
                    snapshot.child("hourly_activity").children.forEach { child ->
                        val key = child.key ?: return@forEach
                        val activity = child.getValue(HourlyActivity::class.java)
                        if (activity != null) {
                            hourlyMap[key] = activity
                        }
                    }

                    val incidentList = mutableListOf<AnomalyIncident>()
                    snapshot.child("incidents").children.forEach { child ->
                        val incident = child.getValue(AnomalyIncident::class.java)
                        if (incident != null) {
                            val finalIncident = if (incident.incident_id.isEmpty()) {
                                incident.copy(incident_id = child.key ?: "")
                            } else incident
                            incidentList.add(finalIncident)
                        }
                    }

                    incidentList.sortByDescending { it.timestamp }
                    trySend(DailyLog(date = dateStr, summary = summary, hourly_activity = hourlyMap, incidents = incidentList))
                }

                override fun onCancelled(error: DatabaseError) {
                    Log.e(TAG, "Daily log listener cancelled: ${error.message}")
                }
            }
            ref.addValueEventListener(listener)
            awaitClose { ref.removeEventListener(listener) }
        }
    }

    companion object {
        fun getTodayString(): String {
            val sdf = SimpleDateFormat("yyyy-MM-dd", Locale.US)
            return sdf.format(Date())
        }
    }
}
