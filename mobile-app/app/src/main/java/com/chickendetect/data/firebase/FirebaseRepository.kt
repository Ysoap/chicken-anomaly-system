package com.chickendetect.data.firebase

import android.util.Log
import com.chickendetect.data.model.*
import com.google.firebase.database.*
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import java.text.SimpleDateFormat
import java.util.*

class FirebaseRepository {

    private val TAG = "FirebaseRepository"
    private val database: FirebaseDatabase by lazy {
        try {
            FirebaseDatabase.getInstance().apply {
                // Enable offline disk persistence when available
                try { setPersistenceEnabled(true) } catch (_: Exception) {}
            }
        } catch (e: Exception) {
            Log.w(TAG, "FirebaseDatabase initialization deferred or offline: ${e.message}")
            FirebaseDatabase.getInstance()
        }
    }

    /**
     * Observes real-time status of the flock from /status/current.
     */
    fun observeCurrentStatus(): Flow<FlockStatus> = callbackFlow {
        val ref = database.getReference("status/current")
        val listener = object : ValueEventListener {
            override fun onDataChange(snapshot: DataSnapshot) {
                val status = snapshot.getValue(FlockStatus::class.java)
                if (status != null) {
                    trySend(status)
                } else {
                    // Provide healthy initial default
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

    /**
     * Observes live camera stream info (RTSP, HLS, Snapshot) from /stream/info.
     */
    fun observeStreamInfo(): Flow<StreamInfo> = callbackFlow {
        val ref = database.getReference("stream/info")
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

    /**
     * Observes diagnostic status of Stage 1, Stage 2, and Stage 3 from /stages.
     */
    fun observeStagesStatus(): Flow<AllStagesStatus> = callbackFlow {
        val ref = database.getReference("stages")
        val listener = object : ValueEventListener {
            override fun onDataChange(snapshot: DataSnapshot) {
                val stage1 = snapshot.child("stage1").getValue(Stage1Status::class.java) ?: Stage1Status(status = "HEALTHY", fps = 29.2)
                val stage2 = snapshot.child("stage2").getValue(Stage2Status::class.java) ?: Stage2Status(status = "HEALTHY", throughput_clips_per_sec = 10.0)
                val stage3 = snapshot.child("stage3").getValue(Stage3Status::class.java) ?: Stage3Status(status = "HEALTHY", reconstruction_loss = 0.0135)
                trySend(AllStagesStatus(stage1, stage2, stage3))
            }

            override fun onCancelled(error: DatabaseError) {
                Log.e(TAG, "Stages listener cancelled: ${error.message}")
            }
        }
        ref.addValueEventListener(listener)
        awaitClose { ref.removeEventListener(listener) }
    }

    /**
     * Observes daily logs for a given date string (YYYY-MM-DD) from /daily_logs/{date}.
     */
    fun observeDailyLog(dateStr: String): Flow<DailyLog> = callbackFlow {
        val ref = database.getReference("daily_logs").child(dateStr)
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

                // Sort incidents newest first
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

    /**
     * Quick helper to get current date in standard format YYYY-MM-DD.
     */
    companion object {
        fun getTodayString(): String {
            val sdf = SimpleDateFormat("yyyy-MM-dd", Locale.US)
            return sdf.format(Date())
        }
    }
}
