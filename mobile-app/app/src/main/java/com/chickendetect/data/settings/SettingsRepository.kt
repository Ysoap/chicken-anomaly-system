package com.chickendetect.data.settings

import android.content.Context
import androidx.datastore.core.DataStore
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.floatPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

/**
 * Persists user settings with Jetpack DataStore (Preferences).
 *
 * Source of truth for stream URLs: /stream/info from Firebase (written by the
 * backend, §2.2 of the Firebase publisher design). The RTSP/HLS fields here are
 * MANUAL OVERRIDES only — blank means "follow /stream/info".
 *
 * Threshold scale: LSTM-AE reconstruction error, same scale as the backend
 * scorer (threshold 2.268, mu+3sigma). The slider value is the threshold the
 * app uses for the anomaly gauge; the flock status pill (NORMAL / WARNING /
 * CRITICAL) is still computed by the backend.
 */
val Context.settingsDataStore: DataStore<Preferences> by preferencesDataStore(name = "settings")

class SettingsRepository(private val context: Context) {

    companion object {
        /** Backend anomaly threshold (LSTM-AE v2, mu+3sigma). Do not rescale. */
        const val DEFAULT_THRESHOLD = 2.268f

        /** Slider range in the same reconstruction-error scale. */
        const val THRESHOLD_MIN = 0.5f
        const val THRESHOLD_MAX = 5.0f
    }

    private val rtspUrlOverrideKey = stringPreferencesKey("rtsp_url_override")
    private val hlsUrlOverrideKey = stringPreferencesKey("hls_url_override")
    private val notificationsEnabledKey = booleanPreferencesKey("notifications_enabled")
    private val thresholdKey = floatPreferencesKey("threshold")

    /** Manual RTSP override. Blank = follow /stream/info. */
    val rtspUrlOverride: Flow<String> =
        context.settingsDataStore.data.map { it[rtspUrlOverrideKey] ?: "" }

    /** Manual HLS override. Blank = follow /stream/info. */
    val hlsUrlOverride: Flow<String> =
        context.settingsDataStore.data.map { it[hlsUrlOverrideKey] ?: "" }

    /** Whether FCM anomaly alerts are wanted (drives topic subscribe/unsubscribe). */
    val notificationsEnabled: Flow<Boolean> =
        context.settingsDataStore.data.map { it[notificationsEnabledKey] ?: true }

    /** Threshold used by the anomaly gauge (reconstruction-error scale). */
    val threshold: Flow<Float> =
        context.settingsDataStore.data.map { it[thresholdKey] ?: DEFAULT_THRESHOLD }

    suspend fun setRtspUrlOverride(url: String) {
        context.settingsDataStore.edit { it[rtspUrlOverrideKey] = url.trim() }
    }

    suspend fun setHlsUrlOverride(url: String) {
        context.settingsDataStore.edit { it[hlsUrlOverrideKey] = url.trim() }
    }

    suspend fun setNotificationsEnabled(enabled: Boolean) {
        context.settingsDataStore.edit { it[notificationsEnabledKey] = enabled }
    }

    suspend fun setThreshold(value: Float) {
        context.settingsDataStore.edit {
            it[thresholdKey] = value.coerceIn(THRESHOLD_MIN, THRESHOLD_MAX)
        }
    }
}
