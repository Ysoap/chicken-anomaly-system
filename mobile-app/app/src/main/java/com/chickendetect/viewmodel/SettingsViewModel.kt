package com.chickendetect.viewmodel

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.chickendetect.data.firebase.FirebaseRepository
import com.chickendetect.data.firebase.FcmTopic
import com.chickendetect.data.model.StreamInfo
import com.chickendetect.data.settings.SettingsRepository
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

/**
 * Settings screen state, backed by DataStore via [SettingsRepository].
 *
 * Stream URLs: /stream/info (Firebase) is the source of truth; the Settings
 * fields are manual overrides only (blank = follow /stream/info).
 */
class SettingsViewModel(application: Application) : AndroidViewModel(application) {

    private val settings = SettingsRepository(application)
    private val firebaseRepository = FirebaseRepository()

    val rtspUrlOverride: StateFlow<String> = settings.rtspUrlOverride
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), "")

    val hlsUrlOverride: StateFlow<String> = settings.hlsUrlOverride
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), "")

    val notificationsEnabled: StateFlow<Boolean> = settings.notificationsEnabled
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), true)

    val threshold: StateFlow<Float> = settings.threshold
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), SettingsRepository.DEFAULT_THRESHOLD)

    val streamInfo: StateFlow<StreamInfo> = firebaseRepository.observeStreamInfo()
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), StreamInfo())

    /** URL the player actually uses: manual override if set, else /stream/info. */
    val effectiveRtspUrl: StateFlow<String> = combine(rtspUrlOverride, streamInfo) { override, info ->
        override.ifBlank { info.rtsp_url }
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), "")

    /** URL the player actually uses: manual override if set, else /stream/info. */
    val effectiveHlsUrl: StateFlow<String> = combine(hlsUrlOverride, streamInfo) { override, info ->
        override.ifBlank { info.hls_url }
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), "")

    fun setRtspUrlOverride(url: String) {
        viewModelScope.launch { settings.setRtspUrlOverride(url) }
    }

    fun setHlsUrlOverride(url: String) {
        viewModelScope.launch { settings.setHlsUrlOverride(url) }
    }

    fun setNotificationsEnabled(enabled: Boolean) {
        viewModelScope.launch {
            settings.setNotificationsEnabled(enabled)
            FcmTopic.setSubscribed(enabled)
        }
    }

    fun setThreshold(value: Float) {
        viewModelScope.launch { settings.setThreshold(value) }
    }
}
