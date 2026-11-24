package com.chickendetect.viewmodel

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.chickendetect.data.firebase.FirebaseRepository
import com.chickendetect.data.settings.SettingsRepository
import com.chickendetect.data.model.FlockStatus
import com.chickendetect.data.model.StreamInfo
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class MonitoringViewModel(application: Application) : AndroidViewModel(application) {

    private val repository: FirebaseRepository = FirebaseRepository()
    private val settings: SettingsRepository = SettingsRepository(application)

    /** True when Firebase is unreachable and the app shows simulated demo data. */
    val isDemoMode: Boolean = repository.isDemoMode

    private val _flockStatus = MutableStateFlow(FlockStatus())
    val flockStatus: StateFlow<FlockStatus> = _flockStatus.asStateFlow()

    private val _streamInfo = MutableStateFlow(StreamInfo())
    val streamInfo: StateFlow<StreamInfo> = _streamInfo.asStateFlow()

    private val _isLiveStreamActive = MutableStateFlow(true)
    val isLiveStreamActive: StateFlow<Boolean> = _isLiveStreamActive.asStateFlow()

    /** Threshold used by the anomaly gauge (persisted setting, backend scale 2.268). */
    val threshold: StateFlow<Float> = settings.threshold
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), SettingsRepository.DEFAULT_THRESHOLD)

    /** Stream URL the player actually uses: manual override if set, else /stream/info. */
    val effectiveStreamUrl: StateFlow<String> = combine(
        settings.hlsUrlOverride,
        settings.rtspUrlOverride,
        _streamInfo
    ) { hlsOverride, rtspOverride, info ->
        val hls = hlsOverride.ifBlank { info.hls_url }
        val rtsp = rtspOverride.ifBlank { info.rtsp_url }
        hls.ifBlank { rtsp }
    }.stateIn(viewModelScope, SharingStarted.WhileSubscribed(5_000), "")

    init {
        listenToFlockStatus()
        listenToStreamInfo()
    }

    private fun listenToFlockStatus() {
        viewModelScope.launch {
            repository.observeCurrentStatus().collect { status ->
                _flockStatus.value = status
            }
        }
    }

    private fun listenToStreamInfo() {
        viewModelScope.launch {
            repository.observeStreamInfo().collect { stream ->
                _streamInfo.value = stream
            }
        }
    }

    fun toggleLiveStream() {
        _isLiveStreamActive.value = !_isLiveStreamActive.value
    }
}
