package com.chickendetect.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.chickendetect.data.firebase.FirebaseRepository
import com.chickendetect.data.model.FlockStatus
import com.chickendetect.data.model.StreamInfo
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class MonitoringViewModel(
    private val repository: FirebaseRepository = FirebaseRepository()
) : ViewModel() {

    private val _flockStatus = MutableStateFlow(FlockStatus())
    val flockStatus: StateFlow<FlockStatus> = _flockStatus.asStateFlow()

    private val _streamInfo = MutableStateFlow(StreamInfo())
    val streamInfo: StateFlow<StreamInfo> = _streamInfo.asStateFlow()

    private val _isLiveStreamActive = MutableStateFlow(true)
    val isLiveStreamActive: StateFlow<Boolean> = _isLiveStreamActive.asStateFlow()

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
