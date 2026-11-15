package com.chickendetect.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.chickendetect.data.firebase.FirebaseRepository
import com.chickendetect.data.model.AllStagesStatus
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class StageDiagnosticsViewModel(
    private val repository: FirebaseRepository = FirebaseRepository()
) : ViewModel() {

    private val _stagesStatus = MutableStateFlow(AllStagesStatus())
    val stagesStatus: StateFlow<AllStagesStatus> = _stagesStatus.asStateFlow()

    init {
        listenToStages()
    }

    private fun listenToStages() {
        viewModelScope.launch {
            repository.observeStagesStatus().collect { status ->
                _stagesStatus.value = status
            }
        }
    }
}
