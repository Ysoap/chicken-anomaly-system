package com.chickendetect.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.chickendetect.data.firebase.FirebaseRepository
import com.chickendetect.data.model.AnomalyIncident
import com.chickendetect.data.model.DailyLog
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.*

class DailyLogViewModel(
    private val repository: FirebaseRepository = FirebaseRepository()
) : ViewModel() {

    /** True when Firebase is unreachable and the log shown is SIMULATED demo data. */
    val isDemoMode: Boolean = repository.isDemoMode

    private val _selectedDate = MutableStateFlow(FirebaseRepository.getTodayString())
    val selectedDate: StateFlow<String> = _selectedDate.asStateFlow()

    private val _dailyLog = MutableStateFlow(DailyLog())
    val dailyLog: StateFlow<DailyLog> = _dailyLog.asStateFlow()

    private val _selectedIncident = MutableStateFlow<AnomalyIncident?>(null)
    val selectedIncident: StateFlow<AnomalyIncident?> = _selectedIncident.asStateFlow()

    private var logSubscriptionJob: Job? = null

    init {
        loadLogForDate(_selectedDate.value)
    }

    fun selectDate(dateStr: String) {
        if (_selectedDate.value != dateStr) {
            _selectedDate.value = dateStr
            loadLogForDate(dateStr)
        }
    }

    fun selectIncident(incident: AnomalyIncident?) {
        _selectedIncident.value = incident
    }

    fun shiftDate(days: Int) {
        val sdf = SimpleDateFormat("yyyy-MM-dd", Locale.US)
        try {
            val date = sdf.parse(_selectedDate.value) ?: Date()
            val calendar = Calendar.getInstance().apply {
                time = date
                add(Calendar.DAY_OF_YEAR, days)
            }
            val newDateStr = sdf.format(calendar.time)
            selectDate(newDateStr)
        } catch (_: Exception) {}
    }

    private fun loadLogForDate(dateStr: String) {
        logSubscriptionJob?.cancel()
        logSubscriptionJob = viewModelScope.launch {
            repository.observeDailyLog(dateStr).collect { log ->
                _dailyLog.value = log
            }
        }
    }
}
