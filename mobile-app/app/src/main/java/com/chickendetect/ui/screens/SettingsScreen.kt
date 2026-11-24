package com.chickendetect.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Notifications
import androidx.compose.material.icons.filled.Tune
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.chickendetect.data.settings.SettingsRepository
import com.chickendetect.viewmodel.SettingsViewModel

/**
 * Settings, persisted with DataStore ([SettingsRepository]).
 *
 * Stream URLs: /stream/info (Firebase) is the source of truth. The fields
 * below are MANUAL OVERRIDES only — leave them blank to follow /stream/info.
 * The threshold slider uses the backend's reconstruction-error scale
 * (0.5–5.0, default 2.268); it sets the threshold shown by the anomaly
 * gauge. The flock status (NORMAL / WARNING / CRITICAL) is still computed
 * by the backend.
 *
 * The Circadian / Night Mode toggle was removed: no night-mode logic exists
 * in the backend or the app, so the toggle did nothing.
 */
@Composable
fun SettingsScreen(
    modifier: Modifier = Modifier,
    viewModel: SettingsViewModel = viewModel()
) {
    val rtspUrlOverride by viewModel.rtspUrlOverride.collectAsState()
    val hlsUrlOverride by viewModel.hlsUrlOverride.collectAsState()
    val effectiveRtspUrl by viewModel.effectiveRtspUrl.collectAsState()
    val effectiveHlsUrl by viewModel.effectiveHlsUrl.collectAsState()
    val notificationsEnabled by viewModel.notificationsEnabled.collectAsState()
    val sensitivity by viewModel.threshold.collectAsState()

    // Text fields keep local state while typing; persisted on every change.
    // The stored value is copied in once it arrives from DataStore (the flow
    // starts empty before the first read); after the user edits a field, the
    // flow no longer overwrites what they typed.
    var rtspText by remember { mutableStateOf("") }
    var rtspEdited by remember { mutableStateOf(false) }
    var hlsText by remember { mutableStateOf("") }
    var hlsEdited by remember { mutableStateOf(false) }
    LaunchedEffect(rtspUrlOverride) {
        if (!rtspEdited) rtspText = rtspUrlOverride
    }
    LaunchedEffect(hlsUrlOverride) {
        if (!hlsEdited) hlsText = hlsUrlOverride
    }

    val scrollState = rememberScrollState()

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = "System & Alert Settings",
            style = MaterialTheme.typography.headlineSmall,
            fontWeight = FontWeight.Bold
        )

        // Live Camera Feed Settings
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Videocam, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(text = "Camera & Video Streaming", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                }

                Spacer(modifier = Modifier.height(12.dp))

                OutlinedTextField(
                    value = rtspText,
                    onValueChange = {
                        rtspText = it
                        rtspEdited = true
                        viewModel.setRtspUrlOverride(it)
                    },
                    label = { Text("RTSP Stream URL (override)") },
                    supportingText = {
                        Text("Aktif: ${effectiveRtspUrl.ifBlank { "(belum ada URL)" }}")
                    },
                    modifier = Modifier.fillMaxWidth(),
                    singleLine = true
                )

                Spacer(modifier = Modifier.height(8.dp))

                OutlinedTextField(
                    value = hlsText,
                    onValueChange = {
                        hlsText = it
                        hlsEdited = true
                        viewModel.setHlsUrlOverride(it)
                    },
                    label = { Text("HLS Stream URL (override)") },
                    supportingText = {
                        Text("Aktif: ${effectiveHlsUrl.ifBlank { "(belum ada URL)" }}")
                    },
                    modifier = Modifier.fillMaxWidth(),
                    singleLine = true
                )

                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = "Kosongkan untuk memakai URL dari /stream/info (ditulis backend). Isi hanya kalau mau pakai URL lain secara manual.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        // Anomaly Detection Threshold
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Tune, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(text = "Detection Sensitivity", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                }

                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = "Threshold: ${String.format(java.util.Locale.US, "%.3f", sensitivity)}",
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.SemiBold
                )

                Slider(
                    value = sensitivity,
                    onValueChange = { viewModel.setThreshold(it) },
                    valueRange = SettingsRepository.THRESHOLD_MIN..SettingsRepository.THRESHOLD_MAX
                )

                Text(
                    text = "Higher values reduce false alarms; lower values detect subtle anomalies sooner.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )

                Spacer(modifier = Modifier.height(4.dp))

                Text(
                    text = "Skala reconstruction error LSTM-AE (backend: 2.268). Slider ini mengatur ambang gauge di layar Live Monitor; status kandang (NORMAL / WARNING / CRITICAL) tetap dihitung backend.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }

        // Notifications
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Column(modifier = Modifier.padding(16.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Default.Notifications, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(text = "Alerts", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                }

                Spacer(modifier = Modifier.height(12.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(text = "Push Notifications (FCM)", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                        Text(text = "Receive alerts on critical flock anomaly events", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    Switch(
                        checked = notificationsEnabled,
                        onCheckedChange = { viewModel.setNotificationsEnabled(it) }
                    )
                }
            }
        }
    }
}
