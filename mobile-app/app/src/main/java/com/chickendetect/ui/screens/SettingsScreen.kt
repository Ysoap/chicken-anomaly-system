package com.chickendetect.ui.screens

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Notifications
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.chickendetect.viewmodel.SettingsViewModel

/**
 * Settings, persisted with DataStore ([SettingsRepository]).
 *
 * Stream URLs: /stream/info (Firebase) is the source of truth. The fields
 * below are MANUAL OVERRIDES only — leave them blank to follow /stream/info.
 *
 * TKT-012 (keputusan dosen 1 Des 2026): slider threshold disembunyikan —
 * aplikasi Stage 2 saja. Logika threshold (SettingsRepository +
 * SettingsViewModel) tidak dihapus, hanya UI-nya yang tidak tampil.
 * The flock status (NORMAL / WARNING / CRITICAL) is still computed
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

        // TKT-012 (keputusan dosen 1 Des 2026): kartu slider threshold
        // ("Detection Sensitivity") disembunyikan — aplikasi Stage 2 saja.
        // Logika threshold tidak dihapus, hanya UI-nya yang tidak tampil.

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
