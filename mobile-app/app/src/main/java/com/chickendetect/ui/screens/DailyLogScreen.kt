package com.chickendetect.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ChevronLeft
import androidx.compose.material.icons.filled.ChevronRight
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Event
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import coil.compose.AsyncImage
import com.chickendetect.ui.components.IncidentCard
import com.chickendetect.ui.theme.AnomalyCritical
import com.chickendetect.ui.theme.AnomalyWarning
import com.chickendetect.viewmodel.DailyLogViewModel

@Composable
fun DailyLogScreen(
    viewModel: DailyLogViewModel,
    modifier: Modifier = Modifier
) {
    val selectedDate by viewModel.selectedDate.collectAsState()
    val dailyLog by viewModel.dailyLog.collectAsState()
    val selectedIncident by viewModel.selectedIncident.collectAsState()

    // Incident Snapshot Modal Dialog
    if (selectedIncident != null) {
        val incident = selectedIncident!!
        Dialog(onDismissRequest = { viewModel.selectIncident(null) }) {
            Card(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(16.dp),
                shape = RoundedCornerShape(16.dp)
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Incident #${incident.incident_id}",
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        IconButton(onClick = { viewModel.selectIncident(null) }) {
                            Icon(Icons.Default.Close, contentDescription = "Close")
                        }
                    }

                    Spacer(modifier = Modifier.height(8.dp))

                    if (incident.snapshot_url.isNotBlank()) {
                        AsyncImage(
                            model = incident.snapshot_url,
                            contentDescription = "Incident Snapshot",
                            contentScale = ContentScale.Crop,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(200.dp)
                                .clip(RoundedCornerShape(8.dp))
                        )
                    } else {
                        Box(
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(140.dp)
                                .clip(RoundedCornerShape(8.dp))
                                .background(Color.DarkGray),
                            contentAlignment = Alignment.Center
                        ) {
                            Text("No Image Snapshot Available", color = Color.LightGray)
                        }
                    }

                    Spacer(modifier = Modifier.height(12.dp))

                    Text("Time: ${incident.time_str}", style = MaterialTheme.typography.bodyMedium)
                    Text("Track ID: ${incident.track_id}", style = MaterialTheme.typography.bodyMedium)
                    Text("Primary Cue: ${incident.primary_cue}", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                    Text("Duration: ${incident.duration_sec} seconds", style = MaterialTheme.typography.bodyMedium)
                    Text("Anomaly Score: ${String.format(java.util.Locale.US, "%.4f", incident.anomaly_score)}", style = MaterialTheme.typography.bodyMedium)
                }
            }
        }
    }

    LazyColumn(
        modifier = modifier
            .fillMaxSize()
            .padding(horizontal = 16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Demo mode banner: Firebase unreachable, log shown is simulated.
        if (viewModel.isDemoMode) {
            item {
                Spacer(modifier = Modifier.height(8.dp))
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    colors = CardDefaults.cardColors(containerColor = AnomalyWarning.copy(alpha = 0.18f))
                ) {
                    Row(
                        modifier = Modifier.padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Icon(
                            imageVector = Icons.Default.Warning,
                            contentDescription = null,
                            tint = AnomalyWarning,
                            modifier = Modifier.size(20.dp)
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "MODE DEMO — log ini data simulasi, bukan data kandang nyata.",
                            style = MaterialTheme.typography.bodySmall,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }
        }

        // Date Navigation Bar
        item {
            Spacer(modifier = Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                IconButton(onClick = { viewModel.shiftDate(-1) }) {
                    Icon(Icons.Default.ChevronLeft, contentDescription = "Previous Day")
                }

                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        imageVector = Icons.Default.Event,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(20.dp)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = selectedDate,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                }

                IconButton(onClick = { viewModel.shiftDate(1) }) {
                    Icon(Icons.Default.ChevronRight, contentDescription = "Next Day")
                }
            }
        }

        // Daily Summary KPI Cards
        item {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                SummaryCard(
                    modifier = Modifier.weight(1f),
                    title = "Total Anomalies",
                    value = "${dailyLog.summary.total_anomalies}",
                    accentColor = if (dailyLog.summary.total_anomalies > 0) AnomalyCritical else Color.Gray
                )
                SummaryCard(
                    modifier = Modifier.weight(1f),
                    title = "Peak Anomaly",
                    value = String.format(java.util.Locale.US, "%.3f", dailyLog.summary.peak_anomaly_score),
                    subtitle = dailyLog.summary.peak_time,
                    accentColor = AnomalyWarning
                )
                SummaryCard(
                    modifier = Modifier.weight(1f),
                    title = "Avg Flock Size",
                    value = "${dailyLog.summary.avg_flock_count}",
                    accentColor = MaterialTheme.colorScheme.primary
                )
            }
        }

        // Daily Behavior Hours Breakdown Card
        item {
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text(
                        text = "Daily Behavior Distribution (Hours)",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "Feeding/Drinking: ${String.format(java.util.Locale.US, "%.1f", dailyLog.summary.behavior_breakdown.ingestive_hours)} hrs",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            text = "Active: ${String.format(java.util.Locale.US, "%.1f", dailyLog.summary.behavior_breakdown.active_hours)} hrs",
                            style = MaterialTheme.typography.bodySmall
                        )
                        Text(
                            text = "Resting: ${String.format(java.util.Locale.US, "%.1f", dailyLog.summary.behavior_breakdown.resting_hours)} hrs",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }

        // Incident Timeline Header
        item {
            Text(
                text = "Incident Log (${dailyLog.incidents.size} events)",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
        }

        // List of Incidents for the Day
        if (dailyLog.incidents.isEmpty()) {
            item {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 32.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = "No anomaly incidents logged for this date.",
                        color = Color.Gray,
                        style = MaterialTheme.typography.bodyMedium
                    )
                }
            }
        } else {
            items(dailyLog.incidents) { incident ->
                IncidentCard(
                    incident = incident,
                    onClick = { viewModel.selectIncident(incident) }
                )
            }
        }

        item {
            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun SummaryCard(
    title: String,
    value: String,
    subtitle: String? = null,
    accentColor: Color,
    modifier: Modifier = Modifier
) {
    Card(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            horizontalAlignment = Alignment.Start
        ) {
            Text(text = title, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = value,
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold,
                color = accentColor
            )
            if (subtitle != null) {
                Text(text = subtitle, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
            }
        }
    }
}
