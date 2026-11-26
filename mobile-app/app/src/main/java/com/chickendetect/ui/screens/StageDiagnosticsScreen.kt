package com.chickendetect.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Error
import androidx.compose.material.icons.filled.Sensors
import androidx.compose.material.icons.filled.Timeline
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.chickendetect.ui.theme.AnomalyNormal
import com.chickendetect.ui.theme.AnomalyWarning
import com.chickendetect.viewmodel.StageDiagnosticsViewModel

@Composable
fun StageDiagnosticsScreen(
    viewModel: StageDiagnosticsViewModel,
    modifier: Modifier = Modifier
) {
    val stagesStatus by viewModel.stagesStatus.collectAsState()
    val scrollState = rememberScrollState()

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        Text(
            text = "Pipeline Stage Diagnostics",
            style = MaterialTheme.typography.headlineSmall,
            fontWeight = FontWeight.Bold
        )

        Text(
            text = "Live telemetry and performance benchmarks for each stage of the computer vision pipeline.",
            style = MaterialTheme.typography.bodySmall,
            color = Color.Gray
        )

        // Stage 1: Detection & Tracking
        StageCard(
            title = "Stage 1: Bird Detection & Tracking",
            icon = Icons.Default.Videocam,
            status = stagesStatus.stage1.status,
            modelName = stagesStatus.stage1.model,
            trackerName = stagesStatus.stage1.tracker,
            details = listOf(
                "FPS" to String.format(java.util.Locale.US, "%.1f FPS", stagesStatus.stage1.fps),
                "Latency" to String.format(java.util.Locale.US, "%.1f ms", stagesStatus.stage1.latency_ms),
                "Active Tracks" to "${stagesStatus.stage1.active_tracks}",
                "Resolution" to "640x640 letterboxed"
            )
        )

        // Stage 2: Micro-Temporal Behavior Classification
        StageCard(
            title = "Stage 2: Behavior Classification",
            icon = Icons.Default.Timeline,
            status = stagesStatus.stage2.status,
            modelName = stagesStatus.stage2.model,
            trackerName = "16-frame Tubelet Window",
            details = listOf(
                "Throughput" to String.format(java.util.Locale.US, "%.1f clips/sec", stagesStatus.stage2.throughput_clips_per_sec),
                "Classified" to "${stagesStatus.stage2.last_classified_count} clips",
                "Classes" to "Ingestive, Active, Resting",
                "Input Dim" to "16x3x224x224"
            )
        )

        // Stage 3: Macro-Temporal Anomaly Detection
        StageCard(
            title = "Stage 3: Unsupervised Anomaly Detection",
            icon = Icons.Default.Sensors,
            status = stagesStatus.stage3.status,
            modelName = stagesStatus.stage3.model,
            trackerName = "32-step LSTM Sequence",
            details = listOf(
                "Cadence" to String.format(java.util.Locale.US, "%.1f s", stagesStatus.stage3.cadence_sec),
                "Loss (MSE)" to String.format(java.util.Locale.US, "%.4f", stagesStatus.stage3.reconstruction_loss),
                "Threshold" to String.format(java.util.Locale.US, "%.4f (P99)", stagesStatus.stage3.threshold),
                "Features" to "12 Spatio-Temporal Metrics"
            )
        )
    }
}

@Composable
private fun StageCard(
    title: String,
    icon: ImageVector,
    status: String,
    modelName: String,
    trackerName: String,
    details: List<Pair<String, String>>
) {
    val statusColor = if (status.equals("HEALTHY", true)) AnomalyNormal else AnomalyWarning

    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(12.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Row judul diberi weight(1f) agar badge status selalu kebagian
                // lebar penuh; tanpa weight, judul panjang mendesak badge sampai
                // "HEALTHY" ter-wrap (Stage 1) atau bertumpuk vertikal (Stage 3).
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(imageVector = icon, contentDescription = null, tint = MaterialTheme.colorScheme.primary)
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(text = title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                }

                // Health status badge
                Row(
                    modifier = Modifier
                        .padding(start = 8.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(statusColor.copy(alpha = 0.15f))
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Icon(
                        imageVector = if (status.equals("HEALTHY", true)) Icons.Default.CheckCircle else Icons.Default.Error,
                        contentDescription = null,
                        tint = statusColor,
                        modifier = Modifier.size(14.dp)
                    )
                    Spacer(modifier = Modifier.width(4.dp))
                    Text(
                        text = status.uppercase(),
                        color = statusColor,
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                        // Badge tidak boleh ter-wrap: satu baris selalu.
                        maxLines = 1,
                        softWrap = false
                    )
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            Text(
                text = "Model: $modelName • $trackerName",
                style = MaterialTheme.typography.bodySmall,
                color = Color.Gray
            )

            Spacer(modifier = Modifier.height(12.dp))

            // Parameter Grid: tiap kolom diberi weight(1f) + jarak antar kolom,
            // supaya nilai tidak saling menempel ("0.4 clips/sec365 clips",
            // "2.2683 (P99)12 Spatio-Temporal Metrics"). SpaceBetween tanpa
            // weight tidak memberi celah saat total lebar melebihi layar.
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                details.forEach { (key, value) ->
                    Column(modifier = Modifier.weight(1f)) {
                        Text(text = key, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
                        Text(text = value, style = MaterialTheme.typography.bodySmall, fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }
    }
}
