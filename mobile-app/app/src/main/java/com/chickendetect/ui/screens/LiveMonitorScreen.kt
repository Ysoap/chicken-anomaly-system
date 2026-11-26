package com.chickendetect.ui.screens

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.chickendetect.ui.components.AnomalyGauge
import com.chickendetect.ui.components.BehaviorDistributionBar
import com.chickendetect.ui.components.LiveVideoPlayer
import com.chickendetect.ui.theme.AnomalyCritical
import com.chickendetect.ui.theme.AnomalyNormal
import com.chickendetect.ui.theme.AnomalyWarning
import com.chickendetect.viewmodel.MonitoringViewModel

@Composable
fun LiveMonitorScreen(
    viewModel: MonitoringViewModel,
    onNavigateToStages: () -> Unit,
    modifier: Modifier = Modifier
) {
    val flockStatus by viewModel.flockStatus.collectAsState()
    val streamInfo by viewModel.streamInfo.collectAsState()
    val effectiveStreamUrl by viewModel.effectiveStreamUrl.collectAsState()
    val gaugeThreshold by viewModel.threshold.collectAsState()
    val scrollState = rememberScrollState()

    val statusColor = when (flockStatus.status.uppercase()) {
        "CRITICAL" -> AnomalyCritical
        "WARNING" -> AnomalyWarning
        else -> AnomalyNormal
    }

    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(scrollState)
            .padding(16.dp)
    ) {
        // Top Header
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            // Judul diberi weight agar pill status selalu kebagian lebar (tidak terdesak).
            Column(modifier = Modifier.weight(1f).padding(end = 8.dp)) {
                Text(
                    text = "Live Flock Monitor",
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = streamInfo.camera_name,
                    style = MaterialTheme.typography.bodyMedium,
                    color = Color.Gray
                )
            }

            // Realtime Flock Status Pill
            Row(
                modifier = Modifier
                    .clip(RoundedCornerShape(16.dp))
                    .background(statusColor.copy(alpha = 0.15f))
                    .padding(horizontal = 12.dp, vertical = 6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(
                    imageVector = if (flockStatus.status.equals("NORMAL", true)) Icons.Default.CheckCircle else Icons.Default.Warning,
                    contentDescription = null,
                    tint = statusColor,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = flockStatus.status.uppercase(),
                    color = statusColor,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.Bold
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        // Demo mode banner: Firebase unreachable, numbers on this screen are simulated.
        if (viewModel.isDemoMode) {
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
                        text = "MODE DEMO — Firebase tidak terjangkau. Angka di layar ini data simulasi, bukan data kandang nyata.",
                        style = MaterialTheme.typography.bodySmall,
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }

        // Live Cam Video Player (URL from /stream/info, unless overridden in Settings)
        LiveVideoPlayer(
            streamUrl = effectiveStreamUrl,
            snapshotUrl = streamInfo.snapshot_url,
            isOnline = streamInfo.is_online,
            cameraName = streamInfo.camera_name
        )

        Spacer(modifier = Modifier.height(16.dp))

        // Anomaly Score Gauge & Key Flock Metrics Card
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Row(
                modifier = Modifier
                    .padding(16.dp)
                    .fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Flock Anomaly Index",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(modifier = Modifier.height(6.dp))
                    Text(
                        text = "Unsupervised LSTM reconstruction error computed over temporal flock tracks.",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.Gray
                    )
                    Spacer(modifier = Modifier.height(12.dp))

                    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                        MetricBadge(label = "Flock Count", value = "${flockStatus.flock_count}")
                        MetricBadge(label = "Active Tracks", value = "${flockStatus.active_tracks}")
                    }
                }

                Spacer(modifier = Modifier.width(12.dp))

                AnomalyGauge(
                    score = flockStatus.anomaly_score,
                    // Persisted gauge threshold (backend scale, default 2.268).
                    // The status pill above still comes from the backend's own status.
                    threshold = gaugeThreshold.toDouble()
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        // Micro-temporal Behavior Distribution Bar (Stage 2)
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Box(modifier = Modifier.padding(16.dp)) {
                BehaviorDistributionBar(
                    ingestivePct = flockStatus.behavior_distribution.ingestive_pct,
                    activePct = flockStatus.behavior_distribution.active_pct,
                    restingPct = flockStatus.behavior_distribution.resting_pct
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        // Quick Stage Pipeline Banner
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
            onClick = onNavigateToStages,
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Row(
                modifier = Modifier
                    .padding(16.dp)
                    .fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                // Column diberi weight(1f) agar "Inspect →" kebagian lebar;
                // tanpa weight, kolom ini mengambil seluruh lebar intrinsiknya
                // dan "Inspect →" terjepit sampai ter-render vertikal huruf per huruf.
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "3-Stage CV Pipeline Diagnostics",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold
                    )
                    Text(
                        text = "Stage 1: RT-DETR • Stage 2: VideoMAE • Stage 3: LSTM-AE",
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.Gray,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Text(
                    text = "Inspect →",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.primary,
                    fontWeight = FontWeight.Bold,
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier.padding(start = 8.dp)
                )
            }
        }
    }
}

@Composable
private fun MetricBadge(label: String, value: String) {
    Column {
        Text(text = label, style = MaterialTheme.typography.labelSmall, color = Color.Gray)
        Text(text = value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
    }
}
