package com.chickendetect.ui.components

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.chickendetect.ui.theme.AnomalyCritical
import com.chickendetect.ui.theme.AnomalyNormal
import com.chickendetect.ui.theme.AnomalyWarning

@Composable
fun AnomalyGauge(
    score: Double,
    threshold: Double,
    modifier: Modifier = Modifier
) {
    // Normalised progress between 0 and 1 (with 2x threshold as top gauge limit)
    val maxScale = (threshold * 2.5).coerceAtLeast(0.04)
    val targetProgress = (score / maxScale).toFloat().coerceIn(0f, 1f)
    val animatedProgress by animateFloatAsState(targetValue = targetProgress, label = "gauge")

    val gaugeColor = when {
        score >= threshold -> AnomalyCritical
        score >= threshold * 0.75 -> AnomalyWarning
        else -> AnomalyNormal
    }

    Box(
        modifier = modifier.size(130.dp),
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val strokeWidth = 12.dp.toPx()
            val diameter = size.minDimension - strokeWidth
            val arcSize = Size(diameter, diameter)
            val topLeft = Offset(strokeWidth / 2, strokeWidth / 2)

            // Background Track (240 degree arc)
            drawArc(
                color = Color.LightGray.copy(alpha = 0.25f),
                startAngle = 150f,
                sweepAngle = 240f,
                useCenter = false,
                topLeft = topLeft,
                size = arcSize,
                style = Stroke(width = strokeWidth, cap = StrokeCap.Round)
            )

            // Value Arc
            drawArc(
                color = gaugeColor,
                startAngle = 150f,
                sweepAngle = 240f * animatedProgress,
                useCenter = false,
                topLeft = topLeft,
                size = arcSize,
                style = Stroke(width = strokeWidth, cap = StrokeCap.Round)
            )
        }

        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(
                text = String.format(java.util.Locale.US, "%.4f", score),
                style = MaterialTheme.typography.titleMedium.copy(
                    fontWeight = FontWeight.Bold,
                    fontSize = 18.sp
                ),
                color = gaugeColor
            )
            Text(
                text = "Threshold ${String.format(java.util.Locale.US, "%.3f", threshold)}",
                style = MaterialTheme.typography.labelSmall,
                color = Color.Gray
            )
        }
    }
}
