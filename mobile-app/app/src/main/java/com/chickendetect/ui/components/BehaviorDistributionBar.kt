package com.chickendetect.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.chickendetect.ui.theme.BehaviorActive
import com.chickendetect.ui.theme.BehaviorIngestive
import com.chickendetect.ui.theme.BehaviorResting

@Composable
fun BehaviorDistributionBar(
    ingestivePct: Double,
    activePct: Double,
    restingPct: Double,
    modifier: Modifier = Modifier
) {
    val total = (ingestivePct + activePct + restingPct).coerceAtLeast(1.0)
    val ingWeight = (ingestivePct / total).toFloat().coerceAtLeast(0.01f)
    val actWeight = (activePct / total).toFloat().coerceAtLeast(0.01f)
    val rstWeight = (restingPct / total).toFloat().coerceAtLeast(0.01f)

    Column(modifier = modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text(
                text = "Flock Activity Distribution",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold
            )
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Stacked Progress Bar
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(14.dp)
                .clip(RoundedCornerShape(7.dp))
        ) {
            Box(
                modifier = Modifier
                    .weight(ingWeight)
                    .fillMaxHeight()
                    .background(BehaviorIngestive)
            )
            Box(
                modifier = Modifier
                    .weight(actWeight)
                    .fillMaxHeight()
                    .background(BehaviorActive)
            )
            Box(
                modifier = Modifier
                    .weight(rstWeight)
                    .fillMaxHeight()
                    .background(BehaviorResting)
            )
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Legends
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            LegendItem(
                color = BehaviorIngestive,
                label = "Ingestive",
                pct = ingestivePct
            )
            LegendItem(
                color = BehaviorActive,
                label = "Active",
                pct = activePct
            )
            LegendItem(
                color = BehaviorResting,
                label = "Resting",
                pct = restingPct
            )
        }
    }
}

@Composable
private fun LegendItem(color: Color, label: String, pct: Double) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            modifier = Modifier
                .size(10.dp)
                .clip(RoundedCornerShape(3.dp))
                .background(color)
        )
        Spacer(modifier = Modifier.width(4.dp))
        Text(
            text = "$label ${String.format(java.util.Locale.US, "%.1f", pct)}%",
            style = MaterialTheme.typography.labelSmall
        )
    }
}
