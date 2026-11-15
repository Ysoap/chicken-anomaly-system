package com.chickendetect.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val DarkColorScheme = darkColorScheme(
    primary = BarnGreenLight,
    onPrimary = Color.White,
    primaryContainer = BarnGreenDark,
    secondary = BehaviorActive,
    background = DarkBackground,
    surface = DarkSurface,
    surfaceVariant = CardBackground,
    onBackground = Color(0xFFEEEEEE),
    onSurface = Color(0xFFEEEEEE)
)

private val LightColorScheme = lightColorScheme(
    primary = BarnGreen,
    onPrimary = Color.White,
    primaryContainer = Color(0xFFE8F5E9),
    secondary = BehaviorActive,
    background = Color(0xFFF8F9FA),
    surface = Color.White,
    surfaceVariant = Color(0xFFF1F3F4),
    onBackground = Color(0xFF202124),
    onSurface = Color(0xFF202124)
)

@Composable
fun ChickenDetectTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit
) {
    val colorScheme = if (darkTheme) DarkColorScheme else LightColorScheme

    MaterialTheme(
        colorScheme = colorScheme,
        content = content
    )
}
