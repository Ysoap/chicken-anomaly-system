package com.chickendetect.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CalendarMonth
import androidx.compose.material.icons.filled.Analytics
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavGraph.Companion.findStartDestination
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.chickendetect.data.firebase.FcmTopic
import com.chickendetect.data.settings.SettingsRepository
import com.chickendetect.ui.screens.DailyLogScreen
import com.chickendetect.ui.screens.LiveMonitorScreen
import com.chickendetect.ui.screens.SettingsScreen
import com.chickendetect.ui.screens.StageDiagnosticsScreen
import com.chickendetect.ui.theme.ChickenDetectTheme
import com.chickendetect.viewmodel.DailyLogViewModel
import com.chickendetect.viewmodel.MonitoringViewModel
import com.chickendetect.viewmodel.StageDiagnosticsViewModel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

sealed class Screen(val route: String, val title: String, val icon: ImageVector) {
    object Monitor : Screen("monitor", "Live Monitor", Icons.Default.Videocam)
    object Logs : Screen("logs", "Daily Logs", Icons.Default.CalendarMonth)
    object Stages : Screen("stages", "Stage Status", Icons.Default.Analytics)
    object Settings : Screen("settings", "Settings", Icons.Default.Settings)
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // Subscribe to the backend's anomaly-alert topic ("anomalies") when the
        // user wants push notifications (persisted setting, default on). The
        // Settings toggle can unsubscribe again at any time.
        lifecycleScope.launch {
            val notificationsEnabled =
                SettingsRepository(applicationContext).notificationsEnabled.first()
            FcmTopic.setSubscribed(notificationsEnabled)
        }

        setContent {
            ChickenDetectTheme {
                MainAppScaffold()
            }
        }
    }
}

@Composable
fun MainAppScaffold() {
    val navController = rememberNavController()
    val navBackStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = navBackStackEntry?.destination?.route

    val monitoringViewModel: MonitoringViewModel = viewModel()
    val dailyLogViewModel: DailyLogViewModel = viewModel()
    val stageDiagnosticsViewModel: StageDiagnosticsViewModel = viewModel()

    val screens = listOf(
        Screen.Monitor,
        Screen.Logs,
        Screen.Stages,
        Screen.Settings
    )

    Scaffold(
        modifier = Modifier.fillMaxSize(),
        bottomBar = {
            NavigationBar {
                screens.forEach { screen ->
                    NavigationBarItem(
                        icon = { Icon(screen.icon, contentDescription = screen.title) },
                        label = { Text(screen.title) },
                        selected = currentRoute == screen.route,
                        onClick = {
                            if (currentRoute != screen.route) {
                                navController.navigate(screen.route) {
                                    popUpTo(navController.graph.findStartDestination().id) {
                                        saveState = true
                                    }
                                    launchSingleTop = true
                                    restoreState = true
                                }
                            }
                        }
                    )
                }
            }
        }
    ) { innerPadding ->
        NavHost(
            navController = navController,
            startDestination = Screen.Monitor.route,
            modifier = Modifier.padding(innerPadding)
        ) {
            composable(Screen.Monitor.route) {
                LiveMonitorScreen(
                    viewModel = monitoringViewModel,
                    onNavigateToStages = {
                        navController.navigate(Screen.Stages.route)
                    }
                )
            }
            composable(Screen.Logs.route) {
                DailyLogScreen(viewModel = dailyLogViewModel)
            }
            composable(Screen.Stages.route) {
                StageDiagnosticsScreen(viewModel = stageDiagnosticsViewModel)
            }
            composable(Screen.Settings.route) {
                SettingsScreen()
            }
        }
    }
}
