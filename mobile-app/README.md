# 📱 Chicken Farm Monitoring App (Android)

Native Android application for real-time chicken flock monitoring, daily anomaly logging, live video streaming, and 3-stage computer vision pipeline diagnostics.

Built with **Kotlin**, **Jetpack Compose (Material 3)**, **AndroidX Media3 (ExoPlayer)**, and **Firebase Realtime Database / Cloud Messaging**.

---

## 🌟 Features

### 1. 📺 Live Flock Monitor (`LiveMonitorScreen`)
- **Live Video Stream**: Native RTSP (`rtsp://...`) and HLS (`.m3u8`) video playback powered by AndroidX Media3 ExoPlayer.
- **Snapshot Fallback**: If the live video feed is temporarily offline or low bandwidth, it automatically falls back to periodic CCTV snapshot frames.
- **Flock Anomaly Gauge**: Dynamic animated gauge measuring current LSTM reconstruction error against the adaptive 3-sigma / 99th-percentile anomaly threshold.
- **Behavior Distribution Bar**: Live stacked breakdown of flock activity (Ingestive / Active / Resting) computed from Stage 2 VideoMAE.
- **Flock Telemetry**: Real-time detected bird count and active tracked IDs.

### 2. 📅 Daily Logs & Incident Timeline (`DailyLogScreen`)
- **Calendar & Date Navigation**: Browse flock health metrics for today, yesterday, or any past date.
- **Daily KPI Cards**:
  - Total anomaly incidents.
  - Peak anomaly score and exact timestamp.
  - Average flock count.
  - Flock behavior breakdown in hours (Feeding/Drinking hours, Active hours, Resting hours).
- **Incident History Feed**: Chronological list of flagged anomalies with track ID, duration, and primary cue (*e.g., Prolonged Stillness / Lethargy*).
- **Snapshot Modal**: Tap any incident card to view a high-resolution snapshot capture of the bird.

### 3. 🔬 Stage Pipeline Diagnostics (`StageDiagnosticsScreen`)
- **Stage 1 (RT-DETRv2-S + ByteTrack)**: Real-time inference FPS, latency (ms), active track count, and frame resolution.
- **Stage 2 (VideoMAE-Small)**: Clip classification throughput, 16-frame window status, and action class distribution.
- **Stage 3 (LSTM Autoencoder)**: Scoring cadence (1s), reconstruction MSE loss, threshold status, and 12-feature health metrics.

### 4. ⚙️ Settings & Alert Controls (`SettingsScreen`)
- Custom RTSP and HLS stream URL inputs (manual override; blank = follow `/stream/info` from Firebase).
- Anomaly sensitivity threshold slider ($0.5$ to $5.0$, default $2.268$) in the backend's LSTM-AE reconstruction-error scale. The slider sets the threshold shown by the Live Monitor gauge; the flock status (NORMAL / WARNING / CRITICAL) is still computed by the backend.
- Push notification toggle for FCM alerts (subscribes/unsubscribes the `anomalies` topic).
- All settings are persisted with Jetpack DataStore and restored when the app reopens.
- **Demo mode:** when Firebase is unreachable the app shows simulated data, rescaled to the backend scale (threshold 2.268), with a "MODE DEMO" banner on the Live Monitor and Daily Logs screens.

---

## 🏗️ Architecture (MVVM + Jetpack Compose)

```
mobile-app/app/src/main/java/com/chickendetect/
├── data/
│   ├── model/
│   │   ├── FlockStatus.kt         # Live flock metrics & behavior distribution
│   │   ├── StreamInfo.kt          # Camera stream URLs & online status
│   │   ├── StageInfo.kt           # Stage 1, 2, and 3 telemetry models
│   │   ├── DailyLog.kt            # Daily summary, hourly metrics & logs
│   │   └── AnomalyIncident.kt     # Anomaly incident records & snapshots
│   ├── settings/
│   │   └── SettingsRepository.kt  # DataStore-persisted user settings
│   └── firebase/
│       ├── FirebaseRepository.kt  # Realtime Database Flow observers with offline support
│       ├── FcmTopic.kt            # Subscribe/unsubscribe the FCM "anomalies" topic
│       └── ChickenFCMService.kt   # FCM push notification receiver
│
├── viewmodel/
│   ├── MonitoringViewModel.kt     # Live monitor state & stream controls
│   ├── DailyLogViewModel.kt       # Date picker, daily metrics & incident selection
│   ├── SettingsViewModel.kt       # Settings state backed by DataStore
│   └── StageDiagnosticsViewModel.kt # Real-time telemetry for all 3 pipeline stages
│
└── ui/
    ├── MainActivity.kt            # Main entry point with Bottom Navigation Bar
    ├── theme/
    │   ├── Color.kt               # Agricultural IoT color scheme (Barn Green, Severity Alerts)
    │   └── Theme.kt               # Material 3 dynamic light/dark theme
    ├── components/
    │   ├── LiveVideoPlayer.kt     # ExoPlayer Media3 RTSP/HLS player + snapshot fallback
    │   ├── AnomalyGauge.kt        # Animated arc gauge for anomaly reconstruction error
    │   ├── BehaviorDistributionBar.kt # Segmented activity indicator (Ingestive, Active, Resting)
    │   └── IncidentCard.kt        # Anomaly event card with snapshot thumbnail
    └── screens/
        ├── LiveMonitorScreen.kt   # Live dashboard
        ├── DailyLogScreen.kt      # Historical logs & incident viewer
        ├── StageDiagnosticsScreen.kt # Technical telemetry inspector
        └── SettingsScreen.kt      # Stream and sensitivity settings
```

---

## 🚀 How to Run the App

### Prerequisites
1. **Android Studio** (Hedgehog 2023.1.1 or newer recommended).
2. **JDK 17**.
3. Android device or emulator running **Android 7.0 (API 24)** or higher.

### Step 1: Add Firebase Configuration
1. Open [Firebase Console](https://console.firebase.google.com/) and navigate to your `chicken-anomaly-detection` project.
2. In Project Settings, add an Android app with Package Name: `com.chickendetect`.
3. Download the `google-services.json` file.
4. Place the file into `mobile-app/app/google-services.json`:
   ```bash
   # Path: chicken-anomaly-system/mobile-app/app/google-services.json
   ```

### Step 2: Open & Run in Android Studio
1. Launch **Android Studio**.
2. Select **Open** and choose the `chicken-anomaly-system/mobile-app` directory.
3. Allow Gradle to sync dependencies.
4. Select your target device/emulator and click **Run** (`Shift + F10`).
