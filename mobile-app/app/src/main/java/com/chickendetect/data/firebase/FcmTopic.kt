package com.chickendetect.data.firebase

import android.util.Log
import com.google.firebase.messaging.FirebaseMessaging

/**
 * Subscribes / unsubscribes the device to the FCM topic the backend sends
 * anomaly alerts to (backend/api/main.py: DEFAULT_ALERT_TOPIC = "anomalies").
 *
 * Called once at app start (MainActivity, respecting the persisted
 * notifications setting) and whenever the user flips the notifications
 * toggle in Settings. Topic subscriptions are per-device; FCM keeps them
 * across token refreshes, so no re-subscribe is needed in onNewToken.
 */
object FcmTopic {

    const val TOPIC = "anomalies"

    private const val TAG = "FcmTopic"

    fun setSubscribed(enabled: Boolean) {
        val messaging = try {
            FirebaseMessaging.getInstance()
        } catch (e: Exception) {
            Log.w(TAG, "FirebaseMessaging unavailable, cannot change topic subscription: ${e.message}")
            return
        }
        val task = if (enabled) {
            messaging.subscribeToTopic(TOPIC)
        } else {
            messaging.unsubscribeFromTopic(TOPIC)
        }
        task.addOnCompleteListener { result ->
            if (result.isSuccessful) {
                Log.i(TAG, "FCM topic '$TOPIC' ${if (enabled) "subscribed" else "unsubscribed"}")
            } else {
                Log.w(TAG, "FCM topic '$TOPIC' ${if (enabled) "subscribe" else "unsubscribe"} failed", result.exception)
            }
        }
    }
}
