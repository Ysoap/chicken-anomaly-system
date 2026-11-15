package com.chickendetect.data.model

data class StreamInfo(
    val is_online: Boolean = false,
    val camera_id: String = "cam_01",
    val camera_name: String = "Barn 1 - Feeder Line",
    val rtsp_url: String = "",
    val hls_url: String = "",
    val snapshot_url: String = "",
    val updated_at: Long = 0L
)
