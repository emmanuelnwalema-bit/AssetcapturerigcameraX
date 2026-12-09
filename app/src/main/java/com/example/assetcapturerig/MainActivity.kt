package com.example.assetcapturerig

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Base64
import android.util.Log
import android.view.Gravity
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.mlkit.vision.MlKitAnalyzer
import androidx.camera.view.CameraController
import androidx.camera.view.LifecycleCameraController
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.objects.DetectedObject
import com.google.mlkit.vision.objects.ObjectDetection
import com.google.mlkit.vision.objects.ObjectDetector
import com.google.mlkit.vision.objects.defaults.ObjectDetectorOptions
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.*

class MainActivity : AppCompatActivity() {

    private val modalEndpoint = "https://emmanuelnwalema--mobile-6dof-capture-ui.modal.run/upload_plate"
    private val httpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(20, TimeUnit.SECONDS)
        .readTimeout(20, TimeUnit.SECONDS)
        .build()

    private lateinit var rootLayout: FrameLayout
    private lateinit var previewView: PreviewView
    private lateinit var hudOverlay: CaptureHudOverlayView
    private lateinit var snapFlash: View

    private lateinit var targetBadge: TextView
    private lateinit var chkListLeft: TextView
    private lateinit var chkListRight: TextView
    private lateinit var valDist: TextView
    private lateinit var valAlign: TextView
    private lateinit var valScale: TextView
    private lateinit var torchToggleBtn: TextView
    private lateinit var mlToggleBtn: TextView
    private lateinit var resetSessionBtn: TextView

    private lateinit var distIndicator: TextView
    private lateinit var normalIndicator: TextView
    private lateinit var centerIndicator: TextView

    private lateinit var scaleBar: LinearLayout
    private lateinit var scaleReadout: TextView
    private lateinit var btnScaleDown: Button
    private lateinit var btnScaleUp: Button
    private lateinit var forceSnapBtn: Button
    private lateinit var batchUploadBtn: Button
    private lateinit var actionButton: Button

    private lateinit var previewScrollView: HorizontalScrollView
    private lateinit var previewContainer: LinearLayout

    private lateinit var fullPreviewLayout: FrameLayout
    private lateinit var fullImageView: ImageView
    private lateinit var fullPreviewLabel: TextView
    private lateinit var closePreviewBtn: Button

    private val debugLog = StringBuilder("App Initialized (CameraX + ML Kit Object Detection + IMU 5-Shot Rig)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var ioExecutor: ExecutorService

    // =========================================================
    // CAMERAX & BUNDLED ML KIT OBJECT DETECTOR
    // =========================================================
    private var cameraController: LifecycleCameraController? = null
    private var objectDetector: ObjectDetector? = null
    private var isCameraReady = false
    private var isTorchEnabled = false
    private var isMlGatingEnabled = true

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            startCameraPipeline()
        } else {
            Toast.makeText(this, "Camera permission is required for capture", Toast.LENGTH_LONG).show()
            setTextIfChanged(distIndicator, "CAMERA PERMISSION REQUIRED", Color.parseColor("#F85149"))
        }
    }

    // =========================================================
    // HARDWARE IMU SENSORS (GAME ROTATION VECTOR + GYROSCOPE)
    // =========================================================
    private lateinit var sensorManager: SensorManager
    private var orientationSensor: Sensor? = null
    private var gyroSensor: Sensor? = null
    private val rotMatrix = FloatArray(9)

    @Volatile private var hasImuFix = false
    @Volatile private var liveSideHeadingRad = 0f
    @Volatile private var liveTopHeadingRad = 0f
    @Volatile private var livePitchDeg = 0f
    @Volatile private var liveRollDeg = 0f
    @Volatile private var liveDownTiltDeg = 90f
    @Volatile private var liveUpInScreenX = 0f
    @Volatile private var liveUpInScreenY = 1f
    @Volatile private var smoothGyroRadPerSec = 0f

    private var prevHeadingForFallback = 0f
    private var prevPitchForFallback = 0f
    private var prevImuTimestampNs = 0L

    private val imuListener = object : SensorEventListener {
        override fun onSensorChanged(event: SensorEvent) {
            when (event.sensor.type) {
                Sensor.TYPE_GAME_ROTATION_VECTOR, Sensor.TYPE_ROTATION_VECTOR -> {
                    SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)

                    // Rear camera look vector (-Z device) in World ENU = (-R[2], -R[5], -R[8])
                    val lookX = -rotMatrix[2]
                    val lookY = -rotMatrix[5]
                    val lookZ = -rotMatrix[8]

                    // Device top edge (+Y device) in World ENU = (R[1], R[4], R[7])
                    val topX = rotMatrix[1]
                    val topY = rotMatrix[4]

                    // World Up (0,0,1) expressed in device screen coords: (R[6], R[7])
                    val upScreenX = rotMatrix[6]
                    val upScreenY = rotMatrix[7]

                    val pitchDeg = Math.toDegrees(asin(lookZ.coerceIn(-1f, 1f).toDouble())).toFloat()
                    val rollDeg = Math.toDegrees(atan2(upScreenX.toDouble(), upScreenY.toDouble())).toFloat()
                    val downTiltDeg = Math.toDegrees(acos((-lookZ).coerceIn(-1f, 1f).toDouble())).toFloat()

                    val sideHeading = if (hypot(lookX, lookY) >= 0.20f) {
                        atan2(lookX, lookY)
                    } else {
                        atan2(topX, topY)
                    }
                    val topHeading = atan2(topX, topY)

                    // Fallback stillness rate if raw gyroscope sensor is missing
                    if (gyroSensor == null && prevImuTimestampNs > 0L) {
                        val dtSec = ((event.timestamp - prevImuTimestampNs) * 1e-9f).coerceAtLeast(0.005f)
                        val dYaw = abs(normalizeAngleRad(sideHeading - prevHeadingForFallback))
                        val dPitch = Math.toRadians(abs(pitchDeg - prevPitchForFallback).toDouble()).toFloat()
                        val rate = hypot(dYaw, dPitch) / dtSec
                        smoothGyroRadPerSec += 0.22f * (rate - smoothGyroRadPerSec)
                    }
                    prevHeadingForFallback = sideHeading
                    prevPitchForFallback = pitchDeg
                    prevImuTimestampNs = event.timestamp

                    liveSideHeadingRad = sideHeading
                    liveTopHeadingRad = topHeading
                    livePitchDeg = pitchDeg
                    liveRollDeg = rollDeg
                    liveDownTiltDeg = downTiltDeg
                    liveUpInScreenX = upScreenX
                    liveUpInScreenY = upScreenY
                    hasImuFix = true
                }
                Sensor.TYPE_GYROSCOPE -> {
                    val mag = sqrt(
                        event.values[0] * event.values[0] +
                            event.values[1] * event.values[1] +
                            event.values[2] * event.values[2]
                    )
                    smoothGyroRadPerSec += 0.20f * (mag - smoothGyroRadPerSec)
                }
            }
        }

        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    // =========================================================
    // LIVE ML KIT TRACKED OBJECT STATE (SCREEN PIXELS)
    // =========================================================
    private var hasTrackedObject = false
    private val smoothBox = RectF()
    private var lastDetectionMs = 0L
    private var lastTrackingId: Int? = null
    private var targetScaleHeightFrac = 0.48f
    private var hasLockedReferenceScale = false

    // =========================================================
    // CAPTURE SESSION & 3-SECOND ANTI-BLUR COUNTDOWN STATE
    // =========================================================
    private var isSessionLocked = false
    private var frontHeadingRad = 0f
    private var currentStepIdx = 0
    private var isCapturing = false
    private var isBatchUploading = false

    private val captureHoldDurationMs = 3000L
    private var alignStartTime: Long? = null
    private var lastCountdownBeepSec = 0
    private var lastHudCountdownSec = 0
    private var cooldownUntil = 0L
    private var lastHudUpdateMs = 0L
    private var isLoopRunning = false

    private val capturedThumbnails = mutableMapOf<Int, Bitmap>()
    private val previewCardViews = mutableListOf<ImageView>()

    data class SequenceStep(
        val id: String,
        val label: String,
        val targetOrbitDeg: Int,
        val isTopOverhead: Boolean
    )

    private val sequence = listOf(
        SequenceStep("front", "1. FRONT (0° LEVEL)", 0, false),
        SequenceStep("right", "2. RIGHT PROFILE (90°)", 90, false),
        SequenceStep("back", "3. BACK VIEW (180°)", 180, false),
        SequenceStep("left", "4. LEFT PROFILE (270°)", 270, false),
        SequenceStep("top", "5. TOP OVERHEAD (-90°)", 0, true)
    )

    private val uiTickRunnable = object : Runnable {
        override fun run() {
            if (!isLoopRunning) return
            updateRigFrame()
            mainHandler.postDelayed(this, 16L) // 60 FPS HUD & alignment loop
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        ioExecutor = Executors.newSingleThreadExecutor()

        rootLayout = findViewById(R.id.rootLayout)
        previewView = findViewById(R.id.previewView)
        snapFlash = findViewById(R.id.snapFlash)

        targetBadge = findViewById(R.id.targetBadge)
        chkListLeft = findViewById(R.id.chkListLeft)
        chkListRight = findViewById(R.id.chkListRight)
        valDist = findViewById(R.id.valDist)
        valAlign = findViewById(R.id.valAlign)
        valScale = findViewById(R.id.valScale)

        distIndicator = findViewById(R.id.distIndicator)
        normalIndicator = findViewById(R.id.normalIndicator)
        centerIndicator = findViewById(R.id.centerIndicator)

        scaleBar = findViewById(R.id.scaleBar)
        scaleReadout = findViewById(R.id.scaleReadout)
        btnScaleDown = findViewById(R.id.btnScaleDown)
        btnScaleUp = findViewById(R.id.btnScaleUp)
        forceSnapBtn = findViewById(R.id.forceSnapBtn)
        batchUploadBtn = findViewById(R.id.batchUploadBtn)
        actionButton = findViewById(R.id.actionButton)

        previewScrollView = findViewById(R.id.previewScrollView)
        previewContainer = findViewById(R.id.previewContainer)

        fullPreviewLayout = findViewById(R.id.fullPreviewLayout)
        fullImageView = findViewById(R.id.fullImageView)
        fullPreviewLabel = findViewById(R.id.fullPreviewLabel)
        closePreviewBtn = findViewById(R.id.closePreviewBtn)

        // Lift status banner above the center aiming zone
        (distIndicator.parent as? View)?.let { hudBanner ->
            hudBanner.post {
                val liftPx = -resources.displayMetrics.heightPixels * 0.24f
                hudBanner.translationY = liftPx
                hudBanner.alpha = 0.90f
            }
        }

        try {
            toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
        } catch (_: Exception) {}

        // Attach 60 FPS custom HUD overlay directly above PreviewView
        hudOverlay = CaptureHudOverlayView(this)
        rootLayout.addView(hudOverlay, 1)

        setupTelemetryButtons()
        buildThumbnailStrip()
        initSensors()

        actionButton.setOnClickListener {
            if (!isSessionLocked) {
                lockFrontReferenceAndStart()
            }
        }

        forceSnapBtn.setOnClickListener {
            if (!isCapturing && currentStepIdx < sequence.size) {
                triggerHighResCapture()
            }
        }

        batchUploadBtn.setOnClickListener {
            if (!isBatchUploading && capturedThumbnails.isNotEmpty()) {
                startBatchUpload()
            }
        }

        closePreviewBtn.setOnClickListener {
            fullPreviewLayout.visibility = View.GONE
        }

        btnScaleUp.setOnClickListener { adjustCaliperHeight(0.05f) }
        btnScaleDown.setOnClickListener { adjustCaliperHeight(-0.05f) }

        scaleReadout.setOnClickListener {
            if (hasTrackedObject && previewView.height > 0) {
                targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.22f, 0.78f)
                hasLockedReferenceScale = true
                updateCaliperReadout()
                Toast.makeText(
                    this,
                    "Matched caliper height to ${(targetScaleHeightFrac * 100).roundToInt()}% of frame",
                    Toast.LENGTH_SHORT
                ).show()
            } else {
                targetScaleHeightFrac = 0.48f
                updateCaliperReadout()
                Toast.makeText(this, "Caliper height reset to 48%", Toast.LENGTH_SHORT).show()
            }
        }

        scaleReadout.setOnLongClickListener {
            confirmReZeroSession()
            true
        }

        valScale.setOnClickListener { showDebugDialog() }
        targetBadge.setOnClickListener { showDebugDialog() }

        updateChecklistUI()
        updateCaliperReadout()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCameraPipeline()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        orientationSensor?.let {
            sensorManager.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_GAME)
        }
        gyroSensor?.let {
            sensorManager.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_GAME)
        }
        isLoopRunning = true
        mainHandler.post(uiTickRunnable)
    }

    override fun onPause() {
        super.onPause()
        isLoopRunning = false
        mainHandler.removeCallbacks(uiTickRunnable)
        sensorManager.unregisterListener(imuListener)
        if (isTorchEnabled) {
            setTorchEnabled(false, showToast = false)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        isLoopRunning = false
        mainHandler.removeCallbacks(uiTickRunnable)
        try {
            sensorManager.unregisterListener(imuListener)
            if (isTorchEnabled) setTorchEnabled(false, showToast = false)
            objectDetector?.close()
            objectDetector = null
            ioExecutor.shutdownNow()
        } catch (_: Exception) {}
    }

    // =========================================================================
    // SENSOR & CAMERAX + ML KIT PIPELINE INITIALIZATION
    // =========================================================================
    private fun initSensors() {
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        // Prefer drift-free gyro+accel fusion (immune to indoor metal/magnet interference)
        orientationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

        logDebug(
            "✓ IMU Ready | Orient: ${orientationSensor?.name ?: "NONE"} | Gyro: ${gyroSensor?.name ?: "FALLBACK"}"
        )
    }

    private fun startCameraPipeline() {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .build()
        val detector = ObjectDetection.getClient(options)
        objectDetector = detector

        val controller = LifecycleCameraController(this).apply {
            cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA
            setEnabledUseCases(CameraController.IMAGE_CAPTURE or CameraController.IMAGE_ANALYSIS)
            imageCaptureMode = ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY
            imageCaptureFlashMode = ImageCapture.FLASH_MODE_OFF
            isTapToFocusEnabled = true
            isPinchToZoomEnabled = false
        }

        val mainExecutor = ContextCompat.getMainExecutor(this)
        val analyzer = MlKitAnalyzer(
            listOf(detector),
            ImageAnalysis.COORDINATE_SYSTEM_VIEW_REFERENCED,
            mainExecutor
        ) { result ->
            val objects = result?.getValue(detector)
            onMlObjectsDetected(objects)
        }

        controller.setImageAnalysisAnalyzer(mainExecutor, analyzer)
        controller.bindToLifecycle(this)
        previewView.controller = controller
        cameraController = controller
        isCameraReady = true
        logDebug("✓ CameraX + ML Kit Object Detection pipeline active")
    }

    private fun onMlObjectsDetected(objects: List<DetectedObject>?) {
        val now = System.currentTimeMillis()
        val w = previewView.width.toFloat()
        val h = previewView.height.toFloat()
        if (objects.isNullOrEmpty() || w <= 0f || h <= 0f) return

        // Pick the prominent detected foreground object closest to the center crosshair
        val cx = w * 0.5f
        val cy = h * 0.5f
        val best = objects
            .filter { it.boundingBox.width() >= 36 && it.boundingBox.height() >= 36 }
            .minByOrNull { obj ->
                val b = obj.boundingBox
                val dist = hypot(b.exactCenterX() - cx, b.exactCenterY() - cy)
                val area = (b.width().toFloat() * b.height().toFloat()) / (w * h)
                // Prefer prominent central object while ignoring tiny background specks or whole-room boxes
                if (area > 0.90f) dist + w else dist
            } ?: return

        val box = best.boundingBox
        val sameTrack = (best.trackingId != null && best.trackingId == lastTrackingId)
        val alpha = if (!hasTrackedObject || !sameTrack || (now - lastDetectionMs) > 450L) 1.0f else 0.35f

        smoothBox.left += alpha * (box.left - smoothBox.left)
        smoothBox.top += alpha * (box.top - smoothBox.top)
        smoothBox.right += alpha * (box.right - smoothBox.right)
        smoothBox.bottom += alpha * (box.bottom - smoothBox.bottom)

        lastTrackingId = best.trackingId
        lastDetectionMs = now
        hasTrackedObject = true
    }

    // =========================================================================
    // TOP-RIGHT TELEMETRY CONTROLS: FLASH, ML ASSIST TOGGLE, RE-ZERO
    // =========================================================================
    private fun setupTelemetryButtons() {
        val density = resources.displayMetrics.density
        val padH = (9 * density).roundToInt()
        val padV = (5 * density).roundToInt()
        val gapPx = (5 * density).roundToInt()

        torchToggleBtn = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                setTorchEnabled(!isTorchEnabled, showToast = true)
            }
        }

        mlToggleBtn = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                isMlGatingEnabled = !isMlGatingEnabled
                alignStartTime = null
                lastCountdownBeepSec = 0
                updateMlButtonUI()
                Toast.makeText(
                    this@MainActivity,
                    if (isMlGatingEnabled) "ML Framing Assist ON" else "ML Bypassed (IMU Angles Only)",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }

        resetSessionBtn = TextView(this).apply {
            text = "↺ RE-ZERO 0°"
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(Color.parseColor("#58A6FF"))
            setPadding(padH, padV, padH, padV)
            background = GradientDrawable().apply {
                cornerRadius = 8f * density
                setColor(Color.parseColor("#112233"))
                setStroke((1.2f * density).roundToInt(), Color.parseColor("#58A6FF"))
            }
            visibility = View.GONE
            isClickable = true
            isFocusable = true
            setOnClickListener {
                confirmReZeroSession()
            }
        }

        val telemetryBox = valScale.parent as? LinearLayout
        if (telemetryBox != null) {
            fun lp(topPx: Int) = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = topPx }
            telemetryBox.addView(torchToggleBtn, lp((7 * density).roundToInt()))
            telemetryBox.addView(mlToggleBtn, lp(gapPx))
            telemetryBox.addView(resetSessionBtn, lp(gapPx))
        }

        updateTorchButtonUI()
        updateMlButtonUI()
    }

    private fun setTorchEnabled(enable: Boolean, showToast: Boolean) {
        val controller = cameraController
        if (controller == null || !isCameraReady) {
            isTorchEnabled = false
            updateTorchButtonUI()
            if (showToast) Toast.makeText(this, "Camera initializing...", Toast.LENGTH_SHORT).show()
            return
        }

        val hasFlash = controller.cameraInfo?.hasFlashUnit() ?: true
        if (enable && !hasFlash) {
            isTorchEnabled = false
            updateTorchButtonUI()
            if (showToast) Toast.makeText(this, "Flashlight unavailable on this device", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            controller.enableTorch(enable)
            isTorchEnabled = enable
            updateTorchButtonUI()
            logDebug("✓ CameraX Torch ${if (enable) "ON" else "OFF"}")
        } catch (e: Exception) {
            isTorchEnabled = false
            updateTorchButtonUI()
            logDebug("❌ Torch failed: ${e.message}")
        }
    }

    private fun updateTorchButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isTorchEnabled) {
                setColor(Color.parseColor("#3B2E0D"))
                setStroke((1.5f * density).roundToInt(), Color.parseColor("#E3B341"))
            } else {
                setColor(Color.parseColor("#161B22"))
                setStroke((1f * density).roundToInt(), Color.parseColor("#30363D"))
            }
        }
        torchToggleBtn.background = bg
        torchToggleBtn.text = if (isTorchEnabled) "⚡ FLASH: ON" else "FLASH: OFF"
        torchToggleBtn.setTextColor(Color.parseColor(if (isTorchEnabled) "#F2CC60" else "#8B949E"))
    }

    private fun updateMlButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isMlGatingEnabled) {
                setColor(Color.parseColor("#0F2A1A"))
                setStroke((1.3f * density).roundToInt(), Color.parseColor("#3FB950"))
            } else {
                setColor(Color.parseColor("#2B1F0F"))
                setStroke((1.2f * density).roundToInt(), Color.parseColor("#E3B341"))
            }
        }
        mlToggleBtn.background = bg
        mlToggleBtn.text = if (isMlGatingEnabled) "🤖 ML: ON" else "ML: BYPASS"
        mlToggleBtn.setTextColor(Color.parseColor(if (isMlGatingEnabled) "#3FB950" else "#F2CC60"))
    }

    // =========================================================================
    // SESSION LOCK (FRONT 0° REFERENCE) & CALIPER CONTROLS
    // =========================================================================
    private fun lockFrontReferenceAndStart() {
        if (!hasImuFix) {
            Toast.makeText(this, "IMU sensors warming up — hold for a moment", Toast.LENGTH_SHORT).show()
            return
        }

        frontHeadingRad = liveSideHeadingRad
        isSessionLocked = true
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0

        if (hasTrackedObject && previewView.height > 0) {
            targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.22f, 0.78f)
            hasLockedReferenceScale = true
        } else {
            hasLockedReferenceScale = false
        }

        actionButton.visibility = View.GONE
        resetSessionBtn.visibility = View.VISIBLE
        scaleBar.visibility = View.VISIBLE
        previewScrollView.visibility = View.VISIBLE
        forceSnapBtn.visibility = View.VISIBLE
        forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx.coerceAtMost(sequence.lastIndex)].id.uppercase(Locale.US)}]"
        targetBadge.text = if (currentStepIdx < sequence.size) sequence[currentStepIdx].label else "✓ ALL 5 PLATES STORED"

        updateCaliperReadout()
        updateChecklistUI()

        logDebug(
            "✓ Front 0° Locked | Heading: ${Math.toDegrees(frontHeadingRad.toDouble()).roundToInt()}° " +
                "| RefScale: ${(targetScaleHeightFrac * 100).roundToInt()}% (locked=$hasLockedReferenceScale)"
        )
        Toast.makeText(this, "Front 0° locked — hold steady to auto-capture", Toast.LENGTH_SHORT).show()

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 130)
        } catch (_: Exception) {}
    }

    private fun confirmReZeroSession() {
        if (capturedThumbnails.isEmpty()) {
            reZeroSession()
        } else {
            AlertDialog.Builder(this)
                .setTitle("Re-Zero Front 0° Angle?")
                .setMessage("Returns to Front alignment mode so you can re-lock 0° (your captured plates stay saved).")
                .setPositiveButton("Re-Zero") { _, _ -> reZeroSession() }
                .setNegativeButton("Cancel", null)
                .show()
        }
    }

    private fun reZeroSession() {
        isSessionLocked = false
        hasLockedReferenceScale = false
        alignStartTime = null
        lastCountdownBeepSec = 0
        lastHudCountdownSec = 0

        actionButton.visibility = View.VISIBLE
        actionButton.text = "LOCK FRONT (0°) & START"
        actionButton.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#238636"))
        resetSessionBtn.visibility = View.GONE
        scaleBar.visibility = View.GONE
        forceSnapBtn.visibility = View.GONE
        Toast.makeText(this, "Face Front of asset and tap LOCK FRONT (0°)", Toast.LENGTH_SHORT).show()
    }

    private fun adjustCaliperHeight(deltaFrac: Float) {
        targetScaleHeightFrac = (targetScaleHeightFrac + deltaFrac).coerceIn(0.20f, 0.80f)
        hasLockedReferenceScale = true
        alignStartTime = null
        lastCountdownBeepSec = 0
        updateCaliperReadout()
    }

    private fun updateCaliperReadout() {
        val pct = (targetScaleHeightFrac * 100f).roundToInt()
        scaleReadout.text = "CALIPER: $pct% (TAP TO MATCH)"
    }

    private fun updateChecklistUI() {
        val sbL = StringBuilder()
        val sbR = StringBuilder()
        for (i in sequence.indices) {
            val icon = if (capturedThumbnails.containsKey(i)) "🟩" else if (i == currentStepIdx) "▶" else "⬜"
            val line = "$icon ${sequence[i].label.substring(3)}\n"
            if (i < 3) sbL.append(line) else sbR.append(line)
        }
        chkListLeft.text = sbL.toString().trimEnd()
        chkListRight.text = sbR.toString().trimEnd()

        val total = sequence.size
        val count = capturedThumbnails.size
        batchUploadBtn.text = if (count == total) {
            "UPLOAD ALL $total PLATES TO MODAL"
        } else {
            "UPLOAD PLATES TO MODAL ($count/$total)"
        }
        batchUploadBtn.visibility = if (count > 0) View.VISIBLE else View.GONE
    }

    // =========================================================================
    // 60 FPS IMU + ML KIT ALIGNMENT EVALUATION & COUNTDOWN LOOP
    // =========================================================================
    private fun normalizeAngleRad(rad: Float): Float {
        var a = rad
        val twoPi = (2.0 * Math.PI).toFloat()
        val pi = Math.PI.toFloat()
        while (a > pi) a -= twoPi
        while (a < -pi) a += twoPi
        return a
    }

    private fun normalizeAngleDeg(deg: Float): Float {
        var d = deg % 360f
        if (d > 180f) d -= 360f
        if (d < -180f) d += 360f
        return d
    }

    private fun updateRigFrame() {
        val now = System.currentTimeMillis()
        val w = previewView.width.toFloat()
        val h = previewView.height.toFloat()
        if (w <= 0f || h <= 0f) return

        // Expire stale ML detections after 450ms
        if (hasTrackedObject && (now - lastDetectionMs) > 450L) {
            hasTrackedObject = false
        }

        val stepIdx = currentStepIdx.coerceAtMost(sequence.lastIndex)
        val step = sequence[stepIdx]
        val isComplete = isSessionLocked && currentStepIdx >= sequence.size

        // 1. IMU Orientation Errors
        // Stepping right around the object rotates camera look vector CCW -> orbitAngle = frontHeading - currentHeading
        val currentOrbitDeg = if (isSessionLocked) {
            val raw = Math.toDegrees(normalizeAngleRad(frontHeadingRad - liveSideHeadingRad).toDouble()).toFloat()
            ((raw % 360f) + 360f) % 360f
        } else {
            0f
        }

        val yawErrDeg = if (!isSessionLocked) {
            0f
        } else if (step.isTopOverhead) {
            Math.toDegrees(normalizeAngleRad(frontHeadingRad - liveTopHeadingRad).toDouble()).toFloat()
        } else {
            normalizeAngleDeg(currentOrbitDeg - step.targetOrbitDeg.toFloat())
        }

        val isHolding = alignStartTime != null
        val yawTol = if (step.isTopOverhead) (if (isHolding) 16f else 12f) else (if (isHolding) 6.5f else 4.5f)
        val levelTol = if (isHolding) 5.5f else 3.8f
        val topTiltTol = if (isHolding) 6.5f else 4.8f
        val gyroTol = if (isHolding) 0.16f else 0.09f

        val isYawOk = !isSessionLocked || abs(yawErrDeg) <= yawTol
        val isPitchRollOk = if (step.isTopOverhead && isSessionLocked) {
            liveDownTiltDeg <= topTiltTol
        } else {
            abs(livePitchDeg) <= levelTol && abs(liveRollDeg) <= levelTol
        }
        val isStill = smoothGyroRadPerSec <= gyroTol

        // 2. ML Kit Object Framing Checks (Centered, Unclipped, Matched Scale)
        val cx = w * 0.5f
        val cy = h * 0.5f
        var boxUnclipped = false
        var boxCentered = false
        var boxScaleOk = true
        var scaleHint = ""
        var boxState = BoxVisualState.SEARCHING

        if (hasTrackedObject) {
            val marginX = w * 0.025f
            val marginTop = h * 0.09f
            val marginBottom = h * 0.88f
            boxUnclipped = smoothBox.left >= marginX &&
                smoothBox.right <= (w - marginX) &&
                smoothBox.top >= marginTop &&
                smoothBox.bottom <= marginBottom

            val centerTolX = w * (if (isHolding) 0.17f else 0.13f)
            val centerTolY = h * (if (isHolding) 0.21f else 0.17f)
            boxCentered = abs(smoothBox.centerX() - cx) <= centerTolX &&
                abs(smoothBox.centerY() - cy) <= centerTolY

            // Enforce matched vertical framing scale on Shots 2..4 (Right, Back, Left)
            if (isSessionLocked && !step.isTopOverhead && currentStepIdx > 0 && hasLockedReferenceScale) {
                val curHFrac = smoothBox.height() / h
                val ratio = curHFrac / targetScaleHeightFrac.coerceAtLeast(0.15f)
                val lowBound = if (isHolding) 0.72f else 0.78f
                val highBound = if (isHolding) 1.32f else 1.24f
                boxScaleOk = ratio in lowBound..highBound
                if (ratio < lowBound) scaleHint = "STEP CLOSER TO MATCH CALIPERS"
                else if (ratio > highBound) scaleHint = "STEP BACK TO MATCH CALIPERS"
            }

            boxState = when {
                boxUnclipped && boxCentered && boxScaleOk -> BoxVisualState.LOCKED
                else -> BoxVisualState.ADJUST
            }
        }

        val isMlReady = !isMlGatingEnabled || (hasTrackedObject && boxUnclipped && boxCentered && boxScaleOk)
        val isReadyToCapture = isSessionLocked && !isComplete && hasImuFix &&
            isYawOk && isPitchRollOk && isStill && isMlReady

        // 3. 3-Second Anti-Blur Auto-Capture Countdown
        var snapProgress = 0f
        var countdownSec = 0

        if (isReadyToCapture && !isCapturing && now >= cooldownUntil) {
            if (alignStartTime == null) {
                alignStartTime = now
                lastCountdownBeepSec = 4
            }
            val elapsed = now - alignStartTime!!
            if (elapsed >= captureHoldDurationMs) {
                alignStartTime = null
                lastCountdownBeepSec = 0
                snapProgress = 1f
                countdownSec = 0
                triggerHighResCapture()
            } else {
                snapProgress = (elapsed.toFloat() / captureHoldDurationMs).coerceIn(0f, 1f)
                val remainingMs = (captureHoldDurationMs - elapsed).coerceAtLeast(1L)
                countdownSec = ceil(remainingMs / 1000.0).toInt().coerceIn(1, 3)

                if (countdownSec < lastCountdownBeepSec) {
                    lastCountdownBeepSec = countdownSec
                    try {
                        toneGen?.startTone(ToneGenerator.TONE_PROP_BEEP, 35)
                    } catch (_: Exception) {}
                }
            }
        } else {
            if (!isCapturing) {
                alignStartTime = null
                lastCountdownBeepSec = 0
            }
        }

        // 4. Push snapshot to 60 FPS Canvas HUD
        val stillnessFrac = (1f - (smoothGyroRadPerSec / 0.45f)).coerceIn(0f, 1f)
        hudOverlay.updateHudState(
            sessionLocked = isSessionLocked,
            topMode = isSessionLocked && !isComplete && step.isTopOverhead,
            targetOrbitDeg = step.targetOrbitDeg.toFloat(),
            currentOrbitDeg = currentOrbitDeg,
            yawErrDeg = yawErrDeg,
            yawOk = isYawOk,
            pitchDeg = livePitchDeg,
            rollDeg = liveRollDeg,
            downTiltDeg = liveDownTiltDeg,
            levelOk = isPitchRollOk,
            upScreenX = liveUpInScreenX,
            upScreenY = liveUpInScreenY,
            stillnessFrac = stillnessFrac,
            stillOk = isStill,
            hasBox = hasTrackedObject,
            box = smoothBox,
            boxState = boxState,
            showCalipers = isSessionLocked && !isComplete && !step.isTopOverhead,
            caliperFrac = targetScaleHeightFrac,
            allReady = isReadyToCapture,
            dwellProgress = snapProgress,
            countdownSec = countdownSec
        )

        // 5. Update Text Telemetry at 10 Hz (or immediately on countdown tick)
        if ((now - lastHudUpdateMs) >= 100L || countdownSec != lastHudCountdownSec) {
            lastHudUpdateMs = now
            lastHudCountdownSec = countdownSec
            updateHudText(
                isComplete = isComplete,
                step = step,
                yawErrDeg = yawErrDeg,
                isYawOk = isYawOk,
                isPitchRollOk = isPitchRollOk,
                isStill = isStill,
                boxUnclipped = boxUnclipped,
                boxCentered = boxCentered,
                boxScaleOk = boxScaleOk,
                scaleHint = scaleHint,
                countdownSec = countdownSec
            )
        }
    }

    private fun updateHudText(
        isComplete: Boolean,
        step: SequenceStep,
        yawErrDeg: Float,
        isYawOk: Boolean,
        isPitchRollOk: Boolean,
        isStill: Boolean,
        boxUnclipped: Boolean,
        boxCentered: Boolean,
        boxScaleOk: Boolean,
        scaleHint: String,
        countdownSec: Int
    ) {
        if (isComplete) return

        val mlSummary = when {
            !isMlGatingEnabled -> "ML: BYPASS"
            !hasTrackedObject -> "ML: SEARCH"
            else -> "ML: ${((smoothBox.height() / previewView.height.coerceAtLeast(1)) * 100).roundToInt()}% H"
        }
        setTextIfChanged(valScale, mlSummary)

        if (!isSessionLocked) {
            setTextIfChanged(valDist, "YAW: 0° REF")
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")

            when {
                !hasImuFix -> {
                    setTextIfChanged(distIndicator, "INITIALIZING IMU SENSORS...", Color.parseColor("#E3B341"))
                    setTextIfChanged(normalIndicator, "HOLD PHONE UPRIGHT FACING ASSET FRONT", Color.parseColor("#8B949E"))
                }
                !isPitchRollOk -> {
                    setTextIfChanged(distIndicator, "LEVEL PHONE UPRIGHT (P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°)", Color.parseColor("#E3B341"))
                    setTextIfChanged(normalIndicator, "ALIGN HORIZON WINGS GREEN", Color.parseColor("#58A6FF"))
                }
                isMlGatingEnabled && !hasTrackedObject -> {
                    setTextIfChanged(distIndicator, "AIM AT ASSET TO LOCK TARGET BRACKETS", Color.parseColor("#58A6FF"))
                    setTextIfChanged(normalIndicator, "OR TAP ML: ON TO BYPASS ON CLEAR GLASS", Color.parseColor("#8B949E"))
                }
                else -> {
                    setTextIfChanged(distIndicator, "✓ FRONT FRAMED & UPRIGHT LEVEL", Color.parseColor("#3FB950"))
                    setTextIfChanged(normalIndicator, "TAP LOCK FRONT (0°) & START BELOW", Color.parseColor("#3FB950"))
                }
            }
            setTextIfChanged(
                centerIndicator,
                if (isStill) "✓ PHONE STEADY" else "REST OR STEADY PHONE TO REDUCE SHAKE",
                Color.parseColor(if (isStill) "#3FB950" else "#8B949E")
            )
            return
        }

        // Session locked — guide active cardinal shot
        if (step.isTopOverhead) {
            setTextIfChanged(valDist, "HDG: ${yawErrDeg.roundToInt()}°")
            setTextIfChanged(valAlign, "DOWN: ${liveDownTiltDeg.roundToInt()}°")
        } else {
            setTextIfChanged(valDist, "YAW: ${if (yawErrDeg >= 0f) "+" else ""}${yawErrDeg.roundToInt()}°")
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")
        }

        if (countdownSec > 0) {
            setTextIfChanged(distIndicator, "✓ ALL AXES LOCKED — HOLD STEADY (${countdownSec}s)", Color.parseColor("#3FB950"))
            setTextIfChanged(normalIndicator, "CAPTURING FULL-RES SHARP PLATE IN $countdownSec...", Color.parseColor("#3FB950"))
            setTextIfChanged(centerIndicator, "DO NOT MOVE PHONE", Color.parseColor("#3FB950"))
            return
        }

        // Line 1: Cardinal Yaw / Orbit Guidance
        if (isYawOk) {
            setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} ANGLE ALIGNED", Color.parseColor("#3FB950"))
        } else if (step.isTopOverhead) {
            val dir = if (yawErrDeg > 0f) "ROTATE PHONE RIGHT" else "ROTATE PHONE LEFT"
            setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ALIGN TOP", Color.parseColor("#E3B341"))
        } else {
            val dir = if (yawErrDeg < 0f) "ORBIT RIGHT →" else "← ORBIT LEFT"
            setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ${step.id.uppercase(Locale.US)}", Color.parseColor("#F85149"))
        }

        // Line 2: Upright Pitch/Roll or Overhead Bubble Level
        if (isPitchRollOk) {
            setTextIfChanged(
                normalIndicator,
                if (step.isTopOverhead) "✓ FLAT OVERHEAD (-90°)" else "✓ UPRIGHT & HORIZON LEVEL",
                Color.parseColor("#3FB950")
            )
        } else if (step.isTopOverhead) {
            setTextIfChanged(normalIndicator, "CENTER BUBBLE FOR -90° OVERHEAD (${liveDownTiltDeg.roundToInt()}° OFF)", Color.parseColor("#E3B341"))
        } else {
            setTextIfChanged(normalIndicator, "LEVEL PHONE UPRIGHT (P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°)", Color.parseColor("#E3B341"))
        }

        // Line 3: ML Framing + Stillness
        when {
            isMlGatingEnabled && !hasTrackedObject -> {
                setTextIfChanged(centerIndicator, "SEARCHING FOR ASSET (OR TOGGLE ML: BYPASS)", Color.parseColor("#E3B341"))
            }
            isMlGatingEnabled && !boxUnclipped -> {
                setTextIfChanged(centerIndicator, "⚠️ ASSET CLIPPING EDGE — STEP SLIGHTLY BACK", Color.parseColor("#F85149"))
            }
            isMlGatingEnabled && !boxCentered -> {
                setTextIfChanged(centerIndicator, "SLIDE PHONE TO CENTER ASSET ON CROSSHAIR", Color.parseColor("#58A6FF"))
            }
            isMlGatingEnabled && !boxScaleOk -> {
                setTextIfChanged(centerIndicator, scaleHint, Color.parseColor("#E3B341"))
            }
            !isStill -> {
                setTextIfChanged(centerIndicator, "HOLD PHONE STILL TO START 3s COUNTDOWN", Color.parseColor("#E3B341"))
            }
            else -> {
                setTextIfChanged(centerIndicator, "✓ FRAMED & STEADY", Color.parseColor("#3FB950"))
            }
        }
    }

    // =========================================================================
    // FULL-RESOLUTION UPRIGHT CAMERAX IMAGE CAPTURE (NO SIDEWAYS EXIF BUGS)
    // =========================================================================
    private fun triggerHighResCapture() {
        val controller = cameraController ?: return
        if (isCapturing || currentStepIdx >= sequence.size) return
        isCapturing = true

        val snappedIdx = currentStepIdx
        val step = sequence[snappedIdx]

        // Lock Shot 1's ML height as the matched-scale reference for Shots 2..4
        if (snappedIdx == 0 && hasTrackedObject && previewView.height > 0 && !hasLockedReferenceScale) {
            targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.22f, 0.78f)
            hasLockedReferenceScale = true
            updateCaliperReadout()
        }

        playSnapFeedback()

        controller.takePicture(
            ioExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    try {
                        val rotDeg = image.imageInfo.rotationDegrees
                        val buffer = image.planes[0].buffer
                        val bytes = ByteArray(buffer.remaining())
                        buffer.get(bytes)

                        val rawBmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                            ?: throw IllegalStateException("Failed to decode captured JPEG")

                        // Bake upright orientation + cap max edge at 1920px for crisp, fast Modal upload
                        val uprightBmp = bakeUprightAndScale(rawBmp, rotDeg, 1920)
                        if (uprightBmp !== rawBmp) rawBmp.recycle()

                        val file = File(cacheDir, "plate_${step.id}.jpg")
                        FileOutputStream(file).use { fos ->
                            uprightBmp.compress(Bitmap.CompressFormat.JPEG, 95, fos)
                            fos.flush()
                        }

                        val thumb = Bitmap.createScaledBitmap(uprightBmp, 128, 128, true)
                        uprightBmp.recycle()

                        capturedThumbnails[snappedIdx] = thumb

                        runOnUiThread {
                            previewCardViews[snappedIdx].setImageBitmap(thumb)
                            currentStepIdx++
                            isCapturing = false
                            cooldownUntil = System.currentTimeMillis() + 900L
                            alignStartTime = null
                            lastCountdownBeepSec = 0
                            lastHudCountdownSec = 0
                            updateChecklistUI()

                            logDebug("✓ Captured ${step.id} (${file.length() / 1024} KB, rot=${rotDeg}°)")

                            if (currentStepIdx >= sequence.size) {
                                targetBadge.text = "✓ ALL ${sequence.size} PLATES STORED LOCALLY"
                                targetBadge.setTextColor(Color.parseColor("#3FB950"))
                                distIndicator.text = "CAPTURE COMPLETE"
                                distIndicator.setTextColor(Color.parseColor("#3FB950"))
                                normalIndicator.text = "READY FOR MODAL BATCH UPLOAD"
                                centerIndicator.text = "TAP UPLOAD BELOW"
                                forceSnapBtn.visibility = View.GONE
                                scaleBar.visibility = View.GONE
                            } else {
                                targetBadge.text = sequence[currentStepIdx].label
                                forceSnapBtn.text = "FORCE SNAP [${sequence[currentStepIdx].id.uppercase(Locale.US)}]"
                            }
                        }
                    } catch (e: Exception) {
                        Log.e("Capture", "Error saving plate", e)
                        runOnUiThread {
                            isCapturing = false
                            Toast.makeText(this@MainActivity, "Capture save failed — retry", Toast.LENGTH_SHORT).show()
                        }
                    } finally {
                        image.close()
                    }
                }

                override fun onError(exception: ImageCaptureException) {
                    Log.e("Capture", "CameraX capture failed", exception)
                    runOnUiThread {
                        isCapturing = false
                        logDebug("❌ CameraX Capture Error: ${exception.message}")
                        Toast.makeText(this@MainActivity, "Capture failed — retry", Toast.LENGTH_SHORT).show()
                    }
                }
            }
        )
    }

    private fun bakeUprightAndScale(src: Bitmap, rotationDeg: Int, maxEdgePx: Int): Bitmap {
        val m = android.graphics.Matrix()
        if (rotationDeg != 0) {
            m.postRotate(rotationDeg.toFloat())
        }
        val longest = max(src.width, src.height)
        if (longest > maxEdgePx) {
            val s = maxEdgePx.toFloat() / longest.toFloat()
            m.postScale(s, s)
        }
        return if (m.isIdentity) src else Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
    }

    // =========================================================================
    // BATCH UPLOAD TO MODAL VOLUME
    // =========================================================================
    private fun startBatchUpload() {
        isBatchUploading = true
        batchUploadBtn.isEnabled = false
        batchUploadBtn.text = "UPLOADING 0/${capturedThumbnails.size}..."

        Thread {
            val total = capturedThumbnails.size
            var uploaded = 0

            for (entry in capturedThumbnails.entries.sortedBy { it.key }) {
                val idx = entry.key
                val step = sequence[idx]
                val file = File(cacheDir, "plate_${step.id}.jpg")
                if (!file.exists()) continue

                val bytes = file.readBytes()
                val b64 = Base64.encodeToString(bytes, Base64.NO_WRAP)

                val json = JSONObject().apply {
                    put("target_id", step.id)
                    put("b64", b64)
                    put("dimensions", JSONObject().apply {
                        put("w", 0.15)
                        put("h", 0.15)
                        put("d", 0.15)
                    })
                }

                val body = json.toString().toRequestBody("application/json".toMediaType())
                val request = Request.Builder().url(modalEndpoint).post(body).build()

                try {
                    val response = httpClient.newCall(request).execute()
                    response.close()
                    uploaded++
                    runOnUiThread {
                        batchUploadBtn.text = "UPLOADING $uploaded/$total..."
                    }
                } catch (e: Exception) {
                    Log.e("BatchUpload", "Failed on ${step.id}", e)
                }
            }

            runOnUiThread {
                isBatchUploading = false
                batchUploadBtn.isEnabled = true
                batchUploadBtn.text = "✓ ALL $uploaded PLATES ON MODAL VOLUME"
                batchUploadBtn.setBackgroundColor(Color.parseColor("#238636"))
                Toast.makeText(this, "Batch upload complete ($uploaded plates)", Toast.LENGTH_LONG).show()
            }
        }.start()
    }

    // =========================================================================
    // SHARED UI HELPERS
    // =========================================================================
    private fun buildThumbnailStrip() {
        previewContainer.removeAllViews()
        previewCardViews.clear()

        val dpWidth = (64 * resources.displayMetrics.density).toInt()
        val dpHeight = (64 * resources.displayMetrics.density).toInt()
        val dpMargin = (4 * resources.displayMetrics.density).toInt()

        for (i in sequence.indices) {
            val frame = FrameLayout(this)
            val params = LinearLayout.LayoutParams(dpWidth, dpHeight).apply {
                setMargins(dpMargin, 0, dpMargin, 0)
            }
            frame.layoutParams = params
            frame.setBackgroundColor(Color.parseColor("#21262D"))

            val iv = ImageView(this).apply {
                layoutParams = FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
                scaleType = ImageView.ScaleType.CENTER_CROP
            }

            val badge = TextView(this).apply {
                layoutParams = FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT
                ).apply { gravity = Gravity.BOTTOM }
                text = "${i + 1}"
                textSize = 9f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor("#B30D1117"))
                gravity = Gravity.CENTER
            }

            frame.addView(iv)
            frame.addView(badge)
            frame.setOnClickListener { showFullPreview(i) }

            previewContainer.addView(frame)
            previewCardViews.add(iv)
        }
    }

    private fun showFullPreview(idx: Int) {
        val file = File(cacheDir, "plate_${sequence[idx].id}.jpg")
        if (file.exists()) {
            val bmp = BitmapFactory.decodeFile(file.absolutePath)
            fullImageView.setImageBitmap(bmp)
            fullPreviewLabel.text = "${sequence[idx].label} (FULL-RES SAVED)"
            fullPreviewLayout.visibility = View.VISIBLE
        } else {
            Toast.makeText(this, "Facet ${idx + 1} not captured yet", Toast.LENGTH_SHORT).show()
        }
    }

    private fun playSnapFeedback() {
        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 130)
        } catch (_: Exception) {}

        snapFlash.alpha = 0.55f
        snapFlash.visibility = View.VISIBLE
        snapFlash.animate()
            .alpha(0f)
            .setDuration(180)
            .withEndAction { snapFlash.visibility = View.GONE }
            .start()
    }

    private fun setTextIfChanged(tv: TextView, text: String, colorInt: Int? = null) {
        if (tv.text.toString() != text) tv.text = text
        if (colorInt != null && tv.currentTextColor != colorInt) tv.setTextColor(colorInt)
    }

    private fun logDebug(msg: String) {
        Log.d("RigDebug", msg)
        debugLog.append("[${System.currentTimeMillis() % 100000}] $msg\n")
    }

    private fun showDebugDialog() {
        runOnUiThread {
            val tv = TextView(this).apply {
                text = debugLog.toString()
                textSize = 12f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor("#0D1117"))
                setPadding(32, 32, 32, 32)
                setTextIsSelectable(true)
            }
            val sv = ScrollView(this).apply { addView(tv) }
            AlertDialog.Builder(this)
                .setTitle("CameraX + ML Kit + IMU Diagnostics")
                .setView(sv)
                .setPositiveButton("OK", null)
                .setNeutralButton("Clear") { _, _ -> debugLog.clear() }
                .show()
        }
    }

    // =========================================================================
    // 60 FPS VISUAL GUIDANCE OVERLAY
    // (ML Corner Brackets, Center-Pull Sightline, Calipers, Compass Tape,
    //  Dual-Axis Artificial Horizon / Top Bubble Level, Stillness & 3s Arc)
    // =========================================================================
    private enum class BoxVisualState { SEARCHING, ADJUST, LOCKED }

    inner class CaptureHudOverlayView(context: Context) : View(context) {

        private var sSessionLocked = false
        private var sTopMode = false
        private var sTargetOrbitDeg = 0f
        private var sCurrentOrbitDeg = 0f
        private var sYawErrDeg = 0f
        private var sYawOk = false
        private var sPitchDeg = 0f
        private var sRollDeg = 0f
        private var sDownTiltDeg = 90f
        private var sLevelOk = false
        private var sUpScreenX = 0f
        private var sUpScreenY = 1f
        private var sStillnessFrac = 0f
        private var sStillOk = false
        private var sHasBox = false
        private val sBox = RectF()
        private var sBoxState = BoxVisualState.SEARCHING
        private var sShowCalipers = false
        private var sCaliperFrac = 0.48f
        private var sAllReady = false
        private var sDwellProgress = 0f
        private var sCountdownSec = 0

        private val greenColor = Color.parseColor("#3FB950")
        private val goldColor = Color.parseColor("#E3B341")
        private val redColor = Color.parseColor("#F85149")
        private val blueColor = Color.parseColor("#58A6FF")

        private val bracketGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 12f
            strokeCap = Paint.Cap.ROUND
        }

        private val bracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 5f
            strokeCap = Paint.Cap.ROUND
        }

        private val boxFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }

        private val guideLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
            strokeCap = Paint.Cap.ROUND
        }

        private val caliperPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(145, 88, 166, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.8f
            pathEffect = DashPathEffect(floatArrayOf(18f, 12f), 0f)
        }

        private val caliperLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(180, 88, 166, 255)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.RIGHT
        }

        private val reticlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
        }

        private val horizonPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 4.5f
            strokeCap = Paint.Cap.ROUND
        }

        private val bubbleFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
        }

        private val stillnessPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 2.5f
        }

        private val tapeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(175, 13, 17, 23)
            style = Paint.Style.FILL
        }

        private val tapeTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(150, 230, 237, 243)
            style = Paint.Style.STROKE
            strokeWidth = 2.4f
        }

        private val tapeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 22f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val dwellTrackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(65, 63, 185, 80)
            style = Paint.Style.STROKE
            strokeWidth = 8.5f
        }

        private val dwellArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = greenColor
            style = Paint.Style.STROKE
            strokeWidth = 8.5f
            strokeCap = Paint.Cap.ROUND
        }

        private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(220, 13, 17, 23)
            style = Paint.Style.FILL
        }

        private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = greenColor
            style = Paint.Style.STROKE
            strokeWidth = 3.5f
        }

        private val timerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = greenColor
            textSize = 44f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val dwellArcRect = RectF()
        private val badgeRect = RectF()
        private val tapeRect = RectF()

        fun updateHudState(
            sessionLocked: Boolean,
            topMode: Boolean,
            targetOrbitDeg: Float,
            currentOrbitDeg: Float,
            yawErrDeg: Float,
            yawOk: Boolean,
            pitchDeg: Float,
            rollDeg: Float,
            downTiltDeg: Float,
            levelOk: Boolean,
            upScreenX: Float,
            upScreenY: Float,
            stillnessFrac: Float,
            stillOk: Boolean,
            hasBox: Boolean,
            box: RectF,
            boxState: BoxVisualState,
            showCalipers: Boolean,
            caliperFrac: Float,
            allReady: Boolean,
            dwellProgress: Float,
            countdownSec: Int
        ) {
            sSessionLocked = sessionLocked
            sTopMode = topMode
            sTargetOrbitDeg = targetOrbitDeg
            sCurrentOrbitDeg = currentOrbitDeg
            sYawErrDeg = yawErrDeg
            sYawOk = yawOk
            sPitchDeg = pitchDeg
            sRollDeg = rollDeg
            sDownTiltDeg = downTiltDeg
            sLevelOk = levelOk
            sUpScreenX = upScreenX
            sUpScreenY = upScreenY
            sStillnessFrac = stillnessFrac
            sStillOk = stillOk
            sHasBox = hasBox
            sBox.set(box)
            sBoxState = boxState
            sShowCalipers = showCalipers
            sCaliperFrac = caliperFrac
            sAllReady = allReady
            sDwellProgress = dwellProgress
            sCountdownSec = countdownSec
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f) return
            val cx = w * 0.5f
            val cy = h * 0.5f

            // 1. Matched-Scale Horizontal Calipers (Shots 1..4)
            if (sShowCalipers) {
                val halfH = (h * sCaliperFrac) * 0.5f
                val topY = (cy - halfH).coerceAtLeast(h * 0.14f)
                val botY = (cy + halfH).coerceAtMost(h * 0.84f)
                val leftX = w * 0.12f
                val rightX = w * 0.88f

                canvas.drawLine(leftX, topY, rightX, topY, caliperPaint)
                canvas.drawLine(leftX, botY, rightX, botY, caliperPaint)
                canvas.drawText("MATCH TOP", rightX, topY - 10f, caliperLabelPaint)
                canvas.drawText("MATCH BASE", rightX, botY + 24f, caliperLabelPaint)
            }

            // 2. Animated ML Kit Corner Target Brackets + Center-Pull Sightline
            if (sHasBox) {
                val color = when {
                    !isMlGatingEnabled -> Color.argb(110, 180, 195, 210)
                    sBoxState == BoxVisualState.LOCKED -> greenColor
                    else -> goldColor
                }
                drawCornerBrackets(canvas, sBox, color)

                // Center-pull guide vector from tracked object center -> screen crosshair
                val bx = sBox.centerX()
                val by = sBox.centerY()
                val dist = hypot(bx - cx, by - cy)
                if (dist > 14f) {
                    guideLinePaint.color = Color.argb(185, Color.red(color), Color.green(color), Color.blue(color))
                    canvas.drawLine(bx, by, cx, cy, guideLinePaint)
                }
                bubbleFillPaint.color = color
                canvas.drawCircle(bx, by, 8f, bubbleFillPaint)
            }

            // 3. Sliding Cardinal Compass Ribbon (Top Center, active once Front 0° is locked)
            if (sSessionLocked && !sTopMode) {
                drawCardinalCompassTape(canvas, w, h)
            }

            // 4. Gyro Stillness Ring (contracts smoothly onto crosshair as phone steadies)
            val reticleR = 68f
            val shakeExtraR = (1f - sStillnessFrac) * 44f
            stillnessPaint.color = if (sStillOk) {
                Color.argb(150, 63, 185, 80)
            } else {
                Color.argb(140, 227, 179, 65)
            }
            canvas.drawCircle(cx, cy, reticleR + shakeExtraR, stillnessPaint)

            // 5. Center Bullseye + Dual-Axis Artificial Horizon (or 2D Top Bubble Level)
            reticlePaint.color = if (sAllReady) greenColor else Color.argb(155, 255, 255, 255)
            reticlePaint.strokeWidth = if (sAllReady) 4.5f else 3.0f
            canvas.drawCircle(cx, cy, reticleR, reticlePaint)

            if (sTopMode) {
                // Spirit-level bubble bullseye for straight-down -90° overhead capture
                canvas.drawCircle(cx, cy, 18f, reticlePaint)
                val maxBubbleShift = reticleR - 14f
                val bx = cx + (sUpScreenX * 2.2f).coerceIn(-1f, 1f) * maxBubbleShift
                val by = cy - (sUpScreenY * 2.2f).coerceIn(-1f, 1f) * maxBubbleShift
                bubbleFillPaint.color = if (sLevelOk) greenColor else goldColor
                canvas.drawCircle(bx, by, 14f, bubbleFillPaint)

                // Heading alignment tick at top of bullseye
                val hdgRad = Math.toRadians(sYawErrDeg.toDouble()).toFloat()
                val tx = cx + sin(hdgRad) * (reticleR + 14f)
                val ty = cy - cos(hdgRad) * (reticleR + 14f)
                bubbleFillPaint.color = if (sYawOk) greenColor else redColor
                canvas.drawCircle(tx, ty, 8f, bubbleFillPaint)
            } else {
                // Fixed horizontal reference notches outside the reticle
                canvas.drawLine(cx - reticleR - 22f, cy, cx - reticleR - 6f, cy, reticlePaint)
                canvas.drawLine(cx + reticleR + 6f, cy, cx + reticleR + 22f, cy, reticlePaint)
                canvas.drawCircle(cx, cy, 7f, reticlePaint)

                // Artificial horizon wings shift vertically with Pitch and tilt with Roll
                val hLen = hypot(sUpScreenY, sUpScreenX).coerceAtLeast(1e-4f)
                val hdx = sUpScreenY / hLen
                val hdy = sUpScreenX / hLen
                val pitchOffsetPx = (sPitchDeg / 22f).coerceIn(-1f, 1f) * (reticleR * 0.72f)
                val hy = cy + pitchOffsetPx
                val innerGap = 20f
                val outerEnd = reticleR - 10f

                horizonPaint.color = if (sLevelOk) greenColor else goldColor
                canvas.drawLine(cx - hdx * outerEnd, hy - hdy * outerEnd, cx - hdx * innerGap, hy - hdy * innerGap, horizonPaint)
                canvas.drawLine(cx + hdx * innerGap, hy + hdy * innerGap, cx + hdx * outerEnd, hy + hdy * outerEnd, horizonPaint)
            }

            // 6. 3-Second Anti-Blur Countdown Arc & Badge
            if (sCountdownSec > 0 || sDwellProgress > 0.01f) {
                val arcR = reticleR + 11f
                dwellArcRect.set(cx - arcR, cy - arcR, cx + arcR, cy + arcR)
                canvas.drawCircle(cx, cy, arcR, dwellTrackPaint)
                canvas.drawArc(dwellArcRect, -90f, sDwellProgress * 360f, false, dwellArcPaint)
            }

            if (sCountdownSec > 0) {
                val badgeW = 210f
                val badgeH = 62f
                val badgeBottom = cy - reticleR - 24f
                val badgeTop = badgeBottom - badgeH
                badgeRect.set(cx - badgeW * 0.5f, badgeTop, cx + badgeW * 0.5f, badgeBottom)

                canvas.drawRoundRect(badgeRect, 18f, 18f, badgeBgPaint)
                badgeBorderPaint.color = greenColor
                canvas.drawRoundRect(badgeRect, 18f, 18f, badgeBorderPaint)

                val ty = badgeRect.centerY() - (timerTextPaint.descent() + timerTextPaint.ascent()) * 0.5f
                canvas.drawText("HOLD · $sCountdownSec", cx, ty, timerTextPaint)
            }
        }

        private fun drawCornerBrackets(canvas: Canvas, r: RectF, color: Int) {
            val cornerLen = min(r.width(), r.height()).coerceAtLeast(60f) * 0.22f
            val clampedLen = cornerLen.coerceIn(22f, 64f)

            boxFillPaint.color = Color.argb(22, Color.red(color), Color.green(color), Color.blue(color))
            canvas.drawRoundRect(r, 12f, 12f, boxFillPaint)

            bracketGlowPaint.color = Color.argb(70, Color.red(color), Color.green(color), Color.blue(color))
            bracketPaint.color = color

            fun strokeCorner(p: Paint) {
                // Top-left
                canvas.drawLine(r.left, r.top, r.left + clampedLen, r.top, p)
                canvas.drawLine(r.left, r.top, r.left, r.top + clampedLen, p)
                // Top-right
                canvas.drawLine(r.right, r.top, r.right - clampedLen, r.top, p)
                canvas.drawLine(r.right, r.top, r.right, r.top + clampedLen, p)
                // Bottom-left
                canvas.drawLine(r.left, r.bottom, r.left + clampedLen, r.bottom, p)
                canvas.drawLine(r.left, r.bottom, r.left, r.bottom - clampedLen, p)
                // Bottom-right
                canvas.drawLine(r.right, r.bottom, r.right - clampedLen, r.bottom, p)
                canvas.drawLine(r.right, r.bottom, r.right, r.bottom - clampedLen, p)
            }

            strokeCorner(bracketGlowPaint)
            strokeCorner(bracketPaint)
        }

        private fun drawCardinalCompassTape(canvas: Canvas, screenW: Float, screenH: Float) {
            val tapeW = screenW * 0.68f
            val tapeH = 54f
            val left = (screenW - tapeW) * 0.5f
            val top = screenH * 0.165f
            tapeRect.set(left, top, left + tapeW, top + tapeH)

            canvas.drawRoundRect(tapeRect, 14f, 14f, tapeBgPaint)
            badgeBorderPaint.color = if (sYawOk) greenColor else Color.argb(120, 88, 166, 255)
            canvas.drawRoundRect(tapeRect, 14f, 14f, badgeBorderPaint)

            val cx = tapeRect.centerX()
            val pxPerDeg = tapeW / 90f // shows ±45° window

            canvas.save()
            canvas.clipRect(tapeRect)

            // Draw tick marks every 15° relative to current orbit heading
            val baseStep = (floor(sCurrentOrbitDeg / 15f).toInt() - 4)
            for (k in baseStep..(baseStep + 8)) {
                val deg = k * 15f
                val diff = normalizeAngleDeg(deg - sCurrentOrbitDeg)
                val x = cx + diff * pxPerDeg
                if (x < tapeRect.left || x > tapeRect.right) continue

                val normDeg = (((deg.roundToInt() % 360) + 360) % 360)
                val isCardinal = (normDeg % 90 == 0)
                val isTarget = (normDeg == sTargetOrbitDeg.roundToInt())

                tapeTickPaint.color = when {
                    isTarget && sYawOk -> greenColor
                    isTarget -> redColor
                    isCardinal -> blueColor
                    else -> Color.argb(120, 200, 210, 220)
                }
                tapeTickPaint.strokeWidth = if (isCardinal) 3.5f else 2.0f
                val tickTop = if (isCardinal) tapeRect.top + 8f else tapeRect.top + 18f
                canvas.drawLine(x, tickTop, x, tapeRect.bottom - 20f, tapeTickPaint)

                if (isCardinal) {
                    val tag = when (normDeg) {
                        0 -> "FRONT"
                        90 -> "RIGHT"
                        180 -> "BACK"
                        else -> "LEFT"
                    }
                    tapeTextPaint.color = if (isTarget) (if (sYawOk) greenColor else redColor) else Color.WHITE
                    canvas.drawText(tag, x, tapeRect.bottom - 5f, tapeTextPaint)
                }
            }

            // Center fixed needle
            horizonPaint.color = if (sYawOk) greenColor else Color.WHITE
            canvas.drawLine(cx, tapeRect.top + 2f, cx, tapeRect.bottom - 2f, horizonPaint)
            canvas.restore()
        }
    }
}
