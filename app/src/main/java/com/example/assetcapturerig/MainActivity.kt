package com.example.assetcapturerig

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Base64
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mlkit.vision.common.InputImage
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
import java.util.concurrent.atomic.AtomicBoolean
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
    private lateinit var modeToggleBtn: TextView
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

    private val debugLog = StringBuilder("App Initialized (CameraX 640x480 + 5 FPS MediaPipe Hands + 2D Surface-Slide)\n")
    private var toneGen: ToneGenerator? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var ioExecutor: ExecutorService
    private lateinit var mlExecutor: ExecutorService
    private lateinit var mpExecutor: ExecutorService

    // =========================================================
    // CAMERAX, CAMERA2 FOCUS GUARD, ML KIT & 5 FPS MEDIAPIPE
    // =========================================================
    private var cameraProvider: ProcessCameraProvider? = null
    private var boundCamera: Camera? = null
    private var imageCapture: ImageCapture? = null
    private var objectDetector: ObjectDetector? = null

    private val handLandmarkerLock = Any()
    private var handLandmarker: HandLandmarker? = null
    private val isMpInFlight = AtomicBoolean(false)
    private val isMpReady = AtomicBoolean(false)
    @Volatile private var lastMpDispatchMs = 0L
    @Volatile private var lastMpTimestampMs = 0L
    private val mpThrottleIntervalMs = 200L // 5 FPS cap

    private var isCameraReady = false
    private var isTorchEnabled = false
    private var isMlGatingEnabled = true
    private var isStationaryMode = true // Default ON: stationary phone + rotate asset

    @Volatile private var cachedViewW = 0f
    @Volatile private var cachedViewH = 0f

    // Live Camera2 hardware optical focus telemetry (diopters = 1 / meters)
    @Volatile private var lensMinFocusDiopters = 0f
    @Volatile private var isLensFocusCalibrated = false
    @Volatile private var liveFocusDiopters = 0f
    @Volatile private var hasLiveFocusDistance = false
    @Volatile private var liveAfState = CaptureResult.CONTROL_AF_STATE_INACTIVE
    @Volatile private var hasAfStateCallback = false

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

                    val lookX = -rotMatrix[2]
                    val lookY = -rotMatrix[5]
                    val lookZ = -rotMatrix[8]

                    val topX = rotMatrix[1]
                    val topY = rotMatrix[4]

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
    private var targetScaleHeightFrac = 0.54f
    private var hasLockedReferenceScale = false

    // =========================================================
    // 2D SURFACE-SLIDE TRACKER (ZNCC) + MEDIAPIPE SEMANTIC HAND STATE
    // =========================================================
    private val trackerLock = Any()
    private val lumaW = 120
    private val lumaH = 160
    private val patchRad = 5 // 11x11 ZNCC patches
    private val patchSize = (patchRad * 2 + 1) * (patchRad * 2 + 1)

    private var currLuma = ByteArray(lumaW * lumaH)
    private var refSnapLuma = ByteArray(lumaW * lumaH)
    private var hasRefSnapLuma = false

    private data class TrackedPatch(
        var lx: Float,
        var ly: Float,
        val initLx: Float,
        val initLy: Float,
        val template: FloatArray,
        var normDenom: Float,
        var confidence: Float,
        var alive: Boolean = true
    )

    private val activePatches = mutableListOf<TrackedPatch>()
    private var pendingSeedLabel: String? = null
    private var pendingArmTurnGate = false

    // Shared tracker & MediaPipe Hand state (guarded by trackerLock)
    private var tMarkerLabel = "FRONT ✓"
    private var tTrackState = SurfaceTrackState.INACTIVE
    private var tMarkerScreenX = 0f
    private var tMarkerScreenY = 0f
    private var tMarkerOriginScreenX = 0f
    private var tMarkerOriginScreenY = 0f
    private var tSlideProgress = 0f
    private var tMaxSlideProgress = 0f
    private var tAwaitingTurn = false
    private var tTurnDetected = false
    private var tIsHandActive = false
    private var tLastHandSeenMs = 0L
    private var tLastMpResultMs = 0L
    private val tHandLandmarksScreen = mutableListOf<FloatArray>()
    private val tSharedBox = RectF()
    private var tHasSharedBox = false

    // =========================================================
    // CAPTURE SESSION & 3-SECOND ANTI-BLUR COUNTDOWN STATE
    // =========================================================
    private var isSessionLocked = false
    private var frontHeadingRad = 0f
    private var currentStepIdx = 0
    @Volatile private var isCapturing = false
    private var isBatchUploading = false

    private val captureHoldDurationMs = 3000L
    private val handClearSettleMs = 700L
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

    @SuppressLint("ClickableViewAccessibility")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        installCrashRecorder()
        setContentView(R.layout.activity_main)

        ioExecutor = Executors.newSingleThreadExecutor()
        mlExecutor = Executors.newSingleThreadExecutor()
        mpExecutor = Executors.newSingleThreadExecutor()

        rootLayout = findViewById(R.id.rootLayout)
        previewView = findViewById(R.id.previewView)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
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

        // Surface any prior crash trace inside the Diagnostics dialog
        val prefs = getSharedPreferences("rig_crash_prefs", Context.MODE_PRIVATE)
        val lastCrash = prefs.getString("last_crash", null)
        if (!lastCrash.isNullOrBlank()) {
            debugLog.append("--- PREVIOUS CRASH ---\n$lastCrash\n----------------------\n")
            prefs.edit().remove("last_crash").apply()
        }

        // Lift status banner above the center aiming zone
        (distIndicator.parent as? View)?.let { hudBanner ->
            hudBanner.post {
                val liftPx = -resources.displayMetrics.heightPixels * 0.24f
                hudBanner.translationY = liftPx
                hudBanner.alpha = 0.90f
            }
        }

        // Tap-to-focus on PreviewView
        previewView.setOnTouchListener { _, event ->
            if (event.action == MotionEvent.ACTION_UP) {
                val cam = boundCamera
                if (cam != null) {
                    val pt = previewView.meteringPointFactory.createPoint(event.x, event.y)
                    val action = FocusMeteringAction.Builder(pt, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
                        .setAutoCancelDuration(4, TimeUnit.SECONDS)
                        .build()
                    cam.cameraControl.startFocusAndMetering(action)
                }
            }
            true
        }

        try {
            toneGen = ToneGenerator(AudioManager.STREAM_NOTIFICATION, 100)
        } catch (_: Exception) {}

        hudOverlay = CaptureHudOverlayView(this)
        rootLayout.addView(hudOverlay, 1)

        setupTelemetryButtons()
        buildThumbnailStrip()
        initSensors()
        initHandLandmarkerAsync()
        updateStartButtonLabel()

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
                targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.20f, 0.74f)
                hasLockedReferenceScale = true
                updateCaliperReadout()
                Toast.makeText(
                    this,
                    "Matched caliper height to ${(targetScaleHeightFrac * 100).roundToInt()}% of frame",
                    Toast.LENGTH_SHORT
                ).show()
            } else {
                targetScaleHeightFrac = 0.54f
                updateCaliperReadout()
                Toast.makeText(this, "Caliper height reset to 54%", Toast.LENGTH_SHORT).show()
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

    private fun installCrashRecorder() {
        val prevHandler = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val trace = Log.getStackTraceString(throwable).take(1800)
                getSharedPreferences("rig_crash_prefs", Context.MODE_PRIVATE)
                    .edit()
                    .putString("last_crash", "[${thread.name}] $trace")
                    .commit()
            } catch (_: Throwable) {}
            prevHandler?.uncaughtException(thread, throwable)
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
        isMpReady.set(false)
        try {
            sensorManager.unregisterListener(imuListener)
            if (isTorchEnabled) setTorchEnabled(false, showToast = false)
            cameraProvider?.unbindAll()
            mpExecutor.execute {
                synchronized(handLandmarkerLock) {
                    try { handLandmarker?.close() } catch (_: Throwable) {}
                    handLandmarker = null
                }
            }
            objectDetector?.close()
            objectDetector = null
            ioExecutor.shutdown()
            mlExecutor.shutdown()
            mpExecutor.shutdown()
        } catch (_: Exception) {}
    }

    // =========================================================================
    // MEDIAPIPE HAND LANDMARKER (ISOLATED 5 FPS, 1-HAND, CPU, ZERO-QUEUE)
    // =========================================================================
    private fun initHandLandmarkerAsync() {
        mpExecutor.execute {
            try {
                val baseOptions = BaseOptions.builder()
                    .setDelegate(Delegate.CPU)
                    .setModelAssetPath("hand_landmarker.task")
                    .build()

                val options = HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.LIVE_STREAM)
                    .setNumHands(1)
                    .setMinHandDetectionConfidence(0.55f)
                    .setMinHandPresenceConfidence(0.55f)
                    .setMinTrackingConfidence(0.50f)
                    .setResultListener { result, inputImage ->
                        try {
                            onMediaPipeHandsResult(result, inputImage)
                        } finally {
                            isMpInFlight.set(false)
                        }
                    }
                    .setErrorListener { error ->
                        isMpInFlight.set(false)
                        Log.e("HandLandmarker", "MediaPipe runtime error", error)
                        logDebug("⚠️ MediaPipe Error: ${error.message}")
                    }
                    .build()

                val created = HandLandmarker.createFromOptions(applicationContext, options)
                synchronized(handLandmarkerLock) {
                    handLandmarker = created
                }
                isMpReady.set(true)
                logDebug("✓ MediaPipe Hand Landmarker Active (5 FPS, 1 hand, CPU)")
            } catch (t: Throwable) {
                isMpReady.set(false)
                Log.e("HandLandmarker", "Failed to initialize HandLandmarker", t)
                logDebug("❌ MediaPipe Init Failed: ${t.javaClass.simpleName}: ${t.message}")
                runOnUiThread {
                    Toast.makeText(
                        this,
                        "Hand model unavailable (${t.javaClass.simpleName}) — check Diagnostics",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    private fun dispatchScaledBitmapToMediaPipe(scaledBmp: Bitmap) {
        mpExecutor.execute {
            try {
                val mpImage = BitmapImageBuilder(scaledBmp).build()
                val rawTs = SystemClock.uptimeMillis()
                val ts = if (rawTs <= lastMpTimestampMs) lastMpTimestampMs + 1L else rawTs
                lastMpTimestampMs = ts

                val dispatched = synchronized(handLandmarkerLock) {
                    val hl = handLandmarker
                    if (hl != null && isMpReady.get()) {
                        hl.detectAsync(mpImage, ts)
                        true
                    } else {
                        false
                    }
                }
                if (!dispatched) {
                    isMpInFlight.set(false)
                }
            } catch (t: Throwable) {
                isMpInFlight.set(false)
                Log.w("HandLandmarker", "Dispatch failed: ${t.message}")
            }
        }
    }

    private fun onMediaPipeHandsResult(result: HandLandmarkerResult, inputImage: MPImage) {
        val now = System.currentTimeMillis()
        val hands = result.landmarks()
        val hasHand = hands.isNotEmpty()

        val viewW = cachedViewW
        val viewH = cachedViewH
        val imgW = inputImage.width.toFloat().coerceAtLeast(1f)
        val imgH = inputImage.height.toFloat().coerceAtLeast(1f)
        val scale = if (viewW > 0f && viewH > 0f) max(viewW / imgW, viewH / imgH) else 1f
        val offsetX = (viewW - imgW * scale) * 0.5f
        val offsetY = (viewH - imgH * scale) * 0.5f

        val mappedHands = ArrayList<FloatArray>(hands.size)
        if (hasHand && viewW > 0f && viewH > 0f) {
            for (hand in hands) {
                val pts = FloatArray(hand.size * 2)
                for (i in hand.indices) {
                    val lm = hand[i]
                    pts[i * 2] = (lm.x() * imgW) * scale + offsetX
                    pts[i * 2 + 1] = (lm.y() * imgH) * scale + offsetY
                }
                mappedHands.add(pts)
            }
        }

        synchronized(trackerLock) {
            tLastMpResultMs = now
            tIsHandActive = hasHand
            tHandLandmarksScreen.clear()
            tHandLandmarksScreen.addAll(mappedHands)

            if (hasHand) {
                tLastHandSeenMs = now
                if (tAwaitingTurn) {
                    tTurnDetected = true
                }
            }
        }
    }

    // =========================================================================
    // SENSOR & CAMERAX + CAMERA2INTEROP + ML KIT + 5 FPS MEDIAPIPE PIPELINE
    // =========================================================================
    private fun initSensors() {
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager
        orientationSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        gyroSensor = sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)

        logDebug(
            "✓ IMU Ready | Orient: ${orientationSensor?.name ?: "NONE"} | Gyro: ${gyroSensor?.name ?: "FALLBACK"}"
        )
    }

    @OptIn(ExperimentalCamera2Interop::class, ExperimentalGetImage::class)
    private fun startCameraPipeline() {
        val options = ObjectDetectorOptions.Builder()
            .setDetectorMode(ObjectDetectorOptions.STREAM_MODE)
            .build()
        val detector = ObjectDetection.getClient(options)
        objectDetector = detector

        val providerFuture = ProcessCameraProvider.getInstance(this)
        val mainExecutor = ContextCompat.getMainExecutor(this)

        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider

                val previewBuilder = Preview.Builder()
                Camera2Interop.Extender(previewBuilder).setSessionCaptureCallback(
                    object : CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(
                            session: CameraCaptureSession,
                            request: CaptureRequest,
                            result: TotalCaptureResult
                        ) {
                            result.get(CaptureResult.CONTROL_AF_STATE)?.let { af ->
                                liveAfState = af
                                hasAfStateCallback = true
                            }
                            result.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { distD ->
                                if (distD >= 0f) {
                                    liveFocusDiopters = distD
                                    if (distD > 0.05f) hasLiveFocusDistance = true
                                }
                            }
                        }
                    }
                )

                val preview = previewBuilder.build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }

                val capture = ImageCapture.Builder()
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                    .setFlashMode(ImageCapture.FLASH_MODE_OFF)
                    .build()
                imageCapture = capture

                // Constrain ImageAnalysis to 640x480 to prevent high-res YUV OOM spikes
                val analysisResSelector = ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(
                            Size(640, 480),
                            ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                        )
                    )
                    .build()

                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(analysisResSelector)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                    .build()

                analysis.setAnalyzer(mlExecutor) { imageProxy ->
                    val mediaImage = imageProxy.image
                    if (mediaImage == null) {
                        imageProxy.close()
                        return@setAnalyzer
                    }
                    val rotDeg = imageProxy.imageInfo.rotationDegrees
                    val imgW = if (rotDeg == 90 || rotDeg == 270) imageProxy.height.toFloat() else imageProxy.width.toFloat()
                    val imgH = if (rotDeg == 90 || rotDeg == 270) imageProxy.width.toFloat() else imageProxy.height.toFloat()

                    if (isStationaryMode && imageProxy.format == ImageFormat.YUV_420_888) {
                        // 1. 2D Surface-Slide ZNCC patch tracker (lightweight luma sample)
                        processLumaSurfaceSlide(imageProxy, rotDeg, imgW, imgH)

                        // 2. 5 FPS MediaPipe Hand Landmarker with strict single-frame backpressure
                        val nowUp = SystemClock.uptimeMillis()
                        if (isMpInFlight.get() && (nowUp - lastMpDispatchMs) > 1500L) {
                            // Watchdog reset if a MediaPipe callback was ever dropped
                            isMpInFlight.set(false)
                        }
                        if (!isCapturing && isMpReady.get() &&
                            (nowUp - lastMpDispatchMs) >= mpThrottleIntervalMs &&
                            isMpInFlight.compareAndSet(false, true)
                        ) {
                            lastMpDispatchMs = nowUp
                            var rawBmp: Bitmap? = null
                            try {
                                rawBmp = imageProxy.toBitmap()
                                for (plane in imageProxy.planes) {
                                    plane.buffer.rewind()
                                }
                                val maxSide = max(rawBmp.width, rawBmp.height).coerceAtLeast(1)
                                val scale = (256f / maxSide).coerceAtMost(1f)
                                val m = android.graphics.Matrix().apply {
                                    if (rotDeg != 0) postRotate(rotDeg.toFloat())
                                    if (scale < 1f) postScale(scale, scale)
                                }
                                val scaledBmp = if (m.isIdentity) {
                                    rawBmp.copy(Bitmap.Config.ARGB_8888, false)
                                } else {
                                    Bitmap.createBitmap(rawBmp, 0, 0, rawBmp.width, rawBmp.height, m, false)
                                }
                                rawBmp.recycle()
                                rawBmp = null
                                dispatchScaledBitmapToMediaPipe(scaledBmp)
                            } catch (t: Throwable) {
                                try { rawBmp?.recycle() } catch (_: Throwable) {}
                                isMpInFlight.set(false)
                                Log.w("HandLandmarker", "Frame sample skipped: ${t.message}")
                            }
                        }
                    }

                    // 3. ML Kit Object Detection directly from MediaImage (zero bitmap copy; closes imageProxy on finish)
                    try {
                        val inputImage = InputImage.fromMediaImage(mediaImage, rotDeg)
                        detector.process(inputImage)
                            .addOnSuccessListener(mainExecutor) { objects ->
                                onMlObjectsDetected(objects, imgW, imgH)
                            }
                            .addOnCompleteListener {
                                imageProxy.close()
                            }
                    } catch (t: Throwable) {
                        imageProxy.close()
                    }
                }

                provider.unbindAll()
                val cam = provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    capture,
                    analysis
                )
                boundCamera = cam
                isCameraReady = true

                val c2Info = Camera2CameraInfo.from(cam.cameraInfo)
                val minFocusD = c2Info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
                val calib = c2Info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)
                    ?: CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED
                lensMinFocusDiopters = minFocusD
                isLensFocusCalibrated = (calib != CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED)

                val minCmStr = if (minFocusD > 0.1f) "${(100f / minFocusD).roundToInt()}cm" else "N/A"
                logDebug(
                    "✓ CameraX 640x480 + 5 FPS MediaPipe Active | MinFocus: $minCmStr (${String.format(Locale.US, "%.1f", minFocusD)}D, calib=$isLensFocusCalibrated)"
                )
            } catch (e: Exception) {
                Log.e("CameraInit", "Failed to bind CameraX", e)
                logDebug("❌ CameraX Bind Error: ${e.message}")
                Toast.makeText(this, "Camera initialization failed", Toast.LENGTH_LONG).show()
            }
        }, mainExecutor)
    }

    // =========================================================================
    // 2D SURFACE-SLIDE TRACKER (ZNCC) & FLICKER-SAFE TURN BACKUP
    // =========================================================================
    private fun extractUprightLuma(imageProxy: ImageProxy, rotDeg: Int, out: ByteArray) {
        val yPlane = imageProxy.planes[0]
        val yBuf = yPlane.buffer.duplicate()
        val limit = yBuf.limit()
        val rowStride = yPlane.rowStride
        val pixStride = yPlane.pixelStride
        val rawW = imageProxy.width
        val rawH = imageProxy.height
        val upW = if (rotDeg == 90 || rotDeg == 270) rawH else rawW
        val upH = if (rotDeg == 90 || rotDeg == 270) rawW else rawH

        var dst = 0
        for (ly in 0 until lumaH) {
            val uy = ((ly + 0.5f) * upH / lumaH).toInt().coerceIn(0, upH - 1)
            for (lx in 0 until lumaW) {
                val ux = ((lx + 0.5f) * upW / lumaW).toInt().coerceIn(0, upW - 1)
                val rx: Int
                val ry: Int
                when (rotDeg) {
                    90 -> {
                        rx = uy
                        ry = rawH - 1 - ux
                    }
                    180 -> {
                        rx = rawW - 1 - ux
                        ry = rawH - 1 - uy
                    }
                    270 -> {
                        rx = rawW - 1 - uy
                        ry = ux
                    }
                    else -> {
                        rx = ux
                        ry = uy
                    }
                }
                val idx = (ry * rowStride + rx * pixStride).coerceIn(0, limit - 1)
                out[dst++] = yBuf.get(idx)
            }
        }
    }

    private fun extractPatchStats(luma: ByteArray, cx: Int, cy: Int, outZeroMean: FloatArray): Pair<Float, Float> {
        var sum = 0f
        var k = 0
        for (dy in -patchRad..patchRad) {
            val rowOff = (cy + dy) * lumaW
            for (dx in -patchRad..patchRad) {
                val v = (luma[rowOff + cx + dx].toInt() and 0xFF).toFloat()
                outZeroMean[k++] = v
                sum += v
            }
        }
        val mean = sum / patchSize
        var sumSq = 0f
        for (i in 0 until patchSize) {
            val d = outZeroMean[i] - mean
            outZeroMean[i] = d
            sumSq += d * d
        }
        val stdDev = sqrt(sumSq / patchSize)
        val normDenom = sqrt(sumSq)
        return Pair(stdDev, normDenom)
    }

    private fun computeZncc(luma: ByteArray, cx: Int, cy: Int, tplZeroMean: FloatArray, tplNorm: Float): Float {
        if (tplNorm < 1e-3f) return -1f
        var sum = 0f
        for (dy in -patchRad..patchRad) {
            val rowOff = (cy + dy) * lumaW
            for (dx in -patchRad..patchRad) {
                sum += (luma[rowOff + cx + dx].toInt() and 0xFF).toFloat()
            }
        }
        val mean = sum / patchSize
        var dot = 0f
        var sumSq = 0f
        var k = 0
        for (dy in -patchRad..patchRad) {
            val rowOff = (cy + dy) * lumaW
            for (dx in -patchRad..patchRad) {
                val v = (luma[rowOff + cx + dx].toInt() and 0xFF).toFloat() - mean
                dot += v * tplZeroMean[k++]
                sumSq += v * v
            }
        }
        val denom = tplNorm * sqrt(sumSq)
        return if (denom < 1e-3f) -1f else (dot / denom)
    }

    private fun processLumaSurfaceSlide(imageProxy: ImageProxy, rotDeg: Int, imgW: Float, imgH: Float) {
        val viewW = cachedViewW
        val viewH = cachedViewH
        if (viewW <= 0f || viewH <= 0f || imgW <= 0f || imgH <= 0f) return

        val needsLuma = synchronized(trackerLock) {
            pendingSeedLabel != null || activePatches.isNotEmpty() || tAwaitingTurn
        }
        if (!needsLuma) return

        val now = System.currentTimeMillis()
        extractUprightLuma(imageProxy, rotDeg, currLuma)

        val scale = max(viewW / imgW, viewH / imgH)
        val offsetX = (viewW - imgW * scale) * 0.5f
        val offsetY = (viewH - imgH * scale) * 0.5f

        fun screenToLumaX(sx: Float): Float = (((sx - offsetX) / scale) / imgW) * lumaW
        fun screenToLumaY(sy: Float): Float = (((sy - offsetY) / scale) / imgH) * lumaH
        fun lumaToScreenX(lx: Float): Float = ((lx / lumaW) * imgW) * scale + offsetX
        fun lumaToScreenY(ly: Float): Float = ((ly / lumaH) * imgH) * scale + offsetY

        synchronized(trackerLock) {
            val roiL: Float
            val roiT: Float
            val roiR: Float
            val roiB: Float
            if (tHasSharedBox && tSharedBox.width() > 30f && tSharedBox.height() > 30f) {
                roiL = screenToLumaX(tSharedBox.left).coerceIn(2f, lumaW - 3f)
                roiT = screenToLumaY(tSharedBox.top).coerceIn(2f, lumaH - 3f)
                roiR = screenToLumaX(tSharedBox.right).coerceIn(roiL + 8f, lumaW - 2f)
                roiB = screenToLumaY(tSharedBox.bottom).coerceIn(roiT + 8f, lumaH - 2f)
            } else {
                roiL = lumaW * 0.27f
                roiR = lumaW * 0.73f
                roiT = lumaH * 0.27f
                roiB = lumaH * 0.73f
            }
            val roiW = (roiR - roiL).coerceAtLeast(10f)
            val roiH = (roiB - roiT).coerceAtLeast(10f)
            val roiCx = (roiL + roiR) * 0.5f
            val roiCy = (roiT + roiB) * 0.5f

            val seedLabel = pendingSeedLabel
            if (seedLabel != null) {
                pendingSeedLabel = null
                tMarkerLabel = seedLabel
                tAwaitingTurn = pendingArmTurnGate
                pendingArmTurnGate = false
                tTurnDetected = false
                tSlideProgress = 0f
                tMaxSlideProgress = 0f
                activePatches.clear()

                System.arraycopy(currLuma, 0, refSnapLuma, 0, currLuma.size)
                hasRefSnapLuma = true

                val candidates = arrayOf(
                    Pair(roiCx, roiCy),
                    Pair(roiCx, roiCy - roiH * 0.16f),
                    Pair(roiCx, roiCy + roiH * 0.16f),
                    Pair(roiCx - roiW * 0.13f, roiCy),
                    Pair(roiCx + roiW * 0.13f, roiCy)
                )

                val scored = mutableListOf<Pair<Float, TrackedPatch>>()
                for ((cxF, cyF) in candidates) {
                    val px = cxF.roundToInt().coerceIn(patchRad + 1, lumaW - patchRad - 2)
                    val py = cyF.roundToInt().coerceIn(patchRad + 1, lumaH - patchRad - 2)
                    val tpl = FloatArray(patchSize)
                    val (stdDev, normDenom) = extractPatchStats(currLuma, px, py, tpl)
                    if (stdDev >= 9.0f && normDenom > 15f) {
                        scored.add(
                            Pair(
                                stdDev,
                                TrackedPatch(
                                    lx = px.toFloat(),
                                    ly = py.toFloat(),
                                    initLx = px.toFloat(),
                                    initLy = py.toFloat(),
                                    template = tpl,
                                    normDenom = normDenom,
                                    confidence = 1f
                                )
                            )
                        )
                    }
                }

                scored.sortByDescending { it.first }
                for (i in 0 until min(3, scored.size)) {
                    activePatches.add(scored[i].second)
                }

                tMarkerOriginScreenX = lumaToScreenX(roiCx)
                tMarkerOriginScreenY = lumaToScreenY(roiCy)
                tMarkerScreenX = tMarkerOriginScreenX
                tMarkerScreenY = tMarkerOriginScreenY

                tTrackState = if (activePatches.isEmpty()) {
                    SurfaceTrackState.SPARSE_TEXTURE
                } else {
                    SurfaceTrackState.TRACKING
                }
            }

            if (activePatches.isNotEmpty() && !tIsHandActive &&
                (tTrackState == SurfaceTrackState.TRACKING || tTrackState == SurfaceTrackState.EDGE_REACHED)
            ) {
                val searchMinX = (roiL - 4f).roundToInt().coerceIn(patchRad + 1, lumaW - patchRad - 2)
                val searchMaxX = (roiR + 4f).roundToInt().coerceIn(searchMinX, lumaW - patchRad - 2)
                val searchMinY = (roiT - 4f).roundToInt().coerceIn(patchRad + 1, lumaH - patchRad - 2)
                val searchMaxY = (roiB + 4f).roundToInt().coerceIn(searchMinY, lumaH - patchRad - 2)

                var sumW = 0f
                var sumLx = 0f
                var sumLy = 0f
                var aliveCount = 0

                for (p in activePatches) {
                    if (!p.alive) continue
                    val pMinX = max(searchMinX, (p.lx - 22f).roundToInt())
                    val pMaxX = min(searchMaxX, (p.lx + 22f).roundToInt())
                    val pMinY = max(searchMinY, (p.ly - 10f).roundToInt())
                    val pMaxY = min(searchMaxY, (p.ly + 10f).roundToInt())
                    if (pMinX > pMaxX || pMinY > pMaxY) continue

                    var bestX = p.lx.roundToInt().coerceIn(pMinX, pMaxX)
                    var bestY = p.ly.roundToInt().coerceIn(pMinY, pMaxY)
                    var bestScore = -2f
                    var sy = pMinY
                    while (sy <= pMaxY) {
                        var sx = pMinX
                        while (sx <= pMaxX) {
                            val sc = computeZncc(currLuma, sx, sy, p.template, p.normDenom)
                            if (sc > bestScore) {
                                bestScore = sc
                                bestX = sx
                                bestY = sy
                            }
                            sx += 2
                        }
                        sy += 2
                    }

                    val fMinX = max(pMinX, bestX - 2)
                    val fMaxX = min(pMaxX, bestX + 2)
                    val fMinY = max(pMinY, bestY - 2)
                    val fMaxY = min(pMaxY, bestY + 2)
                    for (fy in fMinY..fMaxY) {
                        for (fx in fMinX..fMaxX) {
                            val sc = computeZncc(currLuma, fx, fy, p.template, p.normDenom)
                            if (sc > bestScore) {
                                bestScore = sc
                                bestX = fx
                                bestY = fy
                            }
                        }
                    }

                    p.confidence = bestScore
                    if (bestScore >= 0.58f) {
                        p.lx += 0.55f * (bestX - p.lx)
                        p.ly += 0.55f * (bestY - p.ly)
                        val weight = (bestScore - 0.45f).coerceAtLeast(0.1f)
                        sumW += weight
                        sumLx += p.lx * weight
                        sumLy += p.ly * weight
                        aliveCount++
                    }
                }

                if (aliveCount > 0 && sumW > 0f) {
                    val avgLx = sumLx / sumW
                    val avgLy = sumLy / sumW
                    tMarkerScreenX = lumaToScreenX(avgLx)
                    tMarkerScreenY = lumaToScreenY(avgLy)

                    val halfSpan = (roiW * 0.43f).coerceAtLeast(6f)
                    val slideFromCenter = abs(avgLx - roiCx) / halfSpan
                    val slideFromInit = abs(avgLx - activePatches[0].initLx) / halfSpan
                    tSlideProgress = max(slideFromCenter, slideFromInit * 0.9f).coerceIn(0f, 1.2f)
                    tMaxSlideProgress = max(tMaxSlideProgress, tSlideProgress)

                    if (tSlideProgress >= 0.50f) {
                        tTurnDetected = true
                    }
                    if (tSlideProgress >= 0.72f) {
                        tTrackState = SurfaceTrackState.EDGE_REACHED
                    }
                } else if (tTurnDetected || tMaxSlideProgress >= 0.42f) {
                    tTrackState = SurfaceTrackState.ROTATED_OUT_OF_VIEW
                    tTurnDetected = true
                }
            }

            if (tAwaitingTurn && !tTurnDetected && !tIsHandActive && hasRefSnapLuma &&
                smoothGyroRadPerSec < 0.18f && (now - tLastHandSeenMs) > 350L
            ) {
                val iL = (roiL + roiW * 0.20f).toInt().coerceIn(0, lumaW - 1)
                val iR = (roiR - roiW * 0.20f).toInt().coerceIn(iL + 1, lumaW - 1)
                val iT = (roiT + roiH * 0.20f).toInt().coerceIn(0, lumaH - 1)
                val iB = (roiB - roiH * 0.20f).toInt().coerceIn(iT + 1, lumaH - 1)

                var currSum = 0L
                var refSum = 0L
                var n = 0
                var y = iT
                while (y <= iB) {
                    val rowOff = y * lumaW
                    var x = iL
                    while (x <= iR) {
                        currSum += (currLuma[rowOff + x].toInt() and 0xFF)
                        refSum += (refSnapLuma[rowOff + x].toInt() and 0xFF)
                        n++
                        x += 2
                    }
                    y += 2
                }
                if (n > 0) {
                    val deltaMean = (currSum - refSum).toFloat() / n
                    var normDiffSum = 0f
                    y = iT
                    while (y <= iB) {
                        val rowOff = y * lumaW
                        var x = iL
                        while (x <= iR) {
                            val a = (currLuma[rowOff + x].toInt() and 0xFF).toFloat()
                            val b = (refSnapLuma[rowOff + x].toInt() and 0xFF).toFloat()
                            normDiffSum += abs((a - b) - deltaMean)
                            x += 2
                        }
                        y += 2
                    }
                    if ((normDiffSum / n) > 19.0f) {
                        tTurnDetected = true
                    }
                }
            }
        }
    }

    private fun clearSurfaceTracker() {
        synchronized(trackerLock) {
            pendingSeedLabel = null
            pendingArmTurnGate = false
            activePatches.clear()
            tTrackState = SurfaceTrackState.INACTIVE
            tAwaitingTurn = false
            tTurnDetected = false
            tSlideProgress = 0f
            tMaxSlideProgress = 0f
            tIsHandActive = false
            tHandLandmarksScreen.clear()
            hasRefSnapLuma = false
        }
    }

    private fun onMlObjectsDetected(objects: List<DetectedObject>?, imgW: Float, imgH: Float) {
        val now = System.currentTimeMillis()
        val viewW = previewView.width.toFloat()
        val viewH = previewView.height.toFloat()
        if (objects.isNullOrEmpty() || viewW <= 0f || viewH <= 0f || imgW <= 0f || imgH <= 0f) return

        val scale = max(viewW / imgW, viewH / imgH)
        val offsetX = (viewW - imgW * scale) * 0.5f
        val offsetY = (viewH - imgH * scale) * 0.5f

        val cx = viewW * 0.5f
        val cy = viewH * 0.5f
        var bestRect: RectF? = null
        var bestTrackId: Int? = null
        var bestScore = Float.MAX_VALUE

        for (obj in objects) {
            val b = obj.boundingBox
            val mapped = RectF(
                b.left * scale + offsetX,
                b.top * scale + offsetY,
                b.right * scale + offsetX,
                b.bottom * scale + offsetY
            )
            if (mapped.width() < 36f || mapped.height() < 36f) continue
            val areaFrac = (mapped.width() * mapped.height()) / (viewW * viewH)
            val dist = hypot(mapped.centerX() - cx, mapped.centerY() - cy)
            val score = if (areaFrac > 0.90f) dist + viewW else dist
            if (score < bestScore) {
                bestScore = score
                bestRect = mapped
                bestTrackId = obj.trackingId
            }
        }

        val mapped = bestRect ?: return
        val sameTrack = (bestTrackId != null && bestTrackId == lastTrackingId)
        val alpha = if (!hasTrackedObject || !sameTrack || (now - lastDetectionMs) > 450L) 1.0f else 0.35f

        smoothBox.left += alpha * (mapped.left - smoothBox.left)
        smoothBox.top += alpha * (mapped.top - smoothBox.top)
        smoothBox.right += alpha * (mapped.right - smoothBox.right)
        smoothBox.bottom += alpha * (mapped.bottom - smoothBox.bottom)

        lastTrackingId = bestTrackId
        lastDetectionMs = now
        hasTrackedObject = true

        synchronized(trackerLock) {
            tSharedBox.set(smoothBox)
            tHasSharedBox = true
        }
    }

    // =========================================================================
    // TOP-RIGHT TELEMETRY CONTROLS: FLASH, ML ASSIST, SPIN/ORBIT MODE, RE-ZERO
    // =========================================================================
    private fun setupTelemetryButtons() {
        val density = resources.displayMetrics.density
        val padH = (8 * density).roundToInt()
        val padV = (4 * density).roundToInt()
        val gapPx = (4 * density).roundToInt()

        torchToggleBtn = TextView(this).apply {
            textSize = 10.5f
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
            textSize = 10.5f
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
                    if (isMlGatingEnabled) "ML Framing Assist ON" else "ML Bypassed (IMU + Lens Focus)",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }

        modeToggleBtn = TextView(this).apply {
            textSize = 10.5f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                toggleCaptureMode()
            }
        }

        resetSessionBtn = TextView(this).apply {
            text = "↺ RE-ZERO"
            textSize = 10.5f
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
            telemetryBox.addView(torchToggleBtn, lp((6 * density).roundToInt()))
            telemetryBox.addView(mlToggleBtn, lp(gapPx))
            telemetryBox.addView(modeToggleBtn, lp(gapPx))
            telemetryBox.addView(resetSessionBtn, lp(gapPx))
        }

        updateTorchButtonUI()
        updateMlButtonUI()
        updateModeButtonUI()
    }

    private fun toggleCaptureMode() {
        isStationaryMode = !isStationaryMode
        alignStartTime = null
        lastCountdownBeepSec = 0
        if (!isStationaryMode) {
            clearSurfaceTracker()
        }
        updateModeButtonUI()
        updateStartButtonLabel()
        Toast.makeText(
            this,
            if (isStationaryMode) {
                "Stationary Mode: 5 FPS MediaPipe hand detection + 2D surface-slide"
            } else {
                "Orbit Mode: Walk 90° around the asset using compass tape"
            },
            Toast.LENGTH_SHORT
        ).show()
        logDebug("✓ Capture Mode -> ${if (isStationaryMode) "STATIONARY (SPIN)" else "ORBIT"}")
    }

    private fun updateModeButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isStationaryMode) {
                setColor(Color.parseColor("#1D1838"))
                setStroke((1.3f * density).roundToInt(), Color.parseColor("#A371F7"))
            } else {
                setColor(Color.parseColor("#112233"))
                setStroke((1.2f * density).roundToInt(), Color.parseColor("#58A6FF"))
            }
        }
        modeToggleBtn.background = bg
        modeToggleBtn.text = if (isStationaryMode) "🔄 MODE: SPIN" else "🚶 MODE: ORBIT"
        modeToggleBtn.setTextColor(Color.parseColor(if (isStationaryMode) "#D2A8FF" else "#58A6FF"))
    }

    private fun updateStartButtonLabel() {
        if (!isSessionLocked) {
            actionButton.text = if (isStationaryMode) {
                "START STATIONARY CAPTURE"
            } else {
                "LOCK FRONT (0°) & START"
            }
        }
    }

    private fun setTorchEnabled(enable: Boolean, showToast: Boolean) {
        val cam = boundCamera
        if (cam == null || !isCameraReady) {
            isTorchEnabled = false
            updateTorchButtonUI()
            if (showToast) Toast.makeText(this, "Camera initializing...", Toast.LENGTH_SHORT).show()
            return
        }

        if (enable && !cam.cameraInfo.hasFlashUnit()) {
            isTorchEnabled = false
            updateTorchButtonUI()
            if (showToast) Toast.makeText(this, "Flashlight unavailable on this device", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            cam.cameraControl.enableTorch(enable)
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
    // SESSION LOCK & CALIPER CONTROLS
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
        clearSurfaceTracker()

        if (hasTrackedObject && previewView.height > 0) {
            targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.20f, 0.74f)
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
            "✓ Session Started [${if (isStationaryMode) "SPIN" else "ORBIT"}] | RefScale: ${(targetScaleHeightFrac * 100).roundToInt()}%"
        )
        Toast.makeText(
            this,
            if (isStationaryMode) "Stationary capture active — hold steady for FRONT" else "Front 0° locked — hold steady",
            Toast.LENGTH_SHORT
        ).show()

        try {
            toneGen?.startTone(ToneGenerator.TONE_PROP_ACK, 130)
        } catch (_: Exception) {}
    }

    private fun confirmReZeroSession() {
        if (capturedThumbnails.isEmpty()) {
            reZeroSession()
        } else {
            AlertDialog.Builder(this)
                .setTitle("Reset Capture Alignment?")
                .setMessage("Returns to initial framing mode (your captured plates stay saved).")
                .setPositiveButton("Reset") { _, _ -> reZeroSession() }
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
        clearSurfaceTracker()

        actionButton.visibility = View.VISIBLE
        updateStartButtonLabel()
        actionButton.backgroundTintList = ColorStateList.valueOf(Color.parseColor("#238636"))
        resetSessionBtn.visibility = View.GONE
        scaleBar.visibility = View.GONE
        forceSnapBtn.visibility = View.GONE
    }

    private fun adjustCaliperHeight(deltaFrac: Float) {
        targetScaleHeightFrac = (targetScaleHeightFrac + deltaFrac).coerceIn(0.20f, 0.74f)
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
    // 60 FPS IMU + DUAL-AXIS FILL + FOCUS + MEDIAPIPE HANDS + SURFACE-SLIDE LOOP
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
        cachedViewW = w
        cachedViewH = h

        if (hasTrackedObject && (now - lastDetectionMs) > 450L) {
            hasTrackedObject = false
            synchronized(trackerLock) { tHasSharedBox = false }
        }

        val stepIdx = currentStepIdx.coerceAtMost(sequence.lastIndex)
        val step = sequence[stepIdx]
        val isComplete = isSessionLocked && currentStepIdx >= sequence.size

        val trackState: SurfaceTrackState
        val markerLabel: String
        val markerX: Float
        val markerY: Float
        val originX: Float
        val originY: Float
        val slideProgress: Float
        val awaitingTurn: Boolean
        val turnDetected: Boolean
        val isHandClear: Boolean
        val handActiveNow: Boolean
        val handLandmarksSnapshot: List<FloatArray>

        synchronized(trackerLock) {
            // 900ms stale timeout accommodates 5 FPS MediaPipe cadence cleanly
            if (tIsHandActive && (now - tLastMpResultMs) > 900L) {
                tIsHandActive = false
                tHandLandmarksScreen.clear()
            }

            trackState = tTrackState
            markerLabel = tMarkerLabel
            markerX = tMarkerScreenX
            markerY = tMarkerScreenY
            originX = tMarkerOriginScreenX
            originY = tMarkerOriginScreenY
            slideProgress = tSlideProgress
            handActiveNow = tIsHandActive
            isHandClear = !tIsHandActive && (tLastHandSeenMs == 0L || (now - tLastHandSeenMs) >= handClearSettleMs)

            if (tAwaitingTurn && tTurnDetected && isHandClear) {
                tAwaitingTurn = false
            }
            awaitingTurn = tAwaitingTurn
            turnDetected = tTurnDetected
            handLandmarksSnapshot = if (tHandLandmarksScreen.isEmpty()) {
                emptyList()
            } else {
                ArrayList(tHandLandmarksScreen)
            }
        }

        // 1. IMU Orientation & Stillness Errors
        val currentOrbitDeg = if (isSessionLocked) {
            val raw = Math.toDegrees(normalizeAngleRad(frontHeadingRad - liveSideHeadingRad).toDouble()).toFloat()
            ((raw % 360f) + 360f) % 360f
        } else {
            0f
        }

        val yawErrDeg = if (!isSessionLocked || isStationaryMode) {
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

        val isYawOk = !isSessionLocked || isStationaryMode || abs(yawErrDeg) <= yawTol
        val isPitchRollOk = if (step.isTopOverhead && isSessionLocked) {
            liveDownTiltDeg <= topTiltTol
        } else {
            abs(livePitchDeg) <= levelTol && abs(liveRollDeg) <= levelTol
        }
        val isStill = smoothGyroRadPerSec <= gyroTol

        // 2. Camera2 Optical Focus Distance & AF-Sharpness Gate
        val af = liveAfState
        val isAfDefiniteFail = hasAfStateCallback && (
            af == CaptureResult.CONTROL_AF_STATE_PASSIVE_UNFOCUSED ||
                af == CaptureResult.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED
            )
        val isAfScanning = hasAfStateCallback && (
            af == CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN ||
                af == CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN
            )
        val isAfSharp = !isAfDefiniteFail && (isHolding || !isAfScanning)

        val hasOpticalLimit = lensMinFocusDiopters > 0.5f && hasLiveFocusDistance
        val focusDiopterRatio = if (hasOpticalLimit) {
            (liveFocusDiopters / lensMinFocusDiopters).coerceIn(0f, 1.25f)
        } else {
            0f
        }
        val isAtOpticalFloor = hasOpticalLimit && focusDiopterRatio >= 0.84f
        val isTooCloseForLens = hasOpticalLimit && (
            (focusDiopterRatio >= 0.95f && !isAfSharp) || focusDiopterRatio >= 0.985f
            )

        val focusLabel = when {
            isTooCloseForLens -> "LENS LIM!"
            isAtOpticalFloor -> "MACRO MAX"
            hasLiveFocusDistance && liveFocusDiopters > 0.25f -> {
                val cm = (100f / liveFocusDiopters).roundToInt().coerceIn(5, 300)
                if (isLensFocusCalibrated) "${cm}cm" else "~${cm}cm"
            }
            else -> if (isAfSharp) "AF LOCK" else "AF SCAN"
        }

        // 3. Dynamic Dual-Axis Close-Up Fill & Matched-Scale Caliper Check
        val cx = w * 0.5f
        val cy = h * 0.5f
        var boxUnclipped = false
        var boxCentered = false
        var boxState = BoxVisualState.SEARCHING
        var distState = DistanceState.SEARCHING
        var distHint = ""
        var dominantFill = 0f
        var fillZoneMin = 0.68f
        var fillZoneMax = 1.00f
        var limitingAxisTag = "W/H"

        val useCaliperMatchMode = isSessionLocked && !step.isTopOverhead && currentStepIdx > 0 && hasLockedReferenceScale

        if (hasTrackedObject) {
            val marginX = w * 0.03f
            val marginTop = h * 0.095f
            val marginBottom = h * 0.875f
            boxUnclipped = smoothBox.left >= marginX &&
                smoothBox.right <= (w - marginX) &&
                smoothBox.top >= marginTop &&
                smoothBox.bottom <= marginBottom

            val centerTolX = w * (if (isHolding) 0.17f else 0.13f)
            val centerTolY = h * (if (isHolding) 0.21f else 0.17f)
            boxCentered = abs(smoothBox.centerX() - cx) <= centerTolX &&
                abs(smoothBox.centerY() - cy) <= centerTolY

            val fillW = smoothBox.width() / w
            val fillH = smoothBox.height() / h
            val normW = fillW / 0.82f
            val normH = fillH / 0.68f
            dominantFill = max(normW, normH)
            limitingAxisTag = if (normW >= normH) "W" else "H"

            if (useCaliperMatchMode) {
                val targetH = targetScaleHeightFrac.coerceIn(0.20f, 0.74f)
                val ratio = fillH / targetH
                val lowR = if (isHolding) 0.74f else 0.80f
                val highR = if (isHolding) 1.30f else 1.22f
                val maxSideFillW = if (isHolding) 1.06f else 1.00f

                fillZoneMin = 0.67f
                fillZoneMax = 1.02f
                dominantFill = (ratio * 0.84f).coerceIn(0f, 1.35f)
                limitingAxisTag = if (normW > maxSideFillW) "W" else "CAL"

                distState = when {
                    isTooCloseForLens -> {
                        distHint = "⚠️ TOO CLOSE FOR LENS FOCUS — STEP BACK"
                        DistanceState.TOO_CLOSE
                    }
                    !boxUnclipped || normW > maxSideFillW -> {
                        distHint = "⚠️ SIDE TOO WIDE / CLIPPING — STEP BACK"
                        DistanceState.TOO_CLOSE
                    }
                    ratio > highR -> {
                        distHint = "STEP BACK TO MATCH CALIPERS"
                        DistanceState.TOO_CLOSE
                    }
                    ratio < lowR && !isAtOpticalFloor -> {
                        distHint = "STEP CLOSER TO MATCH CALIPERS"
                        DistanceState.TOO_FAR
                    }
                    isAtOpticalFloor && ratio < lowR -> {
                        distHint = "✓ MAX MACRO FOCUS REACHED"
                        DistanceState.OPTICAL_FLOOR
                    }
                    else -> {
                        distHint = "✓ MATCHED SCALE DISTANCE"
                        DistanceState.OPTIMAL
                    }
                }
            } else {
                val minCloseFill = if (isHolding) 0.60f else 0.68f
                val maxCloseFill = if (isHolding) 1.06f else 1.00f
                fillZoneMin = 0.68f
                fillZoneMax = 1.00f

                distState = when {
                    isTooCloseForLens -> {
                        distHint = "⚠️ TOO CLOSE FOR LENS FOCUS — STEP BACK"
                        DistanceState.TOO_CLOSE
                    }
                    !boxUnclipped || dominantFill > maxCloseFill -> {
                        distHint = "⚠️ TOO CLOSE (${limitingAxisTag}-CLIP) — STEP BACK"
                        DistanceState.TOO_CLOSE
                    }
                    dominantFill < minCloseFill && !isAtOpticalFloor -> {
                        distHint = "MOVE CLOSER FOR MAX DETAIL (${(dominantFill * 100).roundToInt()}%)"
                        DistanceState.TOO_FAR
                    }
                    isAtOpticalFloor -> {
                        distHint = "✓ MAX SHARP MACRO DISTANCE"
                        DistanceState.OPTICAL_FLOOR
                    }
                    else -> {
                        distHint = "✓ OPTIMAL CLOSE-UP (${limitingAxisTag}-FIT)"
                        DistanceState.OPTIMAL
                    }
                }
            }

            boxState = when {
                distState == DistanceState.TOO_CLOSE -> BoxVisualState.TOO_CLOSE
                (distState == DistanceState.OPTIMAL || distState == DistanceState.OPTICAL_FLOOR) && boxCentered -> BoxVisualState.LOCKED
                else -> BoxVisualState.ADJUST
            }
        } else if (isTooCloseForLens) {
            distState = DistanceState.TOO_CLOSE
            distHint = "⚠️ TOO CLOSE FOR LENS FOCUS — STEP BACK"
        }

        val isDistanceOk = (distState == DistanceState.OPTIMAL || distState == DistanceState.OPTICAL_FLOOR)
        val isMlReady = if (isMlGatingEnabled) {
            hasTrackedObject && boxUnclipped && boxCentered && isDistanceOk
        } else {
            !isTooCloseForLens
        }

        val isStationaryGateOk = if (isStationaryMode && !step.isTopOverhead) {
            !awaitingTurn && isHandClear
        } else if (isStationaryMode && step.isTopOverhead) {
            isHandClear
        } else {
            true
        }

        val isReadyToCapture = isSessionLocked && !isComplete && hasImuFix &&
            isYawOk && isPitchRollOk && isStill && isAfSharp && isMlReady && isStationaryGateOk

        // 4. 3-Second Anti-Blur Auto-Capture Countdown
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

        // 5. Push snapshot to 60 FPS Canvas HUD
        val stillnessFrac = (1f - (smoothGyroRadPerSec / 0.45f)).coerceIn(0f, 1f)
        hudOverlay.updateHudState(
            sessionLocked = isSessionLocked,
            stationaryMode = isStationaryMode,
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
            dominantFill = dominantFill,
            fillZoneMin = fillZoneMin,
            fillZoneMax = fillZoneMax,
            distState = distState,
            limitingAxis = limitingAxisTag,
            focusLabel = focusLabel,
            afSharp = isAfSharp,
            trackState = trackState,
            markerLabel = markerLabel,
            markerX = markerX,
            markerY = markerY,
            originX = originX,
            originY = originY,
            slideProgress = slideProgress,
            awaitingTurn = awaitingTurn,
            handActive = handActiveNow,
            handClear = isHandClear,
            handLandmarks = handLandmarksSnapshot,
            allReady = isReadyToCapture,
            dwellProgress = snapProgress,
            countdownSec = countdownSec
        )

        // 6. Update Text Telemetry at 10 Hz (or immediately on countdown tick)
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
                isAfSharp = isAfSharp,
                boxCentered = boxCentered,
                distState = distState,
                distHint = distHint,
                dominantFill = dominantFill,
                focusLabel = focusLabel,
                trackState = trackState,
                markerLabel = markerLabel,
                slideProgress = slideProgress,
                awaitingTurn = awaitingTurn,
                turnDetected = turnDetected,
                handActive = handActiveNow,
                isHandClear = isHandClear,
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
        isAfSharp: Boolean,
        boxCentered: Boolean,
        distState: DistanceState,
        distHint: String,
        dominantFill: Float,
        focusLabel: String,
        trackState: SurfaceTrackState,
        markerLabel: String,
        slideProgress: Float,
        awaitingTurn: Boolean,
        turnDetected: Boolean,
        handActive: Boolean,
        isHandClear: Boolean,
        countdownSec: Int
    ) {
        if (isComplete) return

        val mlSummary = when {
            !isMlGatingEnabled -> "LENS: $focusLabel"
            !hasTrackedObject -> "ML: SEARCH"
            else -> "FILL:${(dominantFill * 100).roundToInt()}% $focusLabel"
        }
        setTextIfChanged(valScale, mlSummary)

        if (!isSessionLocked) {
            setTextIfChanged(valDist, if (isStationaryMode) (if (handActive) "HAND SEEN" else "SPIN: READY") else "YAW: 0° REF")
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
                distState == DistanceState.TOO_CLOSE -> {
                    setTextIfChanged(distIndicator, distHint, Color.parseColor("#F85149"))
                    setTextIfChanged(normalIndicator, "KEEP FULL ASSET UNCLIPPED & SHARP", Color.parseColor("#E3B341"))
                }
                distState == DistanceState.TOO_FAR && isMlGatingEnabled -> {
                    setTextIfChanged(distIndicator, distHint, Color.parseColor("#E3B341"))
                    setTextIfChanged(normalIndicator, "FILL GREEN ZONE ON LEFT BAR", Color.parseColor("#58A6FF"))
                }
                else -> {
                    setTextIfChanged(distIndicator, if (distHint.isNotEmpty()) distHint else "✓ FRONT FRAMED & UPRIGHT LEVEL", Color.parseColor("#3FB950"))
                    setTextIfChanged(
                        normalIndicator,
                        if (isStationaryMode) "TAP START STATIONARY CAPTURE BELOW" else "TAP LOCK FRONT (0°) & START BELOW",
                        Color.parseColor("#3FB950")
                    )
                }
            }
            setTextIfChanged(
                centerIndicator,
                when {
                    !isAfSharp -> "FOCUSING LENS — HOLD STEADY..."
                    isStill -> "✓ SHARP & STEADY ($focusLabel)"
                    else -> "STEADY PHONE TO REDUCE SHAKE"
                },
                Color.parseColor(if (isAfSharp && isStill) "#3FB950" else "#8B949E")
            )
            return
        }

        if (step.isTopOverhead) {
            setTextIfChanged(valDist, if (isStationaryMode) (if (handActive) "HAND SEEN" else "SPIN: TOP") else "HDG: ${yawErrDeg.roundToInt()}°")
            setTextIfChanged(valAlign, "DOWN: ${liveDownTiltDeg.roundToInt()}°")
        } else if (isStationaryMode) {
            val spinStatus = when {
                handActive -> "HAND SEEN"
                awaitingTurn -> "TURN ~90°"
                trackState == SurfaceTrackState.TRACKING -> "SLIDE ${(slideProgress * 100).roundToInt()}%"
                trackState == SurfaceTrackState.SPARSE_TEXTURE -> "SPARSE OK"
                else -> "SPIN: READY"
            }
            setTextIfChanged(valDist, spinStatus)
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")
        } else {
            setTextIfChanged(valDist, "YAW: ${if (yawErrDeg >= 0f) "+" else ""}${yawErrDeg.roundToInt()}°")
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")
        }

        if (countdownSec > 0) {
            setTextIfChanged(distIndicator, "✓ READY & HANDS CLEAR — HOLD (${countdownSec}s)", Color.parseColor("#3FB950"))
            setTextIfChanged(normalIndicator, "CAPTURING FULL-RES SHARP PLATE IN $countdownSec...", Color.parseColor("#3FB950"))
            setTextIfChanged(centerIndicator, "DO NOT MOVE PHONE OR ASSET ($focusLabel)", Color.parseColor("#3FB950"))
            return
        }

        if (isStationaryMode && !step.isTopOverhead) {
            when {
                handActive -> {
                    setTextIfChanged(distIndicator, "✋ HAND DETECTED — TURN ASSET & REMOVE HAND", Color.parseColor("#E3B341"))
                }
                awaitingTurn && !turnDetected -> {
                    val cue = when (trackState) {
                        SurfaceTrackState.SPARSE_TEXTURE -> "ROTATE ASSET ~90° TO ${step.id.uppercase(Locale.US)} (SPARSE TEXTURE)"
                        SurfaceTrackState.TRACKING -> "TURN ~90° — WATCH [$markerLabel] SLIDE TO EDGE"
                        else -> "ROTATE ASSET ~90° TO ${step.id.uppercase(Locale.US)}"
                    }
                    setTextIfChanged(distIndicator, cue, Color.parseColor("#D2A8FF"))
                }
                awaitingTurn && turnDetected && !isHandClear -> {
                    setTextIfChanged(distIndicator, "✓ TURN DETECTED — SETTLING AFTER HAND CLEAR...", Color.parseColor("#E3B341"))
                }
                !isHandClear -> {
                    setTextIfChanged(distIndicator, "SETTLING AFTER HAND CLEARED...", Color.parseColor("#E3B341"))
                }
                else -> {
                    setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} READY (HANDS CLEAR)", Color.parseColor("#3FB950"))
                }
            }
        } else {
            if (isStationaryMode && handActive) {
                setTextIfChanged(distIndicator, "✋ HAND DETECTED — REMOVE HAND FOR TOP SHOT", Color.parseColor("#E3B341"))
            } else if (isYawOk) {
                setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} ANGLE ALIGNED", Color.parseColor("#3FB950"))
            } else if (step.isTopOverhead) {
                val dir = if (yawErrDeg > 0f) "ROTATE PHONE RIGHT" else "ROTATE PHONE LEFT"
                setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ALIGN TOP", Color.parseColor("#E3B341"))
            } else {
                val dir = if (yawErrDeg < 0f) "ORBIT RIGHT →" else "← ORBIT LEFT"
                setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ${step.id.uppercase(Locale.US)}", Color.parseColor("#F85149"))
            }
        }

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

        when {
            distState == DistanceState.TOO_CLOSE -> {
                setTextIfChanged(centerIndicator, distHint, Color.parseColor("#F85149"))
            }
            isMlGatingEnabled && !hasTrackedObject -> {
                setTextIfChanged(centerIndicator, "SEARCHING FOR ASSET (OR TOGGLE ML: BYPASS)", Color.parseColor("#E3B341"))
            }
            isMlGatingEnabled && distState == DistanceState.TOO_FAR -> {
                setTextIfChanged(centerIndicator, distHint, Color.parseColor("#E3B341"))
            }
            isMlGatingEnabled && !boxCentered -> {
                setTextIfChanged(centerIndicator, "CENTER ASSET ON CROSSHAIR", Color.parseColor("#58A6FF"))
            }
            !isAfSharp -> {
                setTextIfChanged(centerIndicator, "WAITING FOR SHARP AUTOFOCUS LOCK...", Color.parseColor("#E3B341"))
            }
            !isStill -> {
                setTextIfChanged(centerIndicator, "HOLD PHONE STILL TO START 3s COUNTDOWN", Color.parseColor("#E3B341"))
            }
            else -> {
                setTextIfChanged(centerIndicator, if (distHint.isNotEmpty()) distHint else "✓ SHARP & STEADY", Color.parseColor("#3FB950"))
            }
        }
    }

    // =========================================================================
    // FULL-RESOLUTION UPRIGHT CAMERAX IMAGE CAPTURE
    // =========================================================================
    private fun triggerHighResCapture() {
        val capture = imageCapture ?: return
        if (isCapturing || currentStepIdx >= sequence.size) return
        isCapturing = true

        val snappedIdx = currentStepIdx
        val step = sequence[snappedIdx]

        if (snappedIdx == 0 && hasTrackedObject && previewView.height > 0) {
            targetScaleHeightFrac = (smoothBox.height() / previewView.height.toFloat()).coerceIn(0.20f, 0.74f)
            hasLockedReferenceScale = true
            updateCaliperReadout()
        }

        playSnapFeedback()

        capture.takePicture(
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

                            logDebug("✓ Captured ${step.id} (${file.length() / 1024} KB, rot=${rotDeg}°, focus=${String.format(Locale.US, "%.1f", liveFocusDiopters)}D)")

                            if (currentStepIdx >= sequence.size) {
                                clearSurfaceTracker()
                                targetBadge.text = "✓ ALL ${sequence.size} PLATES STORED LOCALLY"
                                targetBadge.setTextColor(Color.parseColor("#3FB950"))
                                distIndicator.text = "CAPTURE COMPLETE"
                                distIndicator.setTextColor(Color.parseColor("#3FB950"))
                                normalIndicator.text = "READY FOR MODAL BATCH UPLOAD"
                                centerIndicator.text = "TAP UPLOAD BELOW"
                                forceSnapBtn.visibility = View.GONE
                                scaleBar.visibility = View.GONE
                            } else {
                                val nextStep = sequence[currentStepIdx]
                                targetBadge.text = nextStep.label
                                forceSnapBtn.text = "FORCE SNAP [${nextStep.id.uppercase(Locale.US)}]"

                                if (isStationaryMode && !nextStep.isTopOverhead) {
                                    synchronized(trackerLock) {
                                        pendingSeedLabel = "${step.id.uppercase(Locale.US)} ✓"
                                        pendingArmTurnGate = true
                                    }
                                } else {
                                    clearSurfaceTracker()
                                }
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
                .setTitle("CameraX + 5 FPS MediaPipe Diagnostics")
                .setView(sv)
                .setPositiveButton("OK", null)
                .setNeutralButton("Clear") { _, _ -> debugLog.clear() }
                .show()
        }
    }

    // =========================================================================
    // 60 FPS VISUAL GUIDANCE OVERLAY
    // =========================================================================
    enum class BoxVisualState { SEARCHING, ADJUST, TOO_CLOSE, LOCKED }
    enum class DistanceState { SEARCHING, TOO_FAR, OPTIMAL, OPTICAL_FLOOR, TOO_CLOSE }
    enum class SurfaceTrackState { INACTIVE, TRACKING, EDGE_REACHED, ROTATED_OUT_OF_VIEW, SPARSE_TEXTURE }

    inner class CaptureHudOverlayView(context: Context) : View(context) {

        private var sSessionLocked = false
        private var sStationaryMode = true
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
        private var sCaliperFrac = 0.54f
        private var sDominantFill = 0f
        private var sFillZoneMin = 0.68f
        private var sFillZoneMax = 1.00f
        private var sDistState = DistanceState.SEARCHING
        private var sLimitingAxis = "W/H"
        private var sFocusLabel = "AF"
        private var sAfSharp = true
        private var sTrackState = SurfaceTrackState.INACTIVE
        private var sMarkerLabel = "FRONT ✓"
        private var sMarkerX = 0f
        private var sMarkerY = 0f
        private var sOriginX = 0f
        private var sOriginY = 0f
        private var sSlideProgress = 0f
        private var sAwaitingTurn = false
        private var sHandActive = false
        private var sHandClear = true
        private var sHandLandmarks: List<FloatArray> = emptyList()
        private var sAllReady = false
        private var sDwellProgress = 0f
        private var sCountdownSec = 0

        private val handBones = intArrayOf(
            0, 1, 1, 2, 2, 3, 3, 4,
            0, 5, 5, 6, 6, 7, 7, 8,
            5, 9, 9, 10, 10, 11, 11, 12,
            9, 13, 13, 14, 14, 15, 15, 16,
            13, 17, 0, 17, 17, 18, 18, 19, 19, 20
        )

        private val greenColor = Color.parseColor("#3FB950")
        private val goldColor = Color.parseColor("#E3B341")
        private val redColor = Color.parseColor("#F85149")
        private val blueColor = Color.parseColor("#58A6FF")
        private val purpleColor = Color.parseColor("#D2A8FF")

        private val handBonePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(190, 227, 179, 65)
            style = Paint.Style.STROKE
            strokeWidth = 4f
            strokeCap = Paint.Cap.ROUND
        }

        private val handJointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.parseColor("#F2CC60")
            style = Paint.Style.FILL
        }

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

        private val meterLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 18f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
        }

        private val markerTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 23f
            typeface = Typeface.DEFAULT_BOLD
            textAlign = Paint.Align.CENTER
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
        private val meterTrackRect = RectF()
        private val meterZoneRect = RectF()
        private val meterFillRect = RectF()

        fun updateHudState(
            sessionLocked: Boolean,
            stationaryMode: Boolean,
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
            dominantFill: Float,
            fillZoneMin: Float,
            fillZoneMax: Float,
            distState: DistanceState,
            limitingAxis: String,
            focusLabel: String,
            afSharp: Boolean,
            trackState: SurfaceTrackState,
            markerLabel: String,
            markerX: Float,
            markerY: Float,
            originX: Float,
            originY: Float,
            slideProgress: Float,
            awaitingTurn: Boolean,
            handActive: Boolean,
            handClear: Boolean,
            handLandmarks: List<FloatArray>,
            allReady: Boolean,
            dwellProgress: Float,
            countdownSec: Int
        ) {
            sSessionLocked = sessionLocked
            sStationaryMode = stationaryMode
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
            sDominantFill = dominantFill
            sFillZoneMin = fillZoneMin
            sFillZoneMax = fillZoneMax
            sDistState = distState
            sLimitingAxis = limitingAxis
            sFocusLabel = focusLabel
            sAfSharp = afSharp
            sTrackState = trackState
            sMarkerLabel = markerLabel
            sMarkerX = markerX
            sMarkerY = markerY
            sOriginX = originX
            sOriginY = originY
            sSlideProgress = slideProgress
            sAwaitingTurn = awaitingTurn
            sHandActive = handActive
            sHandClear = handClear
            sHandLandmarks = handLandmarks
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

            if (sShowCalipers) {
                val halfH = (h * sCaliperFrac) * 0.5f
                val topY = (cy - halfH).coerceAtLeast(h * 0.14f)
                val botY = (cy + halfH).coerceAtMost(h * 0.84f)
                val leftX = w * 0.16f
                val rightX = w * 0.90f

                canvas.drawLine(leftX, topY, rightX, topY, caliperPaint)
                canvas.drawLine(leftX, botY, rightX, botY, caliperPaint)
                canvas.drawText("MATCH TOP", rightX, topY - 10f, caliperLabelPaint)
                canvas.drawText("MATCH BASE", rightX, botY + 24f, caliperLabelPaint)
            }

            if (sHasBox) {
                val color = when {
                    !isMlGatingEnabled -> Color.argb(110, 180, 195, 210)
                    sBoxState == BoxVisualState.TOO_CLOSE -> redColor
                    sBoxState == BoxVisualState.LOCKED -> greenColor
                    else -> goldColor
                }
                drawCornerBrackets(canvas, sBox, color)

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

            if (sStationaryMode && sHandLandmarks.isNotEmpty()) {
                drawDetectedHands(canvas)
            }

            if (sSessionLocked && sStationaryMode && !sTopMode && sTrackState != SurfaceTrackState.INACTIVE) {
                drawSurfaceSlideMarker(canvas, w, h)
            }

            drawDistanceFillMeter(canvas, h, cy)

            if (sSessionLocked && !sTopMode) {
                if (sStationaryMode) {
                    drawStationaryTurnRibbon(canvas, w, h)
                } else {
                    drawCardinalCompassTape(canvas, w, h)
                }
            }

            val reticleR = 68f
            val shakeExtraR = (1f - sStillnessFrac) * 44f
            stillnessPaint.color = if (sStillOk) {
                Color.argb(150, 63, 185, 80)
            } else {
                Color.argb(140, 227, 179, 65)
            }
            canvas.drawCircle(cx, cy, reticleR + shakeExtraR, stillnessPaint)

            reticlePaint.color = if (sAllReady) greenColor else Color.argb(155, 255, 255, 255)
            reticlePaint.strokeWidth = if (sAllReady) 4.5f else 3.0f
            canvas.drawCircle(cx, cy, reticleR, reticlePaint)

            if (sTopMode) {
                canvas.drawCircle(cx, cy, 18f, reticlePaint)
                val maxBubbleShift = reticleR - 14f
                val bx = cx + (sUpScreenX * 2.2f).coerceIn(-1f, 1f) * maxBubbleShift
                val by = cy - (sUpScreenY * 2.2f).coerceIn(-1f, 1f) * maxBubbleShift
                bubbleFillPaint.color = if (sLevelOk) greenColor else goldColor
                canvas.drawCircle(bx, by, 14f, bubbleFillPaint)

                if (!sStationaryMode) {
                    val hdgRad = Math.toRadians(sYawErrDeg.toDouble()).toFloat()
                    val tx = cx + sin(hdgRad) * (reticleR + 14f)
                    val ty = cy - cos(hdgRad) * (reticleR + 14f)
                    bubbleFillPaint.color = if (sYawOk) greenColor else redColor
                    canvas.drawCircle(tx, ty, 8f, bubbleFillPaint)
                }
            } else {
                canvas.drawLine(cx - reticleR - 22f, cy, cx - reticleR - 6f, cy, reticlePaint)
                canvas.drawLine(cx + reticleR + 6f, cy, cx + reticleR + 22f, cy, reticlePaint)
                canvas.drawCircle(cx, cy, 7f, reticlePaint)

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

        private fun drawDetectedHands(canvas: Canvas) {
            for (pts in sHandLandmarks) {
                if (pts.size < 42) continue
                var i = 0
                while (i < handBones.size) {
                    val a = handBones[i] * 2
                    val b = handBones[i + 1] * 2
                    canvas.drawLine(pts[a], pts[a + 1], pts[b], pts[b + 1], handBonePaint)
                    i += 2
                }
                for (j in 0 until 21) {
                    canvas.drawCircle(pts[j * 2], pts[j * 2 + 1], 6f, handJointPaint)
                }
            }
        }

        private fun drawSurfaceSlideMarker(canvas: Canvas, screenW: Float, screenH: Float) {
            if (sTrackState != SurfaceTrackState.TRACKING && sTrackState != SurfaceTrackState.EDGE_REACHED) return

            val mx = sMarkerX.coerceIn(70f, screenW - 70f)
            val my = sMarkerY.coerceIn(screenH * 0.16f, screenH * 0.82f)
            val badgeColor = if (sTrackState == SurfaceTrackState.EDGE_REACHED) greenColor else purpleColor

            val slideDist = hypot(mx - sOriginX, my - sOriginY)
            if (slideDist > 12f) {
                guideLinePaint.color = Color.argb(175, Color.red(badgeColor), Color.green(badgeColor), Color.blue(badgeColor))
                canvas.drawLine(sOriginX, sOriginY, mx, my, guideLinePaint)
                bubbleFillPaint.color = Color.argb(135, 255, 255, 255)
                canvas.drawCircle(sOriginX, sOriginY, 6f, bubbleFillPaint)
            }

            bubbleFillPaint.color = badgeColor
            canvas.drawCircle(mx, my, 10f, bubbleFillPaint)
            reticlePaint.color = Color.WHITE
            reticlePaint.strokeWidth = 2.5f
            canvas.drawCircle(mx, my, 10f, reticlePaint)

            val label = if (sTrackState == SurfaceTrackState.EDGE_REACHED) "$sMarkerLabel (90°)" else sMarkerLabel
            val pillW = (markerTextPaint.measureText(label) + 32f).coerceAtLeast(126f)
            val pillH = 42f
            val pillLeft = (mx - pillW * 0.5f).coerceIn(16f, screenW - pillW - 16f)
            val pillBottom = my - 18f
            val pillTop = pillBottom - pillH
            badgeRect.set(pillLeft, pillTop, pillLeft + pillW, pillBottom)

            canvas.drawRoundRect(badgeRect, 14f, 14f, badgeBgPaint)
            badgeBorderPaint.color = badgeColor
            canvas.drawRoundRect(badgeRect, 14f, 14f, badgeBorderPaint)

            markerTextPaint.color = badgeColor
            val ty = badgeRect.centerY() - (markerTextPaint.descent() + markerTextPaint.ascent()) * 0.5f
            canvas.drawText(label, badgeRect.centerX(), ty, markerTextPaint)
        }

        private fun drawStationaryTurnRibbon(canvas: Canvas, screenW: Float, screenH: Float) {
            val tapeW = screenW * 0.68f
            val tapeH = 48f
            val left = (screenW - tapeW) * 0.5f
            val top = screenH * 0.165f
            tapeRect.set(left, top, left + tapeW, top + tapeH)

            val accent = when {
                sHandActive -> goldColor
                !sAwaitingTurn && sHandClear -> greenColor
                else -> purpleColor
            }

            canvas.drawRoundRect(tapeRect, 14f, 14f, tapeBgPaint)
            badgeBorderPaint.color = accent
            canvas.drawRoundRect(tapeRect, 14f, 14f, badgeBorderPaint)

            if (sTrackState == SurfaceTrackState.TRACKING || sTrackState == SurfaceTrackState.EDGE_REACHED) {
                val fillW = (sSlideProgress.coerceIn(0f, 1f) * tapeW)
                boxFillPaint.color = Color.argb(55, Color.red(accent), Color.green(accent), Color.blue(accent))
                meterFillRect.set(tapeRect.left, tapeRect.top, tapeRect.left + fillW, tapeRect.bottom)
                canvas.drawRoundRect(meterFillRect, 14f, 14f, boxFillPaint)
            }

            val text = when {
                sHandActive -> "✋ HAND IN FRAME — TURN & CLEAR"
                !sAwaitingTurn && sHandClear -> "✓ STATIONARY READY · HANDS CLEAR"
                !sHandClear -> "SETTLING AFTER HAND CLEAR..."
                sTrackState == SurfaceTrackState.ROTATED_OUT_OF_VIEW -> "✓ [$sMarkerLabel] PAST EDGE — READY"
                sTrackState == SurfaceTrackState.EDGE_REACHED -> "✓ ~90° REACHED — REMOVE HAND"
                sTrackState == SurfaceTrackState.SPARSE_TEXTURE -> "SPARSE TEXTURE · TURN ~90° & CLEAR"
                sTrackState == SurfaceTrackState.TRACKING -> "SLIDE [$sMarkerLabel] TO EDGE (${(sSlideProgress * 100).roundToInt().coerceAtMost(100)}%)"
                else -> "ROTATE ASSET ~90° & REMOVE HAND"
            }

            tapeTextPaint.color = accent
            val ty = tapeRect.centerY() - (tapeTextPaint.descent() + tapeTextPaint.ascent()) * 0.5f
            canvas.drawText(text, tapeRect.centerX(), ty, tapeTextPaint)
        }

        private fun drawDistanceFillMeter(canvas: Canvas, screenH: Float, cy: Float) {
            val barH = (screenH * 0.24f).coerceIn(220f, 360f)
            val barW = 18f
            val centerX = 48f
            val top = cy - barH * 0.5f
            val bottom = cy + barH * 0.5f
            val maxGaugeScale = 1.25f

            badgeRect.set(centerX - 36f, top - 44f, centerX + 36f, bottom + 56f)
            canvas.drawRoundRect(badgeRect, 14f, 14f, tapeBgPaint)

            meterTrackRect.set(centerX - barW * 0.5f, top, centerX + barW * 0.5f, bottom)
            boxFillPaint.color = Color.argb(120, 48, 54, 61)
            canvas.drawRoundRect(meterTrackRect, 9f, 9f, boxFillPaint)

            val zoneTopY = bottom - (sFillZoneMax / maxGaugeScale).coerceIn(0f, 1f) * barH
            val zoneBotY = bottom - (sFillZoneMin / maxGaugeScale).coerceIn(0f, 1f) * barH
            meterZoneRect.set(meterTrackRect.left, zoneTopY, meterTrackRect.right, zoneBotY)
            boxFillPaint.color = Color.argb(95, 63, 185, 80)
            canvas.drawRect(meterZoneRect, boxFillPaint)

            val fillColor = when (sDistState) {
                DistanceState.OPTIMAL, DistanceState.OPTICAL_FLOOR -> greenColor
                DistanceState.TOO_CLOSE -> redColor
                DistanceState.TOO_FAR -> goldColor
                DistanceState.SEARCHING -> blueColor
            }
            val clampedFill = (sDominantFill / maxGaugeScale).coerceIn(0f, 1f)
            val fillY = bottom - clampedFill * barH
            if (sHasBox) {
                meterFillRect.set(meterTrackRect.left, fillY, meterTrackRect.right, bottom)
                boxFillPaint.color = fillColor
                canvas.drawRoundRect(meterFillRect, 9f, 9f, boxFillPaint)

                horizonPaint.color = Color.WHITE
                canvas.drawLine(meterTrackRect.left - 7f, fillY, meterTrackRect.right + 7f, fillY, horizonPaint)
            }

            meterLabelPaint.color = fillColor
            val topTxt = if (sHasBox) "${sLimitingAxis} ${(sDominantFill * 100f).roundToInt()}%" else "FILL"
            canvas.drawText(topTxt, centerX, top - 16f, meterLabelPaint)

            meterLabelPaint.color = if (sAfSharp) Color.parseColor("#E6EDF3") else goldColor
            canvas.drawText(sFocusLabel, centerX, bottom + 22f, meterLabelPaint)

            bubbleFillPaint.color = if (sAfSharp) greenColor else goldColor
            canvas.drawCircle(centerX - 18f, bottom + 40f, 5.5f, bubbleFillPaint)
            meterLabelPaint.color = if (sAfSharp) greenColor else goldColor
            canvas.drawText(if (sAfSharp) "AF" else "...", centerX + 6f, bottom + 46f, meterLabelPaint)
        }

        private fun drawCornerBrackets(canvas: Canvas, r: RectF, color: Int) {
            val cornerLen = min(r.width(), r.height()).coerceAtLeast(60f) * 0.22f
            val clampedLen = cornerLen.coerceIn(22f, 64f)

            boxFillPaint.color = Color.argb(22, Color.red(color), Color.green(color), Color.blue(color))
            canvas.drawRoundRect(r, 12f, 12f, boxFillPaint)

            bracketGlowPaint.color = Color.argb(70, Color.red(color), Color.green(color), Color.blue(color))
            bracketPaint.color = color

            fun strokeCorner(p: Paint) {
                canvas.drawLine(r.left, r.top, r.left + clampedLen, r.top, p)
                canvas.drawLine(r.left, r.top, r.left, r.top + clampedLen, p)
                canvas.drawLine(r.right, r.top, r.right - clampedLen, r.top, p)
                canvas.drawLine(r.right, r.top, r.right, r.top + clampedLen, p)
                canvas.drawLine(r.left, r.bottom, r.left + clampedLen, r.bottom, p)
                canvas.drawLine(r.left, r.bottom, r.left, r.bottom - clampedLen, p)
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
            val pxPerDeg = tapeW / 90f

            canvas.save()
            canvas.clipRect(tapeRect)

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

            horizonPaint.color = if (sYawOk) greenColor else Color.WHITE
            canvas.drawLine(cx, tapeRect.top + 2f, cx, tapeRect.bottom - 2f, horizonPaint)
            canvas.restore()
        }
    }
}
