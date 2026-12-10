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
    private lateinit var squareToggleBtn: TextView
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

    private val debugLog = StringBuilder("App Initialized (CameraX + Sobel Edge-Squaring + 5 FPS MediaPipe Hands)\n")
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
    @Volatile private var isStationaryMode = true
    @Volatile private var isSquareAssistEnabled = true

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
    // SOBEL + HOUGH EDGE-SQUARING DETECTOR & MEDIAPIPE HAND STATE
    // =========================================================
    private val trackerLock = Any()
    private val lumaW = 160
    private val lumaH = 212
    private var currLuma = ByteArray(lumaW * lumaH)
    private var refSnapLuma = ByteArray(lumaW * lumaH)
    private var hasRefSnapLuma = false

    // Precomputed Hough trig tables for -22°..+22° (45 bins, 1° step)
    private val houghMinDeg = -22
    private val houghAngleCount = 45
    private val houghCos = FloatArray(houghAngleCount) { idx ->
        cos(Math.toRadians((houghMinDeg + idx).toDouble())).toFloat()
    }
    private val houghSin = FloatArray(houghAngleCount) { idx ->
        sin(Math.toRadians((houghMinDeg + idx).toDouble())).toFloat()
    }

    private data class FittedEdge(
        val x0: Float,
        val y0: Float,
        val x1: Float,
        val y1: Float,
        val slope: Float,
        val intercept: Float,
        val thetaDeg: Float,
        val midY: Float,
        val strength: Float
    )

    // Shared Edge-Squaring & MediaPipe Hand state (guarded by trackerLock)
    private var pendingArmTurnGate = false
    private var tAwaitingTurn = false
    private var tTurnDetected = false
    private var tIsHandActive = false
    private var tLastHandSeenMs = 0L
    private var tLastMpResultMs = 0L
    private val tHandLandmarksScreen = mutableListOf<FloatArray>()
    private val tSharedBox = RectF()
    private var tHasSharedBox = false

    private var tHasEdgeLock = false
    private var tLastEdgeSeenMs = 0L
    private var tSmoothSkewDeg = 0f
    private var tSmoothSymDiffFrac = 0f
    private var tHasBothEdges = false
    private var tHasBotEdge = false
    private var tHasTopEdge = false
    private val tBotEdgeScreen = FloatArray(4) // x0, y0, x1, y1
    private val tTopEdgeScreen = FloatArray(4) // x0, y0, x1, y1

    // =========================================================
    // CAPTURE SESSION & 3-SECOND ANTI-BLUR COUNTDOWN STATE
    // =========================================================
    @Volatile private var isSessionLocked = false
    private var frontHeadingRad = 0f
    @Volatile private var currentStepIdx = 0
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
    // SENSOR & CAMERAX + CAMERA2INTEROP + ML KIT + EDGE SQUARING PIPELINE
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

                    if (imageProxy.format == ImageFormat.YUV_420_888) {
                        // 1. Live Sobel + Hough Edge-Squaring & Turntable Turn Check (< 1ms on duplicated Y-plane)
                        processLumaSquaringAndTurn(imageProxy, rotDeg, imgW, imgH)

                        // 2. 5 FPS MediaPipe Hand Landmarker (Stationary Mode, strict single-frame backpressure)
                        if (isStationaryMode) {
                            val nowUp = SystemClock.uptimeMillis()
                            if (isMpInFlight.get() && (nowUp - lastMpDispatchMs) > 1500L) {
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
                    }

                    // 3. ML Kit Object Detection directly from MediaImage (closes imageProxy on completion)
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
                    "✓ CameraX + Edge-Squaring Active | MinFocus: $minCmStr (${String.format(Locale.US, "%.1f", minFocusD)}D, calib=$isLensFocusCalibrated)"
                )
            } catch (e: Exception) {
                Log.e("CameraInit", "Failed to bind CameraX", e)
                logDebug("❌ CameraX Bind Error: ${e.message}")
                Toast.makeText(this, "Camera initialization failed", Toast.LENGTH_LONG).show()
            }
        }, mainExecutor)
    }

    // =========================================================================
    // SOBEL + GRADIENT-GUIDED HOUGH EDGE-SQUARING & TRAPEZOID SYMMETRY ENGINE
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

    /**
     * Runs 3x3 Sobel + gradient-guided Hough voting + weighted least-squares line refinement
     * inside a horizontal strip of the asset bounding box to locate a straight top/base edge.
     */
    private fun fitHorizontalEdgeInStrip(
        luma: ByteArray,
        stripXMin: Int,
        stripXMax: Int,
        stripYMin: Int,
        stripYMax: Int,
        roiL: Float,
        roiR: Float,
        roiW: Float
    ): FittedEdge? {
        val x0i = stripXMin.coerceIn(1, lumaW - 2)
        val x1i = stripXMax.coerceIn(x0i, lumaW - 2)
        val y0i = stripYMin.coerceIn(1, lumaH - 2)
        val y1i = stripYMax.coerceIn(y0i, lumaH - 2)
        val stripW = x1i - x0i + 1
        val stripH = y1i - y0i + 1
        if (stripW < 16 || stripH < 5) return null

        val stripCx = (x0i + x1i) * 0.5f
        val stripCy = (y0i + y1i) * 0.5f

        val edgeX = ArrayList<Float>(180)
        val edgeY = ArrayList<Float>(180)
        val edgeW = ArrayList<Float>(180)
        val edgeThetaIdx = ArrayList<Int>(180)

        for (y in y0i..y1i) {
            val rPrev = (y - 1) * lumaW
            val rCurr = y * lumaW
            val rNext = (y + 1) * lumaW
            for (x in x0i..x1i) {
                val p00 = luma[rPrev + x - 1].toInt() and 0xFF
                val p01 = luma[rPrev + x].toInt() and 0xFF
                val p02 = luma[rPrev + x + 1].toInt() and 0xFF
                val p10 = luma[rCurr + x - 1].toInt() and 0xFF
                val p12 = luma[rCurr + x + 1].toInt() and 0xFF
                val p20 = luma[rNext + x - 1].toInt() and 0xFF
                val p21 = luma[rNext + x].toInt() and 0xFF
                val p22 = luma[rNext + x + 1].toInt() and 0xFF

                val gx = (-p00 + p02) + ((p12 - p10) shl 1) + (-p20 + p22)
                val gy = (-p00 - (p01 shl 1) - p02) + (p20 + (p21 shl 1) + p22)
                val absGy = abs(gy)
                val absGx = abs(gx)

                // Keep only strong near-horizontal edges (slope within ~±24°)
                if (absGy >= 46 && absGx <= (absGy * 0.46f)) {
                    val localDeg = Math.toDegrees(atan2((-gx).toDouble(), gy.toDouble())).toFloat()
                    // Normalize to [-90..+90] for bright-on-dark vs dark-on-bright invariance
                    val normDeg = when {
                        localDeg > 90f -> localDeg - 180f
                        localDeg < -90f -> localDeg + 180f
                        else -> localDeg
                    }
                    val tIdx = (normDeg.roundToInt() - houghMinDeg)
                    if (tIdx in 0 until houghAngleCount) {
                        edgeX.add(x.toFloat())
                        edgeY.add(y.toFloat())
                        edgeW.add(absGy.toFloat().coerceAtMost(420f))
                        edgeThetaIdx.add(tIdx)
                    }
                }
            }
        }

        val count = edgeX.size
        if (count < 14) return null

        // Gradient-guided Hough accumulator (only votes ±2° around each pixel's Sobel angle)
        val rhoScale = 1.5f
        val maxRho = hypot(stripW * 0.5f, stripH * 0.5f) + 3f
        val halfBins = ceil(maxRho / rhoScale).toInt() + 2
        val numRhoBins = halfBins * 2 + 1
        val accum = FloatArray(houghAngleCount * numRhoBins)

        var bestVote = 0f
        var bestT = houghAngleCount / 2
        var bestR = halfBins

        for (i in 0 until count) {
            val dx = edgeX[i] - stripCx
            val dy = edgeY[i] - stripCy
            val w = edgeW[i]
            val tCenter = edgeThetaIdx[i]
            val tStart = max(0, tCenter - 2)
            val tEnd = min(houghAngleCount - 1, tCenter + 2)

            for (t in tStart..tEnd) {
                val rho = -dx * houghSin[t] + dy * houghCos[t]
                val rBin = (round(rho / rhoScale).toInt() + halfBins).coerceIn(0, numRhoBins - 1)
                val idx = t * numRhoBins + rBin
                val newVal = accum[idx] + w
                accum[idx] = newVal
                if (newVal > bestVote) {
                    bestVote = newVal
                    bestT = t
                    bestR = rBin
                }
            }
        }

        if (bestVote < 700f) return null

        // Gather inliers within 2.0 px of the winning Hough line & run weighted least-squares fit
        val winSin = houghSin[bestT]
        val winCos = houghCos[bestT]
        val winRho = (bestR - halfBins) * rhoScale

        var sumW = 0f
        var sumWx = 0f
        var sumWy = 0f
        var inlierCount = 0
        var minInX = Float.MAX_VALUE
        var maxInX = -Float.MAX_VALUE

        for (i in 0 until count) {
            val dx = edgeX[i] - stripCx
            val dy = edgeY[i] - stripCy
            val rho = -dx * winSin + dy * winCos
            if (abs(rho - winRho) <= 2.1f) {
                val w = edgeW[i]
                val ex = edgeX[i]
                val ey = edgeY[i]
                sumW += w
                sumWx += w * ex
                sumWy += w * ey
                if (ex < minInX) minInX = ex
                if (ex > maxInX) maxInX = ex
                inlierCount++
            }
        }

        // Reject short curved arcs or noisy fragments
        val inlierSpan = maxInX - minInX
        if (inlierCount < 12 || inlierSpan < roiW * 0.36f || sumW < 1f) return null

        val meanX = sumWx / sumW
        val meanY = sumWy / sumW
        var sxx = 0f
        var sxy = 0f
        for (i in 0 until count) {
            val dx = edgeX[i] - stripCx
            val dy = edgeY[i] - stripCy
            val rho = -dx * winSin + dy * winCos
            if (abs(rho - winRho) <= 2.1f) {
                val w = edgeW[i]
                val ux = edgeX[i] - meanX
                val uy = edgeY[i] - meanY
                sxx += w * ux * ux
                sxy += w * ux * uy
            }
        }
        if (sxx < 12f) return null

        val slope = sxy / sxx
        if (abs(slope) > 0.45f) return null // exceeds ~±24°
        val intercept = meanY - slope * meanX

        // Measure linearity residual (reject curved cylinders/spheres whose rim bends away from a line)
        val invNorm = 1f / sqrt(1f + slope * slope)
        var residSum = 0f
        for (i in 0 until count) {
            val dx = edgeX[i] - stripCx
            val dy = edgeY[i] - stripCy
            val rho = -dx * winSin + dy * winCos
            if (abs(rho - winRho) <= 2.1f) {
                val dist = abs(edgeY[i] - (slope * edgeX[i] + intercept)) * invNorm
                residSum += edgeW[i] * dist
            }
        }
        val meanResid = residSum / sumW
        if (meanResid > 1.65f) return null

        val drawX0 = (roiL + roiW * 0.03f).coerceIn(1f, lumaW - 2f)
        val drawX1 = (roiR - roiW * 0.03f).coerceIn(drawX0 + 4f, lumaW - 2f)
        val drawY0 = (slope * drawX0 + intercept).coerceIn(1f, lumaH - 2f)
        val drawY1 = (slope * drawX1 + intercept).coerceIn(1f, lumaH - 2f)
        val thetaDeg = Math.toDegrees(atan(slope.toDouble())).toFloat()
        val midY = (drawY0 + drawY1) * 0.5f

        return FittedEdge(
            x0 = drawX0,
            y0 = drawY0,
            x1 = drawX1,
            y1 = drawY1,
            slope = slope,
            intercept = intercept,
            thetaDeg = thetaDeg,
            midY = midY,
            strength = inlierSpan / roiW.coerceAtLeast(1f)
        )
    }

    private fun processLumaSquaringAndTurn(imageProxy: ImageProxy, rotDeg: Int, imgW: Float, imgH: Float) {
        val viewW = cachedViewW
        val viewH = cachedViewH
        if (viewW <= 0f || viewH <= 0f || imgW <= 0f || imgH <= 0f) return

        val stepIdx = currentStepIdx.coerceAtMost(sequence.lastIndex)
        val isTopShot = isSessionLocked && sequence[stepIdx].isTopOverhead

        val boxCopy = RectF()
        val hasBox: Boolean
        val handActiveNow: Boolean
        val needArmTurn: Boolean
        val awaitingTurnNow: Boolean
        val turnAlreadyDetected: Boolean
        val lastHandMs: Long

        synchronized(trackerLock) {
            hasBox = tHasSharedBox
            if (hasBox) boxCopy.set(tSharedBox)
            handActiveNow = tIsHandActive
            needArmTurn = pendingArmTurnGate
            awaitingTurnNow = tAwaitingTurn
            turnAlreadyDetected = tTurnDetected
            lastHandMs = tLastHandSeenMs
        }

        val runSquaring = isSquareAssistEnabled && !isTopShot && hasBox && !handActiveNow
        val runTurnBackup = isStationaryMode && (needArmTurn || (awaitingTurnNow && !turnAlreadyDetected))
        if (!runSquaring && !runTurnBackup) return

        val now = System.currentTimeMillis()
        extractUprightLuma(imageProxy, rotDeg, currLuma)

        val scale = max(viewW / imgW, viewH / imgH)
        val offsetX = (viewW - imgW * scale) * 0.5f
        val offsetY = (viewH - imgH * scale) * 0.5f

        fun screenToLumaX(sx: Float): Float = (((sx - offsetX) / scale) / imgW) * lumaW
        fun screenToLumaY(sy: Float): Float = (((sy - offsetY) / scale) / imgH) * lumaH
        fun lumaToScreenX(lx: Float): Float = ((lx / lumaW) * imgW) * scale + offsetX
        fun lumaToScreenY(ly: Float): Float = ((ly / lumaH) * imgH) * scale + offsetY

        val roiL: Float
        val roiT: Float
        val roiR: Float
        val roiB: Float
        if (hasBox && boxCopy.width() > 36f && boxCopy.height() > 36f) {
            roiL = screenToLumaX(boxCopy.left).coerceIn(2f, lumaW - 3f)
            roiT = screenToLumaY(boxCopy.top).coerceIn(2f, lumaH - 3f)
            roiR = screenToLumaX(boxCopy.right).coerceIn(roiL + 12f, lumaW - 2f)
            roiB = screenToLumaY(boxCopy.bottom).coerceIn(roiT + 12f, lumaH - 2f)
        } else {
            roiL = lumaW * 0.27f
            roiR = lumaW * 0.73f
            roiT = lumaH * 0.27f
            roiB = lumaH * 0.73f
        }
        val roiW = (roiR - roiL).coerceAtLeast(12f)
        val roiH = (roiB - roiT).coerceAtLeast(12f)

        // 1. Arm or evaluate brightness-normalized turntable turn backup (Stationary Mode)
        if (needArmTurn) {
            System.arraycopy(currLuma, 0, refSnapLuma, 0, currLuma.size)
            hasRefSnapLuma = true
            synchronized(trackerLock) {
                pendingArmTurnGate = false
                tAwaitingTurn = true
                tTurnDetected = false
                tHasEdgeLock = false
                tHasBotEdge = false
                tHasTopEdge = false
            }
        } else if (awaitingTurnNow && !turnAlreadyDetected && !handActiveNow && hasRefSnapLuma &&
            smoothGyroRadPerSec < 0.18f && (now - lastHandMs) > 350L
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
                    synchronized(trackerLock) { tTurnDetected = true }
                }
            }
        }

        // 2. Sobel + Hough Edge-Squaring & Trapezoid Symmetry Check (All Side Views)
        if (runSquaring && roiW >= 24f && roiH >= 24f) {
            val stripXMin = (roiL + roiW * 0.05f).roundToInt()
            val stripXMax = (roiR - roiW * 0.05f).roundToInt()

            val botEdge = fitHorizontalEdgeInStrip(
                luma = currLuma,
                stripXMin = stripXMin,
                stripXMax = stripXMax,
                stripYMin = (roiB - roiH * 0.18f).roundToInt(),
                stripYMax = (roiB + roiH * 0.07f).roundToInt(),
                roiL = roiL,
                roiR = roiR,
                roiW = roiW
            )

            val topEdge = fitHorizontalEdgeInStrip(
                luma = currLuma,
                stripXMin = stripXMin,
                stripXMax = stripXMax,
                stripYMin = (roiT - roiH * 0.07f).roundToInt(),
                stripYMax = (roiT + roiH * 0.18f).roundToInt(),
                roiL = roiL,
                roiR = roiR,
                roiW = roiW
            )

            if (botEdge != null || topEdge != null) {
                val horizonY = lumaH * 0.5f
                val rollComp = liveRollDeg

                // Combine horizon-compensated yaw skew (+ = right side closer, - = left side closer)
                var weightedSkew = 0f
                var weightTotal = 0f

                if (botEdge != null) {
                    val compDeg = botEdge.thetaDeg - rollComp
                    val signFactor = if (botEdge.midY >= horizonY) 1f else -1f
                    val distFromHorizon = abs(botEdge.midY - horizonY)
                    val w = ((distFromHorizon / (lumaH * 0.22f)).coerceIn(0.25f, 1.0f)) * botEdge.strength * 1.15f
                    weightedSkew += (compDeg * signFactor) * w
                    weightTotal += w
                }

                if (topEdge != null) {
                    val compDeg = topEdge.thetaDeg - rollComp
                    val signFactor = if (topEdge.midY >= horizonY) 1f else -1f
                    val distFromHorizon = abs(topEdge.midY - horizonY)
                    val w = ((distFromHorizon / (lumaH * 0.22f)).coerceIn(0.25f, 1.0f)) * topEdge.strength
                    weightedSkew += (compDeg * signFactor) * w
                    weightTotal += w
                }

                val rawYawSkew = if (weightTotal > 0f) weightedSkew / weightTotal else 0f

                // Left-vs-Right trapezoid height symmetry when both top & bottom edges lock
                var symDiff = 0f
                val hasBoth = (botEdge != null && topEdge != null)
                if (hasBoth) {
                    val lx = roiL + roiW * 0.15f
                    val rx = roiR - roiW * 0.15f
                    val hLeft = ((botEdge!!.slope * lx + botEdge.intercept) - (topEdge!!.slope * lx + topEdge.intercept)).coerceAtLeast(4f)
                    val hRight = ((botEdge.slope * rx + botEdge.intercept) - (topEdge.slope * rx + topEdge.intercept)).coerceAtLeast(4f)
                    symDiff = (hRight - hLeft) / max(hLeft, hRight)
                }

                synchronized(trackerLock) {
                    val fresh = !tHasEdgeLock || (now - tLastEdgeSeenMs) > 450L
                    val aSkew = if (fresh) 1.0f else 0.28f
                    val aPts = if (fresh) 1.0f else 0.36f

                    tSmoothSkewDeg += aSkew * (rawYawSkew - tSmoothSkewDeg)
                    tSmoothSymDiffFrac += aSkew * (symDiff - tSmoothSymDiffFrac)
                    tHasBothEdges = hasBoth
                    tHasEdgeLock = true
                    tLastEdgeSeenMs = now

                    if (botEdge != null) {
                        val sx0 = lumaToScreenX(botEdge.x0)
                        val sy0 = lumaToScreenY(botEdge.y0)
                        val sx1 = lumaToScreenX(botEdge.x1)
                        val sy1 = lumaToScreenY(botEdge.y1)
                        val aB = if (!tHasBotEdge || fresh) 1.0f else aPts
                        tBotEdgeScreen[0] += aB * (sx0 - tBotEdgeScreen[0])
                        tBotEdgeScreen[1] += aB * (sy0 - tBotEdgeScreen[1])
                        tBotEdgeScreen[2] += aB * (sx1 - tBotEdgeScreen[2])
                        tBotEdgeScreen[3] += aB * (sy1 - tBotEdgeScreen[3])
                        tHasBotEdge = true
                    } else {
                        tHasBotEdge = false
                    }

                    if (topEdge != null) {
                        val sx0 = lumaToScreenX(topEdge.x0)
                        val sy0 = lumaToScreenY(topEdge.y0)
                        val sx1 = lumaToScreenX(topEdge.x1)
                        val sy1 = lumaToScreenY(topEdge.y1)
                        val aT = if (!tHasTopEdge || fresh) 1.0f else aPts
                        tTopEdgeScreen[0] += aT * (sx0 - tTopEdgeScreen[0])
                        tTopEdgeScreen[1] += aT * (sy0 - tTopEdgeScreen[1])
                        tTopEdgeScreen[2] += aT * (sx1 - tTopEdgeScreen[2])
                        tTopEdgeScreen[3] += aT * (sy1 - tTopEdgeScreen[3])
                        tHasTopEdge = true
                    } else {
                        tHasTopEdge = false
                    }
                }
            }
        }
    }

    private fun clearStationaryAndEdgeState() {
        synchronized(trackerLock) {
            pendingArmTurnGate = false
            tAwaitingTurn = false
            tTurnDetected = false
            tIsHandActive = false
            tHandLandmarksScreen.clear()
            hasRefSnapLuma = false
            tHasEdgeLock = false
            tHasBotEdge = false
            tHasTopEdge = false
            tSmoothSkewDeg = 0f
            tSmoothSymDiffFrac = 0f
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
    // TOP-RIGHT TELEMETRY CONTROLS: FLASH, ML, SPIN/ORBIT, SQUARE, RE-ZERO
    // =========================================================================
    private fun setupTelemetryButtons() {
        val density = resources.displayMetrics.density
        val padH = (8 * density).roundToInt()
        val padV = (4 * density).roundToInt()
        val gapPx = (4 * density).roundToInt()

        torchToggleBtn = TextView(this).apply {
            textSize = 10f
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
            textSize = 10f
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
            textSize = 10f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                toggleCaptureMode()
            }
        }

        squareToggleBtn = TextView(this).apply {
            textSize = 10f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setPadding(padH, padV, padH, padV)
            isClickable = true
            isFocusable = true
            setOnClickListener {
                isSquareAssistEnabled = !isSquareAssistEnabled
                alignStartTime = null
                lastCountdownBeepSec = 0
                if (!isSquareAssistEnabled) {
                    synchronized(trackerLock) {
                        tHasEdgeLock = false
                        tHasBotEdge = false
                        tHasTopEdge = false
                    }
                }
                updateSquareButtonUI()
                Toast.makeText(
                    this@MainActivity,
                    if (isSquareAssistEnabled) "Dead-On Edge Squaring ON (auto-bypasses curved items)" else "Edge Squaring OFF",
                    Toast.LENGTH_SHORT
                ).show()
            }
        }

        resetSessionBtn = TextView(this).apply {
            text = "↺ RE-ZERO"
            textSize = 10f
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
            telemetryBox.addView(squareToggleBtn, lp(gapPx))
            telemetryBox.addView(resetSessionBtn, lp(gapPx))
        }

        updateTorchButtonUI()
        updateMlButtonUI()
        updateModeButtonUI()
        updateSquareButtonUI()
    }

    private fun toggleCaptureMode() {
        isStationaryMode = !isStationaryMode
        alignStartTime = null
        lastCountdownBeepSec = 0
        if (!isStationaryMode) {
            synchronized(trackerLock) {
                pendingArmTurnGate = false
                tAwaitingTurn = false
                tTurnDetected = false
                tIsHandActive = false
                tHandLandmarksScreen.clear()
            }
        }
        updateModeButtonUI()
        updateStartButtonLabel()
        Toast.makeText(
            this,
            if (isStationaryMode) {
                "Stationary Mode: 5 FPS MediaPipe hand-clear + Edge Squaring"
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

    private fun updateSquareButtonUI() {
        val density = resources.displayMetrics.density
        val bg = GradientDrawable().apply {
            cornerRadius = 8f * density
            if (isSquareAssistEnabled) {
                setColor(Color.parseColor("#0D2626"))
                setStroke((1.3f * density).roundToInt(), Color.parseColor("#39D353"))
            } else {
                setColor(Color.parseColor("#161B22"))
                setStroke((1f * density).roundToInt(), Color.parseColor("#30363D"))
            }
        }
        squareToggleBtn.background = bg
        squareToggleBtn.text = if (isSquareAssistEnabled) "📐 SQUARE: ON" else "SQUARE: OFF"
        squareToggleBtn.setTextColor(Color.parseColor(if (isSquareAssistEnabled) "#3FB950" else "#8B949E"))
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
        clearStationaryAndEdgeState()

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
            "✓ Session Started [${if (isStationaryMode) "SPIN" else "ORBIT"}] | Square=${isSquareAssistEnabled} | RefScale: ${(targetScaleHeightFrac * 100).roundToInt()}%"
        )
        Toast.makeText(
            this,
            if (isStationaryMode) "Stationary capture active — square face & hold steady" else "Front 0° locked — hold steady",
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
        clearStationaryAndEdgeState()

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
    // 60 FPS IMU + DUAL-AXIS FILL + FOCUS + MEDIAPIPE + EDGE-SQUARING LOOP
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
        val isHolding = alignStartTime != null

        val awaitingTurn: Boolean
        val turnDetected: Boolean
        val isHandClear: Boolean
        val handActiveNow: Boolean
        val handLandmarksSnapshot: List<FloatArray>

        val hasEdgeLock: Boolean
        val skewDeg: Float
        val symDiffFrac: Float
        val hasBothEdges: Boolean
        val hasBotEdge: Boolean
        val hasTopEdge: Boolean
        val botPts = FloatArray(4)
        val topPts = FloatArray(4)

        synchronized(trackerLock) {
            if (tIsHandActive && (now - tLastMpResultMs) > 900L) {
                tIsHandActive = false
                tHandLandmarksScreen.clear()
            }
            if (tHasEdgeLock && (now - tLastEdgeSeenMs) > 450L) {
                tHasEdgeLock = false
                tHasBotEdge = false
                tHasTopEdge = false
            }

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

            hasEdgeLock = tHasEdgeLock
            skewDeg = tSmoothSkewDeg
            symDiffFrac = tSmoothSymDiffFrac
            hasBothEdges = tHasBothEdges
            hasBotEdge = tHasBotEdge
            hasTopEdge = tHasTopEdge
            System.arraycopy(tBotEdgeScreen, 0, botPts, 0, 4)
            System.arraycopy(tTopEdgeScreen, 0, topPts, 0, 4)
        }

        // 1. Evaluate Dead-On Edge-Squaring State (Side Views Only)
        val skewTol = if (isHolding) 3.5f else 2.4f
        val symTol = if (isHolding) 0.12f else 0.085f
        val squareState: SquareState = when {
            !isSquareAssistEnabled || (isSessionLocked && step.isTopOverhead) || !hasTrackedObject -> SquareState.DISABLED
            !hasEdgeLock -> SquareState.NO_EDGE
            abs(skewDeg) <= skewTol && (!hasBothEdges || abs(symDiffFrac) <= symTol) -> SquareState.SQUARED
            else -> SquareState.SKEWED
        }
        // Auto-bypasses curved/smooth objects (NO_EDGE) so only detected flat-sided skew gates capture
        val isSquareOk = (squareState != SquareState.SKEWED)

        // 2. IMU Orientation & Stillness Errors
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

        // 3. Camera2 Optical Focus Distance & AF-Sharpness Gate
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

        // 4. Dynamic Dual-Axis Close-Up Fill & Matched-Scale Caliper Check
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
                (distState == DistanceState.OPTIMAL || distState == DistanceState.OPTICAL_FLOOR) && boxCentered && isSquareOk -> BoxVisualState.LOCKED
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
            isYawOk && isPitchRollOk && isStill && isAfSharp && isMlReady && isStationaryGateOk && isSquareOk

        // 5. 3-Second Anti-Blur Auto-Capture Countdown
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

        // 6. Push snapshot to 60 FPS Canvas HUD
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
            squareState = squareState,
            skewDeg = skewDeg,
            symDiffFrac = symDiffFrac,
            hasBotEdge = hasBotEdge,
            botEdgePts = botPts,
            hasTopEdge = hasTopEdge,
            topEdgePts = topPts,
            awaitingTurn = awaitingTurn,
            handActive = handActiveNow,
            handClear = isHandClear,
            handLandmarks = handLandmarksSnapshot,
            allReady = isReadyToCapture,
            dwellProgress = snapProgress,
            countdownSec = countdownSec
        )

        // 7. Update Text Telemetry at 10 Hz (or immediately on countdown tick)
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
                squareState = squareState,
                skewDeg = skewDeg,
                symDiffFrac = symDiffFrac,
                awaitingTurn = awaitingTurn,
                turnDetected = turnDetected,
                handActive = handActiveNow,
                isHandClear = isHandClear,
                countdownSec = countdownSec
            )
        }
    }

    private fun buildSkewPrompt(skewDeg: Float, symDiffFrac: Float): String {
        val dirSignal = if (abs(skewDeg) >= 1.2f) skewDeg else symDiffFrac * 45f
        val degStr = String.format(Locale.US, "%+.1f°", skewDeg)
        return if (isStationaryMode) {
            if (dirSignal > 0f) "↻ TURN FRONT RIGHT (SKEW $degStr)" else "↺ TURN FRONT LEFT (SKEW $degStr)"
        } else {
            if (dirSignal > 0f) "← STEP LEFT TO SQUARE (SKEW $degStr)" else "STEP RIGHT → TO SQUARE (SKEW $degStr)"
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
        squareState: SquareState,
        skewDeg: Float,
        symDiffFrac: Float,
        awaitingTurn: Boolean,
        turnDetected: Boolean,
        handActive: Boolean,
        isHandClear: Boolean,
        countdownSec: Int
    ) {
        if (isComplete) return

        val mlSummary = when {
            squareState == SquareState.SKEWED -> "SKEW:${String.format(Locale.US, "%+.1f°", skewDeg)}"
            squareState == SquareState.SQUARED -> "SQ:0° $focusLabel"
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
                squareState == SquareState.SKEWED -> {
                    setTextIfChanged(distIndicator, buildSkewPrompt(skewDeg, symDiffFrac), Color.parseColor("#E3B341"))
                    setTextIfChanged(normalIndicator, "ALIGN DETECTED EDGE FLUSH WITH BASE LINE", Color.parseColor("#58A6FF"))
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
                    val readyHeadline = if (squareState == SquareState.SQUARED) {
                        "✓ FACE SQUARED DEAD-ON & LEVEL"
                    } else if (distHint.isNotEmpty()) {
                        distHint
                    } else {
                        "✓ FRONT FRAMED & UPRIGHT LEVEL"
                    }
                    setTextIfChanged(distIndicator, readyHeadline, Color.parseColor("#3FB950"))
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
                squareState == SquareState.SKEWED -> "SKEW ${String.format(Locale.US, "%+.0f°", skewDeg)}"
                squareState == SquareState.SQUARED -> "SQUARED ✓"
                else -> "SPIN: READY"
            }
            setTextIfChanged(valDist, spinStatus)
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")
        } else {
            setTextIfChanged(valDist, "YAW: ${if (yawErrDeg >= 0f) "+" else ""}${yawErrDeg.roundToInt()}°")
            setTextIfChanged(valAlign, "P:${livePitchDeg.roundToInt()}° R:${liveRollDeg.roundToInt()}°")
        }

        if (countdownSec > 0) {
            setTextIfChanged(distIndicator, "✓ SQUARED & HANDS CLEAR — HOLD (${countdownSec}s)", Color.parseColor("#3FB950"))
            setTextIfChanged(normalIndicator, "CAPTURING FULL-RES SHARP PLATE IN $countdownSec...", Color.parseColor("#3FB950"))
            setTextIfChanged(centerIndicator, "DO NOT MOVE PHONE OR ASSET ($focusLabel)", Color.parseColor("#3FB950"))
            return
        }

        // Line 1: Turn / Orbit / Squaring Status
        if (isStationaryMode && !step.isTopOverhead) {
            when {
                handActive -> {
                    setTextIfChanged(distIndicator, "✋ HAND DETECTED — TURN ASSET & REMOVE HAND", Color.parseColor("#E3B341"))
                }
                awaitingTurn && !turnDetected -> {
                    setTextIfChanged(distIndicator, "ROTATE ASSET ~90° TO ${step.id.uppercase(Locale.US)}", Color.parseColor("#D2A8FF"))
                }
                awaitingTurn && turnDetected && !isHandClear -> {
                    setTextIfChanged(distIndicator, "✓ TURN DETECTED — SETTLING AFTER HAND CLEAR...", Color.parseColor("#E3B341"))
                }
                !isHandClear -> {
                    setTextIfChanged(distIndicator, "SETTLING AFTER HAND CLEARED...", Color.parseColor("#E3B341"))
                }
                squareState == SquareState.SKEWED -> {
                    setTextIfChanged(distIndicator, buildSkewPrompt(skewDeg, symDiffFrac), Color.parseColor("#E3B341"))
                }
                squareState == SquareState.SQUARED -> {
                    setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} SQUARED DEAD-ON", Color.parseColor("#3FB950"))
                }
                else -> {
                    setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} READY (HANDS CLEAR)", Color.parseColor("#3FB950"))
                }
            }
        } else {
            if (isStationaryMode && handActive) {
                setTextIfChanged(distIndicator, "✋ HAND DETECTED — REMOVE HAND FOR TOP SHOT", Color.parseColor("#E3B341"))
            } else if (!isYawOk) {
                if (step.isTopOverhead) {
                    val dir = if (yawErrDeg > 0f) "ROTATE PHONE RIGHT" else "ROTATE PHONE LEFT"
                    setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ALIGN TOP", Color.parseColor("#E3B341"))
                } else {
                    val dir = if (yawErrDeg < 0f) "ORBIT RIGHT →" else "← ORBIT LEFT"
                    setTextIfChanged(distIndicator, "$dir ${abs(yawErrDeg).roundToInt()}° TO ${step.id.uppercase(Locale.US)}", Color.parseColor("#F85149"))
                }
            } else if (squareState == SquareState.SKEWED) {
                setTextIfChanged(distIndicator, buildSkewPrompt(skewDeg, symDiffFrac), Color.parseColor("#E3B341"))
            } else if (squareState == SquareState.SQUARED) {
                setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} FACE SQUARED DEAD-ON", Color.parseColor("#3FB950"))
            } else {
                setTextIfChanged(distIndicator, "✓ ${step.id.uppercase(Locale.US)} ANGLE ALIGNED", Color.parseColor("#3FB950"))
            }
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

        // Line 3: Dual-Axis Fill + Focus + Stillness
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
                                clearStationaryAndEdgeState()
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
                                        pendingArmTurnGate = true
                                    }
                                } else {
                                    clearStationaryAndEdgeState()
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
                .setTitle("CameraX + Edge-Squaring Diagnostics")
                .setView(sv)
                .setPositiveButton("OK", null)
                .setNeutralButton("Clear") { _, _ -> debugLog.clear() }
                .show()
        }
    }

    // =========================================================================
    // 60 FPS VISUAL GUIDANCE OVERLAY
    // (ML Brackets, CameraX Reference Baseline + Live Sobel Edge Overlay,
    //  MediaPipe Hand Skeleton, Fill Meter, Compass / Turn Ribbon, Horizon)
    // =========================================================================
    enum class BoxVisualState { SEARCHING, ADJUST, TOO_CLOSE, LOCKED }
    enum class DistanceState { SEARCHING, TOO_FAR, OPTIMAL, OPTICAL_FLOOR, TOO_CLOSE }
    enum class SquareState { DISABLED, NO_EDGE, SKEWED, SQUARED }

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

        private var sSquareState = SquareState.DISABLED
        private var sSkewDeg = 0f
        private var sSymDiffFrac = 0f
        private var sHasBotEdge = false
        private val sBotEdgePts = FloatArray(4)
        private var sHasTopEdge = false
        private val sTopEdgePts = FloatArray(4)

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

        private val refBaseLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 3.2f
            strokeCap = Paint.Cap.ROUND
        }

        private val refBaseTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(175, 255, 255, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.2f
            strokeCap = Paint.Cap.ROUND
        }

        private val edgeGlowPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 14f
            strokeCap = Paint.Cap.ROUND
        }

        private val edgeCorePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = 5.5f
            strokeCap = Paint.Cap.ROUND
        }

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

        private val squarePillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 21f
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
            squareState: SquareState,
            skewDeg: Float,
            symDiffFrac: Float,
            hasBotEdge: Boolean,
            botEdgePts: FloatArray,
            hasTopEdge: Boolean,
            topEdgePts: FloatArray,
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
            sSquareState = squareState
            sSkewDeg = skewDeg
            sSymDiffFrac = symDiffFrac
            sHasBotEdge = hasBotEdge
            System.arraycopy(botEdgePts, 0, sBotEdgePts, 0, 4)
            sHasTopEdge = hasTopEdge
            System.arraycopy(topEdgePts, 0, sTopEdgePts, 0, 4)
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

            // 1. Matched-Scale Horizontal Calipers (Shots 1..4)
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

            // 2. Animated ML Kit Corner Target Brackets + Center-Pull Sightline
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

            // 3. CameraX Horizontal Reference Baseline + Live Sobel Edge-Squaring Overlay
            if (sHasBox && sSquareState != SquareState.DISABLED) {
                drawEdgeSquaringOverlay(canvas, w, h)
            }

            // 4. Live MediaPipe Hand Landmarks Skeleton
            if (sStationaryMode && sHandLandmarks.isNotEmpty()) {
                drawDetectedHands(canvas)
            }

            // 5. Live Vertical Distance-Fill & Lens-Focus Meter (Left Edge)
            drawDistanceFillMeter(canvas, h, cy)

            // 6. Top Guidance Bar: Stationary Status Ribbon (SPIN) or Compass Ribbon (ORBIT)
            if (sSessionLocked && !sTopMode) {
                if (sStationaryMode) {
                    drawStationaryStatusRibbon(canvas, w, h)
                } else {
                    drawCardinalCompassTape(canvas, w, h)
                }
            }

            // 7. Gyro Stillness Ring
            val reticleR = 68f
            val shakeExtraR = (1f - sStillnessFrac) * 44f
            stillnessPaint.color = if (sStillOk) {
                Color.argb(150, 63, 185, 80)
            } else {
                Color.argb(140, 227, 179, 65)
            }
            canvas.drawCircle(cx, cy, reticleR + shakeExtraR, stillnessPaint)

            // 8. Center Bullseye + Dual-Axis Artificial Horizon (or 2D Top Bubble Level)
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

            // 9. 3-Second Anti-Blur Countdown Arc & Badge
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

        /**
         * Draws the dead-horizontal CameraX reference baseline anchored to the ML box bottom
         * plus the live Sobel-fitted base/top asset edges so flat-sided assets square dead-on.
         */
        private fun drawEdgeSquaringOverlay(canvas: Canvas, screenW: Float, screenH: Float) {
            val baseY = if (sHasBotEdge) {
                ((sBotEdgePts[1] + sBotEdgePts[3]) * 0.5f).coerceIn(screenH * 0.16f, screenH * 0.86f)
            } else {
                (sBox.bottom + 4f).coerceIn(screenH * 0.16f, screenH * 0.86f)
            }
            val lineLeft = (sBox.left - 24f).coerceAtLeast(94f)
            val lineRight = (sBox.right + 24f).coerceAtMost(screenW - 20f)
            if (lineRight - lineLeft < 40f) return

            val stateColor = when (sSquareState) {
                SquareState.SQUARED -> greenColor
                SquareState.SKEWED -> if (abs(sSkewDeg) > 6.5f) redColor else goldColor
                SquareState.NO_EDGE -> blueColor
                SquareState.DISABLED -> return
            }

            // Dead-horizontal reference baseline with end-caps and graduation ticks
            refBaseLinePaint.color = when (sSquareState) {
                SquareState.SQUARED -> Color.argb(220, 63, 185, 80)
                SquareState.SKEWED -> Color.argb(185, 255, 255, 255)
                else -> Color.argb(115, 88, 166, 255)
            }
            canvas.drawLine(lineLeft, baseY, lineRight, baseY, refBaseLinePaint)
            canvas.drawLine(lineLeft, baseY - 12f, lineLeft, baseY + 12f, refBaseLinePaint)
            canvas.drawLine(lineRight, baseY - 12f, lineRight, baseY + 12f, refBaseLinePaint)

            val span = lineRight - lineLeft
            val tickStep = (span / 6f).coerceAtLeast(24f)
            var tx = lineLeft + tickStep
            while (tx < lineRight - 10f) {
                canvas.drawLine(tx, baseY - 6f, tx, baseY + 6f, refBaseTickPaint)
                tx += tickStep
            }

            // Live Sobel-fitted bottom edge overlaid directly on the reference baseline
            if (sHasBotEdge) {
                edgeGlowPaint.color = Color.argb(85, Color.red(stateColor), Color.green(stateColor), Color.blue(stateColor))
                edgeCorePaint.color = stateColor
                canvas.drawLine(sBotEdgePts[0], sBotEdgePts[1], sBotEdgePts[2], sBotEdgePts[3], edgeGlowPaint)
                canvas.drawLine(sBotEdgePts[0], sBotEdgePts[1], sBotEdgePts[2], sBotEdgePts[3], edgeCorePaint)
            }

            // Live Sobel-fitted top edge + subtle horizontal top reference bar
            if (sHasTopEdge) {
                val topRefY = (sTopEdgePts[1] + sTopEdgePts[3]) * 0.5f
                refBaseLinePaint.color = Color.argb(95, 255, 255, 255)
                canvas.drawLine(sTopEdgePts[0] - 12f, topRefY, sTopEdgePts[2] + 12f, topRefY, refBaseLinePaint)

                edgeGlowPaint.color = Color.argb(65, Color.red(stateColor), Color.green(stateColor), Color.blue(stateColor))
                edgeCorePaint.color = stateColor
                canvas.drawLine(sTopEdgePts[0], sTopEdgePts[1], sTopEdgePts[2], sTopEdgePts[3], edgeGlowPaint)
                canvas.drawLine(sTopEdgePts[0], sTopEdgePts[1], sTopEdgePts[2], sTopEdgePts[3], edgeCorePaint)
            }

            // Compact alignment pill directly below the horizontal baseline
            val pillLabel = when (sSquareState) {
                SquareState.SQUARED -> "✓ SQUARED (${String.format(Locale.US, "%.1f°", abs(sSkewDeg))})"
                SquareState.SKEWED -> {
                    val arrow = if (sSkewDeg >= 0f) "↻" else "↺"
                    "$arrow SKEW ${String.format(Locale.US, "%+.1f°", sSkewDeg)}"
                }
                SquareState.NO_EDGE -> "CURVED · VISUAL BASE REF"
                SquareState.DISABLED -> ""
            }
            if (pillLabel.isNotEmpty()) {
                val pillW = (squarePillTextPaint.measureText(pillLabel) + 28f).coerceAtLeast(148f)
                val pillH = 36f
                val pillCx = (lineLeft + lineRight) * 0.5f
                val pillLeft = (pillCx - pillW * 0.5f).coerceIn(16f, screenW - pillW - 16f)
                val pillTop = (baseY + 14f).coerceAtMost(screenH * 0.84f)
                badgeRect.set(pillLeft, pillTop, pillLeft + pillW, pillTop + pillH)

                canvas.drawRoundRect(badgeRect, 12f, 12f, badgeBgPaint)
                badgeBorderPaint.color = stateColor
                canvas.drawRoundRect(badgeRect, 12f, 12f, badgeBorderPaint)

                squarePillTextPaint.color = stateColor
                val ty = badgeRect.centerY() - (squarePillTextPaint.descent() + squarePillTextPaint.ascent()) * 0.5f
                canvas.drawText(pillLabel, badgeRect.centerX(), ty, squarePillTextPaint)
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

        private fun drawStationaryStatusRibbon(canvas: Canvas, screenW: Float, screenH: Float) {
            val tapeW = screenW * 0.68f
            val tapeH = 48f
            val left = (screenW - tapeW) * 0.5f
            val top = screenH * 0.165f
            tapeRect.set(left, top, left + tapeW, top + tapeH)

            val accent = when {
                sHandActive -> goldColor
                sAwaitingTurn -> purpleColor
                !sHandClear -> goldColor
                sSquareState == SquareState.SKEWED -> goldColor
                else -> greenColor
            }

            canvas.drawRoundRect(tapeRect, 14f, 14f, tapeBgPaint)
            badgeBorderPaint.color = accent
            canvas.drawRoundRect(tapeRect, 14f, 14f, badgeBorderPaint)

            val text = when {
                sHandActive -> "✋ HAND IN FRAME — TURN & CLEAR"
                sAwaitingTurn -> "ROTATE ASSET ~90° & REMOVE HAND"
                !sHandClear -> "SETTLING AFTER HAND CLEAR..."
                sSquareState == SquareState.SKEWED -> "SQUARE FACE TO BASELINE (${String.format(Locale.US, "%+.1f°", sSkewDeg)})"
                sSquareState == SquareState.SQUARED -> "✓ FACE SQUARED · HANDS CLEAR"
                else -> "✓ STATIONARY READY · HANDS CLEAR"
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
