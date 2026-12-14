package com.huybik.speechlive

import android.Manifest
import android.app.Application
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LifecycleEventEffect
import com.huybik.speechlive.ui.Background
import com.huybik.speechlive.ui.MainScreen
import com.huybik.speechlive.ui.RecordingsScreen
import com.huybik.speechlive.ui.SettingsScreen
import com.huybik.speechlive.ui.SetupScreen
import com.huybik.speechlive.ui.SpeechLiveTheme
import com.huybik.speechlive.ui.Theme
import java.io.File

/**
 * The model store and the session live as long as the app's process, across activity restarts.
 * The NPU helper processes ([NpuService]) run only the engine.
 */
class App : Application() {
    lateinit var store: ModelStore
    lateinit var session: LiveSession

    override fun onCreate() {
        super.onCreate()
        if (getProcessName() != packageName) return
        store = ModelStore(this)
        session = LiveSession(this, applicationInfo.nativeLibraryDir)
    }
}

/**
 * Speech Live. Runs from the Mac, as the iPhone app's:
 *   adb shell am start -n com.huybik.speechlive/.MainActivity --es file NAME
 *     translates Android/data/com.huybik.speechlive/files/NAME once the model is ready;
 *   adb shell am start -n com.huybik.speechlive/.MainActivity --ez remote true
 *     keeps the screen on, and `adb shell am broadcast -a com.huybik.speechlive.start` (or `.stop`)
 *     starts and stops listening as taps on the button would.
 * Each turn and the session's summary go to the log: `adb logcat -s SpeechLive`.
 */
class MainActivity : ComponentActivity() {
    private val app get() = application as App
    private var launchFile by mutableStateOf<String?>(null)
    private var remote: BroadcastReceiver? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        handle(intent)
        setContent { Root() }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handle(intent)
    }

    private fun handle(intent: Intent) {
        intent.getStringExtra("file")?.let { launchFile = File(getExternalFilesDir(null), it).path }
        if (intent.getBooleanExtra("remote", false) && remote == null) {
            app.session.stayAwake = true
            val receiver = object : BroadcastReceiver() {
                override fun onReceive(context: Context, intent: Intent) {
                    val session = app.session
                    when (intent.action) {
                        START -> if (session.phase == LiveSession.Phase.Ready &&
                            checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                        ) session.toggle()
                        STOP -> session.stop()
                    }
                }
            }
            registerReceiver(receiver, IntentFilter().apply { addAction(START); addAction(STOP) }, RECEIVER_EXPORTED)
            remote = receiver
        }
    }

    override fun onDestroy() {
        remote?.let { unregisterReceiver(it) }
        super.onDestroy()
    }

    override fun onStop() {
        super.onStop()
        if (!isChangingConfigurations) app.session.leaveForeground()
    }

    @Composable
    private fun Root() {
        val store = app.store
        val session = app.session
        var showSettings by remember { mutableStateOf(false) }
        var showRecordings by remember { mutableStateOf(false) }
        var micDenied by remember { mutableStateOf(false) }
        val askMicrophone = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) session.toggle() else micDenied = true
        }
        val pickFile = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) session.translate(uri, displayName(uri))
        }
        LaunchedEffect(store.selectedName, store.models) { session.load(store.selected) }
        // A session that starts (a file decoded, a run from the Mac): Recordings would list its files while they are written.
        LaunchedEffect(session.isActive) { if (session.isActive) showRecordings = false }
        // The screen stays on through a download, the model's load, a session and runs from the Mac.
        val awake = store.isDownloading || session.phase == LiveSession.Phase.Loading || session.isActive || session.stayAwake
        LaunchedEffect(awake) {
            if (awake) window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        LifecycleEventEffect(Lifecycle.Event.ON_RESUME) { store.refresh() }  // a folder may have been copied in
        LaunchedEffect(session.phase, launchFile) {
            val file = launchFile
            if (file != null && session.phase == LiveSession.Phase.Ready) {
                launchFile = null
                session.translate(file)
            }
        }
        SpeechLiveTheme {
            Box(Modifier.fillMaxSize()) {
                Background()
                Box(Modifier.fillMaxSize().safeDrawingPadding()) {
                    if (store.models.isEmpty()) {
                        SetupScreen(store, session)
                    } else {
                        MainScreen(
                            session, onSettings = { showSettings = true },
                            onMicrophone = {
                                if (session.phase == LiveSession.Phase.Running ||
                                    checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                                ) {
                                    session.toggle()
                                } else {
                                    askMicrophone.launch(Manifest.permission.RECORD_AUDIO)
                                }
                            },
                            onRecordings = { showRecordings = true },
                        )
                    }
                }
                SheetOver(showSettings, { showSettings = false }) { SettingsScreen(store, session) { showSettings = false } }
                SheetOver(showRecordings, { showRecordings = false }) {
                    RecordingsScreen(session, onPickFile = { pickFile.launch(arrayOf("audio/*")) }) { showRecordings = false }
                }
            }
            if (micDenied) {
                AlertDialog(
                    onDismissRequest = { micDenied = false },
                    title = { Text("Microphone access is off") },
                    text = { Text("Speech Live needs the microphone to hear what you say. Turn it on in Settings.") },
                    confirmButton = {
                        TextButton(onClick = {
                            micDenied = false
                            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", packageName, null)))
                        }) { Text("Open Settings", color = Theme.mint) }
                    },
                    dismissButton = { TextButton(onClick = { micDenied = false }) { Text("Not Now", color = Theme.mint) } },
                )
            }
        }
    }

    /** A sheet that slides up over a dimmed conversation; a tap on the conversation closes it. */
    @Composable
    private fun SheetOver(visible: Boolean, onDismiss: () -> Unit, sheet: @Composable () -> Unit) {
        AnimatedVisibility(visible, enter = fadeIn(), exit = fadeOut()) {
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.45f))
                .clickable(remember { MutableInteractionSource() }, null, onClick = onDismiss))
        }
        AnimatedVisibility(visible, enter = slideInVertically { it }, exit = slideOutVertically { it }) {
            Box(Modifier.fillMaxSize().statusBarsPadding()) { sheet() }
        }
    }

    private fun displayName(uri: Uri): String =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0) else null
        } ?: uri.lastPathSegment ?: "recording"

    private companion object {
        const val START = "com.huybik.speechlive.start"
        const val STOP = "com.huybik.speechlive.stop"
    }
}
