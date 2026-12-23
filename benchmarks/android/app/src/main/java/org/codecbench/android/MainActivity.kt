package org.codecbench.android

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Bundle
import android.os.Process
import android.os.SystemClock
import android.provider.Settings
import android.system.Os
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager.LayoutParams
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlin.concurrent.thread
import org.json.JSONArray
import org.json.JSONObject

class MainActivity : Activity() {
    private lateinit var statusView: TextView
    private lateinit var root: File
    private lateinit var plan: JSONArray
    private var index = 0
    private var worker: Thread? = null
    private var listening = false
    private var stopReason: String? = null
    private var deadline = 0L
    @Volatile private var phase = "Opening decoder"
    private val job get() = plan.getJSONObject(index)
    private val battery = IntentFilter(Intent.ACTION_BATTERY_CHANGED)
    private val guard = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) {
            powerIssue(intent)?.let {
                stopReason = it
                worker?.interrupt()
            }
        }
    }

    private fun powerIssue(state: Intent?): String? {
        val level = state?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = state?.getIntExtra(BatteryManager.EXTRA_SCALE, 0) ?: 0
        return when {
            state?.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1) != 0 -> "Disconnect USB and all chargers"
            scale <= 0 || level < 0 -> "Check battery status"
            100L * level <= 15L * scale -> "Battery at 15% or below. Recharge before resuming."
            else -> null
        }
    }

    private fun packageFor(i: Int) = if (plan.getJSONObject(i).getString("route") == "cpu")
        "org.codecbench.android" else "org.codecbench.android.qnn"

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        val panel = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        val gap = (24 * resources.displayMetrics.density).toInt()
        panel.setOnApplyWindowInsetsListener { view, insets ->
            val edge = insets.getInsetsIgnoringVisibility(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            view.setPadding(edge.left + gap, edge.top + gap, edge.right + gap, edge.bottom + gap)
            insets
        }
        statusView = TextView(this).apply { textSize = 20f }
        panel.addView(statusView)
        setContentView(panel)
        window.addFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.attributes = window.attributes.apply { screenBrightness = LayoutParams.BRIGHTNESS_OVERRIDE_OFF }
        try {
            val batch = requireNotNull(intent.getStringExtra("batch"))
            require(batch.matches(Regex("[A-Za-z0-9_-]{1,70}")))
            root = File(checkNotNull(getExternalFilesDir(null)), batch)
            plan = JSONArray(File(root, "plan.json").readText())
            index = intent.getIntExtra("index", 0)
            require(packageName == packageFor(index))
            if (packageName.endsWith(".qnn")) {
                val dsp = listOfNotNull(applicationInfo.nativeLibraryDir, Os.getenv("ADSP_LIBRARY_PATH"),
                    "/vendor/dsp/cdsp", "/vendor/lib/rfsa/adsp", "/dsp")
                Os.setenv("ADSP_LIBRARY_PATH", dsp.joinToString(";"), true)
            }
            when (intent.getStringExtra("mode")) {
                "probe" -> start(true)
                "continue" -> start(false)
                "ready" -> {
                    val minutes = remainingSeconds() / 60
                    statusView.text = "Ready for ${plan.length() - index} runs\nEstimated $minutes min\n\n" +
                        "Disconnect power and let the phone settle for 15 minutes."
                    panel.addView(Button(this).apply {
                        text = "Start measurement"
                        setOnClickListener {
                            val issue = powerIssue(registerReceiver(null, battery))
                            if (issue == null) { visibility = View.GONE; start(false) }
                            else statusView.text = issue
                        }
                    })
                }
                else -> error("Choose probe or ready")
            }
        } catch (e: Exception) {
            complete(e.toString())
        }
    }

    private fun remainingSeconds() =
        (index until plan.length()).sumOf { plan.getJSONObject(it).getLong("estimate_s") }

    private val refresh = object : Runnable {
        override fun run() {
            val left = (deadline - SystemClock.elapsedRealtime()).coerceAtLeast(0)
            val eta = DateFormat.getTimeInstance(DateFormat.SHORT).format(Date(System.currentTimeMillis() + left))
            val current = index + 1
            val total = plan.length()
            val name = job.getString("condition")
            val repeat = job.getInt("repeat")
            statusView.text = "$current / $total   $name\nRepeat $repeat\n\n$phase\n\nEstimated finish  $eta"
            statusView.postDelayed(this, 15_000)
        }
    }

    private fun start(probe: Boolean) {
        val dir = File(root, "out/" + index.toString().padStart(2, '0'))
        if (!dir.mkdirs()) return complete("Choose a fresh batch name")
        if (probe) {
            statusView.text = "Checking " + job.getString("condition")
        } else {
            val initial = registerReceiver(guard, battery)
            listening = true
            powerIssue(initial)?.let { return complete(it) }
            deadline = SystemClock.elapsedRealtime() + 1000L * remainingSeconds()
            refresh.run()
        }
        worker = thread {
            runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY) }
            val receipt = JSONObject().put("batch", root.name).put("index", index).put("job", job)
                .put("boot_count", Settings.Global.getInt(contentResolver, "boot_count", -1))
            val result = runCatching {
                Decoder(root, job, if (probe) dir else null).use {
                    if (probe) it.probe(dir) else it.measure(this) { phase = it }
                }
            }
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                val error = stopReason ?: result.exceptionOrNull()?.toString()
                if (error == null) receipt.put("status", "ok").put("data", result.getOrThrow())
                else receipt.put("status", "error").put("error", error)
                try {
                    val tmp = File(dir, "result.tmp")
                    tmp.writeText(receipt.toString())
                    check(tmp.renameTo(File(dir, "result.json")))
                    stopMonitoring()
                    when {
                        error != null -> complete(error)
                        index + 1 == plan.length() -> complete(if (probe) "Check complete" else "Measurement complete. Connect USB.")
                        else -> {
                            startActivity(Intent().setClassName(packageFor(index + 1), javaClass.name)
                                .putExtra("batch", root.name).putExtra("index", index + 1)
                                .putExtra("mode", if (probe) "probe" else "continue"))
                            finish()
                        }
                    }
                } catch (e: Exception) {
                    complete(e.toString())
                }
            }
        }
    }

    private fun stopMonitoring() {
        statusView.removeCallbacks(refresh)
        if (listening) unregisterReceiver(guard)
        listening = false
    }

    private fun complete(reason: String) {
        stopMonitoring()
        window.clearFlags(LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.attributes = window.attributes.apply { screenBrightness = LayoutParams.BRIGHTNESS_OVERRIDE_NONE }
        statusView.text = reason
        val alerts = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel("benchmark", "Benchmark", NotificationManager.IMPORTANCE_HIGH)
        alerts.createNotificationChannel(channel)
        if (alerts.areNotificationsEnabled()) {
            alerts.notify(1, Notification.Builder(this, channel.id).setSmallIcon(android.R.drawable.ic_dialog_info)
                .setContentTitle("Codec benchmark").setContentText(reason).build())
        }
    }

    override fun onDestroy() {
        worker?.interrupt()
        stopMonitoring()
        super.onDestroy()
    }
}
