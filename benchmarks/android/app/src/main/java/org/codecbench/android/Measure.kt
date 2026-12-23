package org.codecbench.android

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.SystemClock.elapsedRealtimeNanos as nanos
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread
import kotlin.math.ceil
import org.json.JSONArray
import org.json.JSONObject

internal fun Decoder.probe(dir: File): JSONObject {
    val sizes = JSONArray()
    val times = JSONArray()
    File(dir, "outputs.f32").outputStream().buffered().use { out ->
        for (i in records.indices) {
            val start = nanos()
            val pcm = decode(i)
            times.put((nanos() - start) / 1e6)
            sizes.put(pcm.size)
            val bytes = ByteBuffer.allocate(pcm.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            bytes.asFloatBuffer().put(pcm)
            out.write(bytes.array())
        }
    }
    return JSONObject().put("samples_per_input", sizes).put("latency_ms", times)
}

private const val WARMUP = 30
private const val PROBE = 150
private const val MIN_SECONDS = 180
private const val MARGIN = 1.15

private class Meter(val context: Context) {
    private val battery = context.getSystemService(BatteryManager::class.java)
    private val samples = JSONArray()

    fun capture(phase: String): Long {
        val state = checkNotNull(context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)))
        val time = nanos()
        fun read(id: Int) = battery.getIntProperty(id).takeUnless { it == Int.MIN_VALUE }
        val now = read(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
        val avg = read(BatteryManager.BATTERY_PROPERTY_CURRENT_AVERAGE)
        val charge = read(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)
        val energy = battery.getLongProperty(BatteryManager.BATTERY_PROPERTY_ENERGY_COUNTER)
            .takeUnless { it == Long.MIN_VALUE }
        val mv = state.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 0)
        val temp = state.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0)
        val plug = state.getIntExtra(BatteryManager.EXTRA_PLUGGED, -1)
        val status = state.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        check(plug == 0 && status == BatteryManager.BATTERY_STATUS_DISCHARGING) { "Disconnect power" }
        check(mv > 0 && (now != null || avg != null)) { "Battery telemetry unavailable" }
        samples.put(JSONArray(listOf(phase, time, now, avg, mv, charge, energy, temp, plug, status)))
        return time
    }

    fun idle(phase: String, count: Int, period: Long) {
        capture(phase) // First reading checks availability. The averages start with the next reading.
        repeat(count) {
            capture(phase)
            Thread.sleep(period)
        }
    }

    fun load(decode: () -> Unit): JSONObject {
        val start = capture("load")
        var failure: Throwable? = null
        val sampler = thread {
            try {
                while (!Thread.currentThread().isInterrupted) {
                    Thread.sleep(1000)
                    capture("load")
                }
            } catch (_: InterruptedException) {
                return@thread
            } catch (e: Throwable) {
                failure = e
            }
        }
        try {
            decode()
        } finally {
            sampler.interrupt()
            sampler.join()
        }
        failure?.let { throw it }
        val seconds = (capture("load") - start) / 1e9
        check(seconds >= MIN_SECONDS) { "Load lasted $seconds s" }
        return JSONObject().put("duration_sec", seconds).put("fig8_samples", samples)
    }
}

internal fun Decoder.measure(context: Context, phase: (String) -> Unit): JSONObject {
    phase("Warm-up")
    repeat(WARMUP) { decode(it % records.size) }

    // The probe and measured load both begin at the first slot after warm-up.
    fun timedCall(i: Int): Long {
        if (Thread.interrupted()) throw InterruptedException()
        val slot = (WARMUP + i) % records.size
        val t = nanos()
        returned = decode(slot)
        return nanos() - t
    }

    phase("Timing probe")
    val averageNs = LongArray(PROBE) { timedCall(it) }.average()
    val calls = maxOf(300, ceil(MIN_SECONDS * MARGIN * 1e9 / averageNs).toInt())
    phase("Probe cooldown")
    Thread.sleep(30_000)
    val meter = Meter(context)
    meter.capture("setup")
    meter.capture("setup")
    phase("Cooling down")
    Thread.sleep(240_000)
    phase("Pre-run idle")
    meter.idle("baseline", 48, 5000)
    phase("Decoding")
    val times = LongArray(calls)
    val energy = meter.load { for (i in times.indices) times[i] = timedCall(i) }
    phase("Post-run idle")
    meter.idle("post", 10, 1000)
    val counts = IntArray(records.size)
    repeat(calls) { counts[(WARMUP + it) % records.size]++ }
    val bytes = counts.indices.sumOf { counts[it].toLong() * records[it].size }
    val size = returned.size
    returned = FloatArray(0)
    return JSONObject().put("iterations", calls).put("received_bytes", bytes)
        .put("input_counts", JSONArray(counts.toList())).put("caller_samples_per_input", size)
        .put("latency_mean_ms", times.average() / 1e6).put("energy", energy)
}

@Volatile private var returned = FloatArray(0)
