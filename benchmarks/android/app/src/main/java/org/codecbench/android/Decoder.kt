package org.codecbench.android

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import org.json.JSONObject

/** Keep the compressed records and the session in memory across calls. */
class Decoder(root: File, job: JSONObject, profile: File? = null) : AutoCloseable {
    private val dir = File(root, "records/" + job.getString("condition"))
    val records = List(32) { File(dir, it.toString().padStart(2, '0') + ".bin").readBytes() }
    private val codec = job.getString("codec")
    private val hz = job.getInt("hz")
    private val model = job.getString("model")
    private val checkSize = if (profile != null) job.getInt("pcm_values_per_input") else null
    private val path = when (codec) {
        "aac", "opus" -> SoftwareDecoder(codec, hz, model, records.first())
        else -> NeuralDecoder(codec, hz, job.getInt("cb"), File(root, "models/$model"),
                              job.getString("route"), profile)
    }

    fun decode(index: Int): FloatArray = path.decode(records[index]).also { pcm ->
        if (checkSize != null) require(pcm.size == checkSize && pcm.all { it.isFinite() })
    }
    override fun close() = path.close()
}

internal interface RecordDecoder : AutoCloseable {
    fun decode(record: ByteArray): FloatArray
}

private class NeuralDecoder(
    private val codec: String, private val hz: Int, private val cb: Int, model: File,
    route: String, private val profile: File?
) : RecordDecoder {
    private val env = OrtEnvironment.getEnvironment()
    private val snac = codec == "snac"
    private val width = if (snac) 12 else 10
    private val steps = when {
        snac -> 128
        hz == 48000 -> 150
        hz == 44100 -> 87
        else -> 75
    }
    private val magic = when (codec) {
        "encodec" -> if (hz == 48000) "EC48" else "EC24"
        "dac" -> if (hz == 44100) "DA44" else "DA24"
        "hilcodec" -> "HI24"
        "snac" -> "SN44"
        else -> error("Unknown codec $codec")
    }.let { ByteBuffer.wrap(it.toByteArray()).order(ByteOrder.LITTLE_ENDIAN).int }

    private val options = OrtSession.SessionOptions()
    private val session = try {
        if (route == "cpu") {
            options.addXnnpack(emptyMap())
        } else {
            require(route == "htp_strict" || route == "htp_partial")
            if (!snac) {
                options.setSymbolicDimensionValue(if (codec == "hilcodec") "batch" else "batch_size", 1L)
                options.setSymbolicDimensionValue("time_steps", steps.toLong())
            }
            options.addQnn(mapOf("backend_path" to "libQnnHtp.so", "enable_htp_fp16_precision" to "1",
                                 "offload_graph_io_quantization" to "0"))
            options.addConfigEntry("session.disable_cpu_ep_fallback", if (route == "htp_strict") "1" else "0")
        }
        if (profile != null) options.enableProfiling(File(profile, "ort").absolutePath)
        env.createSession(model.absolutePath, options)
    } catch (e: Throwable) {
        options.close()
        throw e
    }

    override fun decode(record: ByteArray): FloatArray {
        val input = ByteBuffer.wrap(record).order(ByteOrder.LITTLE_ENDIAN)
        require(input.int == magic && input.int == hz)
        val scale = if (codec == "encodec" && hz == 48000) input.float else 1f
        val codes = LongArray(cb * steps)
        var cursor = 0
        var word = 0
        var bits = 0
        // Codes are packed MSB first. Expand each SNAC scale to the finest grid.
        repeat(cb) { level ->
            val copies = if (snac) 8 shr level else 1
            repeat(steps / copies) {
                while (bits < width) {
                    word = (word shl 8) or (input.get().toInt() and 255)
                    bits += 8
                }
                bits -= width
                val token = (word ushr bits).toLong()
                word = word and ((1 shl bits) - 1)
                repeat(copies) { codes[cursor++] = token }
            }
        }
        require(bits == 0 && !input.hasRemaining())
        val shape = longArrayOf(1, cb.toLong(), steps.toLong())
        OnnxTensor.createTensor(env, LongBuffer.wrap(codes), shape).use { tensor ->
            if (codec != "encodec") return pcm(mapOf("audio_codes" to tensor))
            OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(scale)), longArrayOf(1)).use {
                return pcm(mapOf("audio_codes" to tensor, "audio_scales" to it))
            }
        }
    }

    private fun pcm(inputs: Map<String, OnnxTensor>): FloatArray = session.run(inputs).use {
        val buffer = (it[0] as OnnxTensor).floatBuffer
        FloatArray(buffer.remaining()).also { pcm -> buffer.get(pcm) }
    }

    override fun close() {
        try {
            if (profile != null) session.endProfiling()
        } finally {
            try { session.close() } finally { options.close() }
        }
    }
}
