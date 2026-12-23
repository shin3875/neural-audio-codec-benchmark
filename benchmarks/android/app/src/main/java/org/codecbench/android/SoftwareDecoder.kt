package org.codecbench.android

import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaDataSource
import android.media.MediaExtractor
import android.media.MediaFormat
import android.os.SystemClock
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

private class MemoryAudio(private val bytes: ByteArray) : MediaDataSource() {
    override fun getSize() = bytes.size.toLong()
    override fun readAt(position: Long, buffer: ByteArray, offset: Int, size: Int): Int {
        if (size == 0) return 0
        if (position < 0 || position >= bytes.size) return -1
        val start = position.toInt()
        val n = minOf(size, bytes.size - start)
        bytes.copyInto(buffer, offset, start, start + n)
        return n
    }
    override fun close() {}
}

/** One software codec per run and one in-memory extractor per independent clip. */
internal class SoftwareDecoder(
    family: String, private val hz: Int, name: String, first: ByteArray
) : RecordDecoder {
    private val opus = family == "opus"
    private val mime = if (opus) MediaFormat.MIMETYPE_AUDIO_OPUS else MediaFormat.MIMETYPE_AUDIO_AAC
    private val nativeHz = if (opus) 48000 else hz
    private val codec = MediaCodec.createByCodecName(name)
    private var used = false

    private inline fun <T> track(record: ByteArray, read: (MediaExtractor) -> T): T {
        val ex = MediaExtractor()
        try {
            ex.setDataSource(MemoryAudio(record))
            ex.selectTrack((0 until ex.trackCount).first {
                ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME) == mime
            })
            return read(ex)
        } finally { ex.release() }
    }

    init {
        try {
            require(codec.codecInfo.isSoftwareOnly)
            track(first) { ex ->
                val f = ex.getTrackFormat(ex.sampleTrackIndex)
                f.setInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_FLOAT)
                codec.configure(f, null, null, 0)
                codec.start()
            }
        } catch (e: Throwable) {
            codec.release()
            throw e
        }
    }

    override fun decode(record: ByteArray): FloatArray = track(record) { ex ->
        if (used) codec.flush()
        used = true
        val raw = FloatArray(nativeHz + 4096)
        val info = MediaCodec.BufferInfo()
        var count = 0
        var packets = 0
        var eos = false
        var progress = SystemClock.elapsedRealtime()
        var encoding = AudioFormat.ENCODING_PCM_16BIT
        while (true) {
            check(SystemClock.elapsedRealtime() - progress < 10000) { "$mime stalled at packet $packets" }
            if (!eos) {
                val i = codec.dequeueInputBuffer(10000)
                if (i >= 0) {
                    val input = codec.getInputBuffer(i)!!
                    input.clear()
                    val size = ex.readSampleData(input, 0)
                    if (size < 0) {
                        codec.queueInputBuffer(i, 0, 0, 1000000, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                        eos = true
                    } else {
                        codec.queueInputBuffer(i, 0, size, maxOf(0L, ex.sampleTime), 0)
                        packets++
                        ex.advance()
                    }
                    progress = SystemClock.elapsedRealtime()
                }
            }
            val i = codec.dequeueOutputBuffer(info, if (eos) 10000L else 100L)
            if (i == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val f = codec.outputFormat
                require(f.getInteger(MediaFormat.KEY_SAMPLE_RATE) == nativeHz)
                require(f.getInteger(MediaFormat.KEY_CHANNEL_COUNT) == 1)
                encoding = f.getInteger(MediaFormat.KEY_PCM_ENCODING, AudioFormat.ENCODING_PCM_16BIT)
            } else if (i >= 0) {
                if (info.size > 0) {
                    encoding = codec.getOutputFormat(i).getInteger(MediaFormat.KEY_PCM_ENCODING, encoding)
                    val out = codec.getOutputBuffer(i)!!.order(ByteOrder.LITTLE_ENDIAN)
                    out.position(info.offset)
                    out.limit(info.offset + info.size)
                    when (encoding) {
                        AudioFormat.ENCODING_PCM_FLOAT -> {
                            val n = info.size / 4
                            out.asFloatBuffer().get(raw, count, n)
                            count += n
                        }
                        AudioFormat.ENCODING_PCM_16BIT ->
                            repeat(info.size / 2) { raw[count++] = out.short / 32768f }
                        else -> error("Unsupported PCM encoding $encoding")
                    }
                }
                codec.releaseOutputBuffer(i, false)
                progress = SystemClock.elapsedRealtime()
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) break
            }
        }
        // Full access units carry priming. Some decoders apply the trim internally.
        val head = when {
            opus && packets == 51 && count == 51 * 960 -> 312
            !opus && packets == (hz + 1023) / 1024 + 1 && count == packets * 1024 -> 1024
            else -> 0
        }
        require(count >= head + nativeHz)
        if (nativeHz == hz) raw.copyOfRange(head, head + hz)
        else FloatArray(hz) { i ->
            val center = 2 * i
            var sum = 0.0
            for (j in maxOf(0, 16 - center)..minOf(32, nativeHz + 15 - center))
                sum += raw[head + center + j - 16] * taps[j]
            sum.toFloat()
        }
    }

    override fun close() {
        try { codec.stop() } finally { codec.release() }
    }

    // Speech Opus uses a 33-tap low-pass filter before 48-to-24 kHz decimation.
    private val taps = DoubleArray(33) { i ->
        val k = i - 16
        val sinc = if (k == 0) 0.5 else sin(0.5 * PI * k) / (PI * k)
        sinc * (0.54 - 0.46 * cos(2 * PI * i / 32))
    }.also { v ->
        val sum = v.sum()
        for (i in v.indices) v[i] /= sum
    }
}
