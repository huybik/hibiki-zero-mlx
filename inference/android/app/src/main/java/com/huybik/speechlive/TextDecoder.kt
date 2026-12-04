package com.huybik.speechlive

import java.io.ByteArrayOutputStream
import java.io.File

/** The tokenizer's pieces (host/vocab.txt: one per line, line number = token id). */
class Vocabulary(file: File) {
    val pieces: List<String> = file.readLines(Charsets.UTF_8)
    val eos = pieces.indexOf("</s>").also { require(it >= 0) { "vocab.txt has no </s>" } }
    /** Tokens up to this one are not text. */
    val pad = pieces.indexOf("<pad>").also { require(it >= 0) { "vocab.txt has no <pad>" } }
}

/**
 * Text from tokens as they come, as the Python and Swift runtimes decode it: '▁' is a space, and
 * byte-fallback pieces (`<0xE1>`) are assembled into UTF-8 across tokens, an invalid sequence as
 * U+FFFD.
 */
class TextDecoder(private val vocabulary: Vocabulary) {
    private val bytes = ByteArrayOutputStream()

    /** The text this token completes. */
    fun decode(token: Int): String {
        if (token <= vocabulary.pad) return ""
        val piece = vocabulary.pieces[token]
        if (piece.length == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
            bytes.write(piece.substring(3, 5).toInt(16))
            return complete()
        }
        return flush() + piece.replace('▁', ' ')
    }

    /** The bytes still held, as text. */
    fun flush(): String {
        val s = if (bytes.size() == 0) "" else String(bytes.toByteArray(), Charsets.UTF_8)
        bytes.reset()
        return s
    }

    /** The held bytes once they end on a whole UTF-8 sequence, else nothing yet. */
    private fun complete(): String {
        val b = bytes.toByteArray()
        var i = 0
        while (i < b.size) {
            val lead = b[i].toInt() and 0xFF
            val length = when {
                lead < 0x80 -> 1
                lead shr 5 == 0x6 -> 2
                lead shr 4 == 0xE -> 3
                lead shr 3 == 0x1E -> 4
                else -> 1  // invalid: decodes to U+FFFD
            }
            if (i + length > b.size) return ""
            i += length
        }
        return flush()
    }
}
