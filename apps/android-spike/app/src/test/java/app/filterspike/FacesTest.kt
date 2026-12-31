package app.filterspike

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** The arithmetic of the small-child check ([Faces]). */
class FacesTest {
    private val cells = Faces.GRID * Faces.GRID

    /** One face of w x h around (cx, cy) of the tile, as the finder answers. */
    private fun answer(vararg faces: FloatArray): Pair<Array<FloatArray>, Array<FloatArray>> {
        val logits = Array(cells) { floatArrayOf(-9f) }
        val boxes = Array(cells) { FloatArray(16) }
        for ((cx, cy, w, h, logit) in faces) {
            val k = (cy / 4).toInt() * Faces.GRID + (cx / 4).toInt()
            logits[k][0] = logit
            boxes[k][0] = cx - (k % Faces.GRID + .5f) * 4; boxes[k][1] = cy - (k / Faces.GRID + .5f) * 4
            boxes[k][2] = w; boxes[k][3] = h
        }
        return logits to boxes
    }

    private fun box(f: Faces.Face) = floatArrayOf(f.left, f.top, f.right, f.bottom)

    @Test fun readsAFaceInPixelsOfThePhoto() {
        val (l, b) = answer(floatArrayOf(50f, 30f, 20f, 24f, 3f))
        val f = Faces.read(l, b, 0, 5f).single()
        assertArrayEquals(floatArrayOf(200f, 90f, 300f, 210f), box(f), 0.01f)
        assertEquals(120f, f.side, 0.01f)
    }

    @Test fun theSameFaceTwiceIsOneAndWeakOnesAreNone() {
        val (l, b) = answer(floatArrayOf(50f, 30f, 20f, 24f, 3f), floatArrayOf(55f, 30f, 20f, 24f, 2f), floatArrayOf(120f, 100f, 20f, 20f, 1f), floatArrayOf(160f, 160f, 20f, 20f, -0.1f))
        assertEquals(2, Faces.read(l, b, 0, 1f).size)
    }

    /** A picture is turned, a face is read in the turned one, and lands on the same pixels of the photo. */
    @Test fun aTurnedPictureLeadsBackToThePhoto() {
        val n = Faces.SIZE
        val px = IntArray(n * n); px[40 * n + 150] = 7   // x 150, y 40
        for (turn in Faces.TURNS) {
            val at = Faces.turned(px, turn).indexOf(7)
            val (l, b) = answer(floatArrayOf(at % n + .5f, at / n + .5f, 20f, 30f, 3f))
            val f = Faces.read(l, b, turn, 1f).single()
            assertEquals(150.5f, (f.left + f.right) / 2, 0.01f)
            assertEquals(40.5f, (f.top + f.bottom) / 2, 0.01f)
            assertEquals(if (turn == 0) 20f else 30f, f.right - f.left, 0.01f)
        }
    }

    @Test fun saysNothingWithoutAClearFace() {
        fun face(side: Float) = Faces.Face(0.9f, 0f, 0f, side, side)
        assertFalse(Faces.canTell(emptyList(), 500f))
        assertTrue(Faces.canTell(listOf(face(100f)), 500f))
        assertFalse(Faces.canTell(listOf(face(100f), face(20f)), 500f))   // the second is too small to tell
        assertFalse(Faces.canTell(listOf(face(100f)), 1200f))             // small in the photo
        assertFalse(Faces.canTell(List(6) { face(100f) }, 500f))          // a crowd
    }
}
