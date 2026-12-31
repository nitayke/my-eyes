package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Test

/** The scan log's reason for each region ([ScanVerdict]), with f34m's balanced thresholds. */
class ScanVerdictTest {
    private val th = ModestyThresholds(reveal = 0.18f, casual = 0.56f, nude = 0.1612f, strong = 0.098f, womanSeen = 0.3f,
        nudeNoWoman = 0.2315f, nudeL2 = 0.1824f, nudeNoWomanL2 = 0.1824f, strongSmall = 0.6f)

    private fun why(level: Int, woman: Float = 0.99f, casual: Float = 0f, reveal: Float = 0f, nude: Float = 0f, strong: Float = 0f,
                    small: Boolean = false, strip: Boolean = false) =
        ScanVerdict.of(th, level, Modesty.Scores(woman, casual, reveal, 0f, nude, strong), small, strip)

    @Test fun namesTheRuleThatCovers() {
        assertEquals("nude", why(1, nude = 0.5f))
        assertEquals("strong", why(2, reveal = 0.9f, strong = 0.77f))
        assertEquals("strong", why(3, reveal = 0.9f, strong = 0.77f))
        assertEquals("reveal", why(3, reveal = 0.99f, strong = 0.05f))
        assertEquals("casual", why(3, casual = 0.7f))
    }

    @Test fun saysWhatStoppedIt() {
        assertEquals("no: level 3", why(2, reveal = 0.99f, strong = 0.05f))   // the question this log was made for
        assertEquals("no: level 2", why(1, strong = 0.8f))
        assertEquals("no: small", why(2, strong = 0.4f, small = true))
        assertEquals("no: woman", why(2, woman = 0.35f, strong = 0.8f))
        assertEquals("no: edge strip", why(2, strong = 0.8f, strip = true))
        assertEquals("nude", why(2, nude = 0.5f, strip = true))
        assertEquals("no: low", why(3, casual = 0.1f))
    }

    @Test fun namesASmallChild() =
        assertEquals("no: small child", ScanVerdict.of(th.copy(smallChild = 0.8f), 2, Modesty.Scores(0.9f, 0f, 0.9f, 0f, 0.3f, 0.8f, child = 0.9f), small = false, strip = false))

    @Test fun fateOnScreen() {
        assertEquals("discarded", ScanVerdict.fate(applied = false, waits = false, shown = false))
        assertEquals("waits", ScanVerdict.fate(applied = true, waits = true, shown = false))
        assertEquals("shown", ScanVerdict.fate(applied = true, waits = false, shown = true))
    }
}
