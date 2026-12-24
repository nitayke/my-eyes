package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/** The cover rule of the three levels ([ModestyThresholds.coverKind]); the same rule is in ml/calibrate_app.py. */
class CoverRuleTest {
    private val th = ModestyThresholds(
        reveal = 0.48f, casual = 0.46f, nude = 0.024f, strong = 0.265f, nudePerson = 0f, womanSeen = 0.3f,
        nudeNoWoman = 0.05f, nudeL2 = 0.05f, nudeNoWomanL2 = 0.15f, strongSmall = 0.6f,
    )

    private fun scores(woman: Float = 0f, casual: Float = 0f, reveal: Float = 0f, man: Float = 0f, nude: Float = 0f, strong: Float = 0f) =
        Modesty.Scores(woman, casual, reveal, man, nude, strong)

    private fun kind(level: Int, s: Modesty.Scores, small: Boolean = false) = th.coverKind(level, s, small)?.first

    @Test fun nudityIsCoveredAtEveryLevel() {
        val s = scores(woman = 0.9f, nude = 0.8f, strong = 0.9f)
        for (level in 1..3) assertEquals(CoverKind.NUDE, kind(level, s))
    }

    @Test fun lowNudityScoreCoversAtLevel1ButNotAtLevel2() {
        val s = scores(woman = 0.9f, nude = 0.03f, strong = 0.1f)
        assertEquals(CoverKind.NUDE, kind(1, s))
        assertNull(kind(2, s))
    }

    @Test fun withoutAWomanNudityNeedsAHigherScore() {
        assertNull(kind(1, scores(woman = 0.1f, nude = 0.04f)))
        assertEquals(CoverKind.NUDE, kind(1, scores(woman = 0.1f, nude = 0.06f)))
        assertNull(kind(2, scores(woman = 0.1f, nude = 0.1f)))
        assertEquals(CoverKind.NUDE, kind(2, scores(woman = 0.1f, nude = 0.2f)))
    }

    @Test fun swimwearIsCoveredFromLevel2AndCalledRevealing() {
        val s = scores(woman = 0.9f, casual = 0.9f, reveal = 0.9f, nude = 0.1f, strong = 0.8f)
        assertEquals(CoverKind.REVEAL, kind(2, s))
        assertNull(kind(1, scores(woman = 0.9f, strong = 0.8f)))
    }

    @Test fun beachWithoutAWomanStaysUncovered() = assertNull(kind(3, scores(woman = 0.2f, reveal = 0.9f, casual = 0.9f, strong = 0.9f)))

    @Test fun bareShouldersOnlyAtLevel3() {
        val s = scores(woman = 0.9f, casual = 0.8f, reveal = 0.7f, strong = 0.1f)
        assertNull(kind(2, s))
        assertEquals(CoverKind.REVEAL, kind(3, s))
        assertEquals(CoverKind.CASUAL, kind(3, scores(woman = 0.9f, casual = 0.8f, reveal = 0.1f)))
    }

    @Test fun smallRegionsNeedAStrongerScore() {
        val s = scores(woman = 0.9f, strong = 0.4f)
        assertEquals(CoverKind.REVEAL, kind(2, s))
        assertNull(kind(2, s, small = true))
        assertEquals(CoverKind.REVEAL, kind(2, scores(woman = 0.9f, strong = 0.7f), small = true))
    }

    @Test fun shirtlessMenAreNeverCovered() {
        for (level in 1..3) assertNull(kind(level, scores(woman = 0.05f, man = 0.99f, nude = 0.03f, strong = 0.5f)))
    }

    /** An older sidecar (one nudity threshold, a person gate) keeps its old behaviour. */
    @Test fun olderModelsKeepOneNudityThreshold() {
        val old = ModestyThresholds(nude = 0.049f, strong = 0.323f, nudePerson = 0.5f)
        assertEquals(CoverKind.NUDE, old.coverKind(2, scores(woman = 0.6f, nude = 0.05f), false)?.first)
        assertNull(old.coverKind(2, scores(woman = 0.2f, man = 0.2f, nude = 0.3f), false))
    }

    /** Scores just over a threshold are borderline (a second look, [CoverHold]); far above it they are clear. */
    @Test fun borderlineAndClearCovers() {
        fun clear(level: Int, s: Modesty.Scores, small: Boolean = false) = th.isClear(level, s, small)
        assertEquals(false, clear(2, scores(woman = 0.98f, strong = 0.29f)))   // a WhatsApp status ad caught fading in
        assertEquals(false, clear(3, scores(woman = 0.98f, casual = 0.83f, reveal = 0.74f, strong = 0.1f)))
        assertEquals(true, clear(2, scores(woman = 0.98f, strong = 0.8f)))
        assertEquals(true, clear(3, scores(woman = 0.98f, casual = 0.95f)))
        assertEquals(true, clear(1, scores(woman = 0.9f, nude = 0.5f)))
        assertEquals(false, clear(1, scores(woman = 0.9f, nude = 0.05f)))
        assertEquals(false, clear(3, scores(woman = 0.1f, casual = 0.99f)))    // not covered at all
    }
}
