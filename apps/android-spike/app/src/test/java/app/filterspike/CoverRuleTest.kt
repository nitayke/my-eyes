package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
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

    /** Close to a threshold on either side: a second view decides. Far from it, or with the second view off: never. */
    @Test fun closeDecisionsGetASecondView() {
        val two = th.copy(lookInset = 0.12f, lookMargin = 1.5f)
        fun open(level: Int, s: Modesty.Scores, small: Boolean = false) = two.isOpen(level, s, small)
        assertEquals(true, open(2, scores(woman = 0.98f, strong = 0.35f)))
        assertEquals(true, open(2, scores(woman = 0.98f, strong = 0.12f)))
        assertEquals(false, open(2, scores(woman = 0.98f, strong = 0.05f)))
        assertEquals(false, open(2, scores(woman = 0.98f, strong = 0.8f)))
        assertEquals(false, open(2, scores(woman = 0.98f, strong = 0.35f, nude = 0.6f)))  // covered as nudity in any case
        assertEquals(false, open(1, scores(woman = 0.98f, strong = 0.35f)))               // level 1 does not ask about it
        assertEquals(true, open(1, scores(woman = 0.98f, nude = 0.03f)))
        assertEquals(false, open(2, scores(woman = 0.2f, strong = 0.35f)))                // no woman there
        assertEquals(true, open(2, scores(woman = 0.98f, strong = 0.4f), small = true))   // a small region needs .6
        assertEquals(false, th.isOpen(2, scores(woman = 0.98f, strong = 0.35f), false))   // no second view in the sidecar
    }

    @Test fun twoViewsAreAveragedInLogOdds() {
        val m = scores(woman = 0.8f, nude = 0.01f, strong = 0.5f).mean(scores(woman = 0.8f, nude = 0.01f, strong = 0.1f))
        assertEquals(0.8f, m.woman, 1e-4f)
        assertEquals(0.01f, m.nude, 1e-4f)
        assertEquals(0.25f, m.strong, 1e-4f)
        assertEquals(0.5f, scores(strong = 0f).mean(scores(strong = 1f)).strong, 1e-2f)
    }

    @Test fun logOddsMeanStaysFiniteAtProbabilityExtremes() {
        val extremes = listOf(0f, 1e-7f, 1f - 1e-7f, 1f)
        for (a in extremes) for (b in extremes) {
            val m = scores(woman = a, casual = a, reveal = a, man = a, nude = a, strong = a)
                .mean(scores(woman = b, casual = b, reveal = b, man = b, nude = b, strong = b))
            for (v in listOf(m.woman, m.casual, m.reveal, m.manPartial, m.nude, m.strong)) {
                assertEquals("non-finite for ($a, $b): $v", true, v.isFinite() && v in 0f..1f)
            }
        }
    }

    /** User, 30 Dec 2026: small children are never covered, sure nudity is. */
    @Test fun smallChildrenAreNotCovered() {
        val withChild = th.copy(smallChild = 0.8f)
        val s = scores(woman = 0.9f, casual = 0.9f, reveal = 0.9f, nude = 0.6f, strong = 0.9f)
        for (level in 1..3) {
            fun kind(child: Float, nude: Float = 0.6f, t: ModestyThresholds = withChild) = t.coverKind(level, s.copy(child = child, nude = nude), false)?.first
            assertNull(kind(0.85f))
            assertEquals(CoverKind.NUDE, kind(0.75f))
            assertEquals(CoverKind.NUDE, kind(0.99f, nude = 0.95f))
            assertEquals(CoverKind.NUDE, kind(0.99f, t = th))   // a sidecar without the threshold: as before
        }
    }

    @Test fun twoViewsMeetInTheMiddleAboutTheChildToo() {
        assertEquals(0.5f, scores().copy(child = 0.9f).mean(scores().copy(child = 0.1f)).child, 0.001f)
        assertEquals(0f, scores().mean(scores()).child, 0f)
    }

    /** The faces of a covered photo, asked afterwards: a small child's face frees it, a doubtful one or none does not; sure nudity stays covered. */
    @Test fun aSmallChildsFaceTakesTheCoverOff() {
        val t = ModestyThresholds().copy(smallChild = 0.8f)
        val s = Modesty.Scores(0.9f, 0.9f, 0.9f, 0f, 0.5f, 0.9f, child = 0f)
        assertNotNull(t.coverKind(2, s, false))
        assertNull(t.coverKind(2, s.copy(face = 0.85f), false))
        assertNotNull(t.coverKind(2, s.copy(face = 0.7f), false))
        assertNotNull(t.coverKind(2, s.copy(face = 0f), false))
        assertNull(t.coverKind(2, s.copy(face = 0.95f, nude = 0.97f), false))
        assertNotNull(t.coverKind(2, s.copy(face = 0.95f, nude = 0.995f), false))
        assertNotNull(t.coverKind(2, s.copy(child = 0.95f, face = -1f, nude = 0.93f), false))
    }
}
