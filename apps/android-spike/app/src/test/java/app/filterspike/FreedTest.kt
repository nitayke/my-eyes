package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Test

class FreedTest {
    private fun scores() = Modesty.Scores(woman = 0.9f, casual = 0.9f, reveal = 0.9f, manPartial = 0f, nude = 0.5f, strong = 0.9f)

    @Test fun onlyTheCoverOfThatPhotoGoes() {
        val child = scores(); val other = scores()   // equal scores, another photo
        val freed = Freed()
        val covers = listOf<Pair<String, Modesty.Scores?>>("child" to child, "other" to other, "behind" to null)
        assertEquals(covers, freed.without(covers) { it.second })
        freed.add(child)
        assertEquals(listOf("other", "behind"), freed.without(covers) { it.second }.map { it.first })
    }

    /** A scan that began before the answer brings the same scores again; the new ones belong to a new cover. */
    @Test fun theNewScoresAreAnotherCover() {
        val child = scores()
        val freed = Freed().apply { add(child) }
        assertEquals(1, freed.without(listOf(child.copy(face = 0.9f))) { it }.size)
        assertEquals(0, freed.without(listOf(child, child)) { it }.size)
    }

    @Test fun remembersTheLastOnes() {
        val all = List(5) { scores() }
        val freed = Freed(capacity = 3).apply { all.forEach { add(it) } }
        assertEquals(all.take(2), freed.without(all) { it })
    }
}
