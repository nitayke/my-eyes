package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ExcludedAppsTest {
    private fun apply(steps: List<Pair<String, Boolean>>): Pair<Set<String>, Set<String>> =
        steps.fold(emptySet<String>() to emptySet()) { (a, r), (pkg, ex) -> ExcludedApps.withChange(a, r, pkg, ex) }

    @Test fun defaultsAreExcludedUntouched() {
        val eff = ExcludedApps.effective(emptySet(), emptySet())
        assertTrue("com.waze" in eff)
        assertFalse("com.tranzmate" in eff)   // Moovit has ads: filtered by default (user, 16 Dec 2026)
    }

    @Test fun removingAndReAddingADefaultLeavesNoDiff() {
        val (a, r) = apply(listOf("com.waze" to false))
        assertFalse("com.waze" in ExcludedApps.effective(a, r))
        assertEquals(emptySet<String>() to emptySet<String>(), apply(listOf("com.waze" to false, "com.waze" to true)))
    }

    @Test fun addingAndRemovingAnotherAppLeavesNoDiff() {
        val (a, r) = apply(listOf("com.tranzmate" to true))
        assertTrue("com.tranzmate" in ExcludedApps.effective(a, r))
        assertEquals(emptySet<String>() to emptySet<String>(), apply(listOf("com.tranzmate" to true, "com.tranzmate" to false)))
    }

    @Test fun bankListIsNotInTheEditableDefaults() {
        assertTrue(ExcludedApps.DEFAULTS.none { FilterService.isExcludedPackage(it) })
    }
}
