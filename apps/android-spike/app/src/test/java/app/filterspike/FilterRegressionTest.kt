package app.filterspike

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression tests for live phone bugs fixed on 5 Dec 2026 (scrolling, short-video detection,
 * auto-skip safety, and banking/HMO exclusions). Run with `./gradlew testPlayDebugUnitTest`.
 */
class FilterRegressionTest {

    // ---- ListScrollProbe: never double-count RecyclerView scrolls ----------------------------

    @Test
    fun listScrollProbe_ignoresRecyclerView() {
        // RecyclerView emits transient (0,0) events alongside real scrollDeltaY; probing it
        // double-counted scrolls by ~2x on YouTube and Facebook (phone, 5 Dec 2026).
        assertFalse(
            ListScrollProbe.appliesClass(
                className = "androidx.recyclerview.widget.RecyclerView",
                dx = 0, dy = 0, maxScrollY = 0, itemCount = 25, fromIndex = 3,
            )
        )
    }

    @Test
    fun listScrollProbe_appliesToListViewAndGridViewOnly() {
        assertTrue(
            ListScrollProbe.appliesClass(
                className = "android.widget.ListView",
                dx = 0, dy = 0, maxScrollY = 0, itemCount = 50, fromIndex = 10,
            )
        )
        assertTrue(
            ListScrollProbe.appliesClass(
                className = "android.widget.GridView",
                dx = 0, dy = 0, maxScrollY = 0, itemCount = 30, fromIndex = 0,
            )
        )
        // ListView with maxScrollY == 0 never reports real item scroll deltas: small non-zero dy
        // values are overscroll/bounce (WhatsApp phone logs, 27 Dec 2026), so ListScrollProbe must
        // still handle it. A list with maxScrollY > 0 or horizontal dx does not use the probe.
        assertTrue(
            ListScrollProbe.appliesClass(
                className = "android.widget.ListView",
                dx = 0, dy = 14, maxScrollY = 0, itemCount = 50, fromIndex = 10,
            )
        )
        assertFalse(
            ListScrollProbe.appliesClass(
                className = "android.widget.ListView",
                dx = 0, dy = 120, maxScrollY = 2000, itemCount = 50, fromIndex = 10,
            )
        )
    }

    // ---- isShortVideoLayout: never hijack empty/loading screens or normal feeds --------------

    @Test
    fun shortVideo_falseOnEmptyOrLoadingScreen() {
        // Returning true when regions.isEmpty() caused YouTube loading/dark screens to be covered
        // 100% and triggered runaway auto-skip (phone, 5 Dec 2026).
        assertFalse(FilterService.isShortVideoLayout("com.google.android.youtube", emptyList(), 1080, 2312))
        assertFalse(FilterService.isShortVideoLayout("com.facebook.katana", emptyList(), 1080, 2312))
        assertFalse(FilterService.isShortVideoLayout("com.zhiliaoapp.musically", emptyList(), 1080, 2312))
    }

    @Test
    fun shortVideo_falseOnNormalFacebookFeedWithTwoPosts() {
        // Two separate posts on Facebook's feed (e.g. a top video + a 4:5 portrait ad) must NOT be
        // unioned into a fake full-screen short video (phone, 5 Dec 2026).
        val feedPosts = listOf(intArrayOf(1080, 450), intArrayOf(1080, 1200))
        assertFalse(FilterService.isShortVideoLayout("com.facebook.katana", feedPosts, 1080, 2312))
    }

    @Test
    fun shortVideo_trueOnActualFullScreenVerticalPlayer() {
        val fullVideo = listOf(intArrayOf(1080, 2100))
        assertTrue(FilterService.isShortVideoLayout("com.zhiliaoapp.musically", fullVideo, 1080, 2312))
        assertTrue(FilterService.isShortVideoLayout("com.google.android.youtube", fullVideo, 1080, 2312))
        assertTrue(FilterService.isShortVideoLayout("com.instagram.android", fullVideo, 1080, 2312))
        assertTrue(FilterService.isShortVideoLayout("com.facebook.katana", fullVideo, 1080, 2312))
        // Non-video browser app should not trigger short-video mode.
        assertFalse(FilterService.isShortVideoLayout("com.android.chrome", fullVideo, 1080, 2312))
    }

    // ---- auto-skip: never scroll horizontal pagers/drawers -----------------------------------

    @Test
    fun horizontalScrollers_neverAutoSkipped() {
        // ACTION_SCROLL_FORWARD on Facebook's ViewPager/HorizontalScrollView swiped the feed into
        // the side menu drawer (phone, 5 Dec 2026).
        assertTrue(FilterService.isHorizontalScroller("android.widget.HorizontalScrollView"))
        assertTrue(FilterService.isHorizontalScroller("androidx.viewpager.widget.ViewPager"))
        assertTrue(FilterService.isHorizontalScroller("androidx.viewpager2.widget.ViewPager2"))
        assertFalse(FilterService.isHorizontalScroller("androidx.recyclerview.widget.RecyclerView"))
    }

    // ---- Exclusions: Israeli banks/HMOs excluded, shopping/coupon apps NOT excluded ----------

    @Test
    fun exclusions_coverIsraeliBanksHmosGovWithoutOverblockingShopping() {
        // Must be excluded (no overlay at all).
        assertTrue(FilterService.isExcludedPackage("com.ideomobile.hapoalim"))
        assertTrue(FilterService.isExcludedPackage("com.ideomobile.discount"))
        assertTrue(FilterService.isExcludedPackage("com.maccabi.health"))
        assertTrue(FilterService.isExcludedPackage("com.clalit.mobile"))
        assertTrue(FilterService.isExcludedPackage("il.gov.mygov"))
        assertTrue(FilterService.isExcludedPackage("com.payboxapp"))
        assertTrue(FilterService.isExcludedPackage("com.android.settings"))
        // Generic shopping/coupon/wallet apps must NOT be accidentally excluded.
        assertFalse(FilterService.isExcludedPackage("com.example.discountshopping"))
        assertFalse(FilterService.isExcludedPackage("com.example.coupons.wallet"))
        assertFalse(FilterService.isExcludedPackage("com.facebook.katana"))
        assertFalse(FilterService.isExcludedPackage("com.android.chrome"))
    }

    @Test
    fun exclusions_brandMatchesWholeSegmentsNotMidWord() {
        // Unlisted banks are still caught by their brand segment.
        assertTrue(FilterService.isExcludedPackage("com.isracard.hatavot"))
        assertTrue(FilterService.isExcludedPackage("com.bnhp.payments.paymentsapp"))
        assertTrue(FilterService.isExcludedPackage("il.co.leumi.newapp"))
        assertTrue(FilterService.isExcludedPackage("com.leumicardnew.app"))
        assertTrue(FilterService.isExcludedPackage("il.gov.anything"))
        assertTrue(FilterService.isExcludedPackage("com.example.gov.il.portal"))
        // A brand in the middle of an unrelated word is not a bank.
        assertFalse(FilterService.isExcludedPackage("com.example.fibified"))
        assertFalse(FilterService.isExcludedPackage("com.game.otsarim"))
        assertFalse(FilterService.isExcludedPackage("com.example.leumiya"))
    }

    // ---- WhatsApp accessibility-tree image extraction ----------------------------------------

    @Test
    fun whatsAppTree_matchesPackagesAndImageClassesOnly() {
        assertTrue(FilterService.isWhatsAppPackage("com.whatsapp"))
        assertTrue(FilterService.isWhatsAppPackage("com.whatsapp.w4b"))
        assertFalse(FilterService.isWhatsAppPackage("com.facebook.katana"))

        assertTrue(FilterService.isTreeImageClass("android.widget.ImageView"))
        assertTrue(FilterService.isTreeImageClass("androidx.appcompat.widget.AppCompatImageView"))
        assertFalse(FilterService.isTreeImageClass("android.widget.ImageButton"))
        assertFalse(FilterService.isTreeImageClass("android.widget.TextView"))
    }
}
