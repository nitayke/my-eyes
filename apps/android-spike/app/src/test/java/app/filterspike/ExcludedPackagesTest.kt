package app.filterspike

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Banks, payments, HMOs and government are never scanned (spec 3.2.4). The ids are from the store pages, 25 Dec 2026. */
class ExcludedPackagesTest {

    @Test
    fun realBanks_areExcluded() = assertExcluded(
        "com.ideomobile.hapoalim", "com.bnhp.businessapp", "com.ideomobile.hmarket",
        "com.leumi.leumiwallet", "com.pepper.ldb",
        "com.ideomobile.discount", "com.ideomobile.DiscountBusiness",
        "com.ideomobile.mercantile", "com.ideomobile.MercantileBusiness",
        "com.MizrahiTefahot.nh",
        "com.fibi.nativeapp", "com.otsar.nativeapp", "com.masad.nativeapp", "com.pagi.nativeapp", "com.ubank.nativeapp",
        "il.co.yahav.mobbanking", "com.bankjerusalem", "il.co.firstdigitalbank", "com.esh.bank_il",
    )

    @Test
    fun realPaymentApps_areExcluded() = assertExcluded(
        "com.bnhp.payments.paymentsapp", "com.payboxapp", "com.paybox.kids",
        "com.isracard.hatavot", "com.americanexpress.android", "com.ideomobile.leumicard", "com.onoapps.cal4u",
        "com.google.android.apps.walletnfcrel", "com.paypal.android.p2pmobile", "com.paypal.merchant.client",
        "com.revolut.revolut", "com.transferwise.android", "com.payoneer.android", "com.remitly.androidapp",
    )

    @Test
    fun realHealthAndGovernmentApps_areExcluded() = assertExcluded(
        "clalit.android", "com.ideomobile.maccabi", "org.meuhedet.android", "leumit.mobile",
        "com.govil.mygov", "com.police.civilapp", "com.myJourney", "il.gov.ims.app",
        "il.co.sheba.app", "com.assuta.mobile", "com.ichilov.app", "com.hadassah.portal",
        "com.rambam.health", "com.mda.mdais", "com.alert.meserhadash",
    )

    @Test
    fun financeInsuranceAndPasswordManagers_areExcluded() = assertExcluded(
        "com.israelpost.bank", "il.co.israelpost.mobile", "com.pepper.pay", "il.co.max.app",
        "il.co.ibi.trade", "il.co.meitav.trade", "il.co.altshuler.app", "com.harel.mobile",
        "il.co.fnx.mobile", "il.co.migdal.mobile", "il.co.menoramivt.mobile", "il.co.clalbit.mobile",
        "io.riseup.app", "com.ravkavonline.app", "com.hopon.ravpass",
        "com.google.android.apps.authenticator2", "com.azure.authenticator", "com.authy.authy",
        "com.1password.android", "com.x8bit.bitwarden", "com.kunzisoft.keepass.free",
        "com.dashlane", "com.lastpass.lpandroid",
    )

    @Test
    fun overlayPackages_includeNonDefaultKeyboardsAndGms() {
        assertTrue("com.google.android.gms" in FilterService.OVERLAY_PKGS)
        assertTrue("com.samsung.android.honeyboard" in FilterService.OVERLAY_PKGS)
        assertTrue("com.touchtype.swiftkey" in FilterService.OVERLAY_PKGS)
    }

    @Test
    fun appsWithPhotos_stayFiltered() {
        for (pkg in listOf("com.whatsapp", "com.instagram.android", "com.facebook.katana", "com.zhiliaoapp.musically",
            "com.google.android.youtube", "com.android.chrome", "com.zzkko", "com.alibaba.aliexpresshd", "com.wolt.android",
            "net.skyscanner.android.main")) assertFalse(pkg, FilterService.isExcludedPackage(pkg))
    }

    /** The package is compared in lower case, so an entry with a capital letter would never match. */
    @Test
    fun lists_areLowerCase() {
        for (s in FilterService.EXCLUDE_PACKAGES + FilterService.EXCLUDE_KEYWORDS) assertEquals(s.lowercase(), s)
    }

    /** Only some keyboards have "inputmethod" in their package; the others are known by the system's setting. */
    @Test
    fun keyboardPackage_isTheSettingsPackagePart() {
        assertEquals("com.samsung.android.honeyboard", FilterService.keyboardPackage("com.samsung.android.honeyboard/.service.HoneyBoardService"))
        assertEquals("com.touchtype.swiftkey", FilterService.keyboardPackage("com.touchtype.swiftkey/com.touchtype.KeyboardService"))
        assertNull(FilterService.keyboardPackage(null))
        assertNull(FilterService.keyboardPackage(""))
    }

    private fun assertExcluded(vararg pkgs: String) {
        for (pkg in pkgs) assertTrue(pkg, FilterService.isExcludedPackage(pkg))
    }
}
