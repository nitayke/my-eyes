package app.filterspike

import android.app.Activity
import android.app.AppOpsManager
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.provider.Settings
import android.text.TextUtils
import android.view.View
import android.view.WindowInsets
import androidx.core.view.WindowCompat
import java.util.Locale

/** Small helpers shared by the plain-View screens. */
object Ui {
    private const val ACTION_ACCESSIBILITY_DETAILS = "android.settings.ACCESSIBILITY_DETAILS_SETTINGS"
    private const val ACTION_PRIVATE_DNS = "android.net.conn.PRIVATE_DNS"

    /**
     * Draws behind the system bars before Android 15, which always does it (targetSdk 35+). The see-through bars and the light icons come from
     * the theme. Not androidx `enableEdgeToEdge()`: it sets the bar colours in code and SHORT_EDGES, which Play reports as deprecated.
     */
    fun edgeToEdge(a: Activity) {
        if (Build.VERSION.SDK_INT < 35) WindowCompat.setDecorFitsSystemWindows(a.window, false)
    }

    /** targetSdk 35+ is always edge-to-edge: keep content clear of the system bars. */
    fun padForSystemBars(v: View) {
        val base = intArrayOf(v.paddingLeft, v.paddingTop, v.paddingRight, v.paddingBottom)
        v.setOnApplyWindowInsetsListener { view, insets ->
            val b = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
            view.setPadding(base[0] + b.left, base[1] + b.top, base[2] + b.right, base[3] + b.bottom)
            insets
        }
    }

    /**
     * Lays the screen out in the direction of the language its strings are actually in
     * (`ui_language` of the values folder Android picked), not the phone's locale: Hebrew
     * strings on an English phone stay right-to-left, and a later values-en stays left-to-right.
     */
    fun applyLanguageDirection(v: View) {
        val lang = v.context.getString(R.string.ui_language)
        v.layoutDirection = TextUtils.getLayoutDirectionFromLocale(Locale.forLanguageTag(lang))
    }

    fun serviceComponent(c: Context) = ComponentName(c, FilterService::class.java)

    /** Whether Android has our service switched on (independent of consent). */
    fun isServiceEnabled(c: Context): Boolean {
        val enabled = Settings.Secure.getString(c.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES)
            ?: return false
        val me = serviceComponent(c)
        return enabled.split(':').any { ComponentName.unflattenFromString(it) == me }
    }

    /** Opens our service's own page in accessibility settings, or the general list. */
    fun openAccessibilitySettings(a: Activity) {
        // Not in the public SDK, but AOSP and most OEM settings apps handle it; the general
        // accessibility list is the fallback.
        val details = Intent(ACTION_ACCESSIBILITY_DETAILS)
            .putExtra(Intent.EXTRA_COMPONENT_NAME, serviceComponent(a).flattenToString())
        try {
            a.startActivity(details)
        } catch (e: ActivityNotFoundException) {
            a.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        } catch (e: SecurityException) {
            a.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }
    }

    /** True when Android is not restricting this app in Doze / App Standby. */
    fun isIgnoringBatteryOptimizations(c: Context): Boolean =
        c.getSystemService(PowerManager::class.java)?.isIgnoringBatteryOptimizations(c.packageName) == true

    /** Xiaomi, Redmi and POCO phones: a red accessibility warning, and one more background switch ([autostartAllowed]). */
    val isXiaomi: Boolean get() = Build.MANUFACTURER.equals("Xiaomi", ignoreCase = true)

    /** Samsung One UI phones: selecting "Unrestricted" under Battery also keeps the app out of Sleeping Apps. */
    val isSamsung: Boolean get() = Build.MANUFACTURER.equals("samsung", ignoreCase = true)

    /** MIUI/HyperOS app-op behind the "Autostart" switch (not in the SDK). */
    private const val MIUI_OP_AUTO_START = 10008

    /**
     * HyperOS/MIUI "Autostart": false when the switch is off, null when unknown (not a Xiaomi phone,
     * or the hidden call failed). Phone, 17 Dec 2026: clearing Recents (OneKeyClean/SwipeUpClean) kills our
     * process even with battery "No restrictions"; with Autostart off Android never restarts the accessibility
     * service (it stays "crashed" until the user toggles it), with Autostart on it is back in under a minute.
     */
    fun autostartAllowed(c: Context): Boolean? {
        if (!isXiaomi) return null
        return runCatching {
            val ops = c.getSystemService(AppOpsManager::class.java)
            val m = AppOpsManager::class.java.getMethod(
                "checkOpNoThrow", Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, String::class.java,
            )
            m.invoke(ops, MIUI_OP_AUTO_START, Process.myUid(), c.packageName) as Int == AppOpsManager.MODE_ALLOWED
        }.getOrNull()
    }

    /** What still lets the phone stop the filter in the background: battery limits, then Xiaomi's Autostart off (or unknown until visited). */
    fun backgroundStep(c: Context): BackgroundStep =
        HomeStatus.backgroundStep(
            batteryFree = isIgnoringBatteryOptimizations(c),
            autostart = autostartAllowed(c),
            xiaomi = isXiaomi,
            autostartConfirmed = Prefs(c).autostartConfirmed,
        )

    /**
     * Opens this app's system settings page (Battery -> Unrestricted) without requesting the Play-restricted
     * REQUEST_IGNORE_BATTERY_OPTIMIZATIONS permission.
     */
    fun openBatterySettings(a: Activity) {
        val appInfo = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS)
            .setData(Uri.fromParts("package", a.packageName, null))
        try {
            a.startActivity(appInfo)
        } catch (_: ActivityNotFoundException) {
            runCatching { a.startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS)) }
        }
    }

    /**
     * Opens the Security app's "Autostart" list, where the user flips our switch: HyperOS's app info page has none
     * (Redmi 13, 17 Dec 2026). Where that list does not open, the app info page does.
     */
    fun openAutostartSettings(a: Activity) {
        val list = Intent().setComponent(
            ComponentName("com.miui.securitycenter", "com.miui.permcenter.autostart.AutoStartManagementActivity"),
        )
        if (runCatching { a.startActivity(list) }.isFailure) openBatterySettings(a)
    }

    /**
     * Opens the system Private DNS page directly where exported (e.g. HyperOS), falling back to
     * Network & Internet / Wireless settings, then general Settings (spec 4.2.6).
     */
    fun openPrivateDnsSettings(a: Activity) {
        val candidates = listOf(
            Intent(ACTION_PRIVATE_DNS),
            Intent(Settings.ACTION_WIRELESS_SETTINGS),
            Intent(Settings.ACTION_SETTINGS),
        )
        for (intent in candidates) {
            if (runCatching { a.startActivity(intent) }.isSuccess) return
        }
    }
}
