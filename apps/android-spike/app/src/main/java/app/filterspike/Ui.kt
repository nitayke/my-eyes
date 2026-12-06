package app.filterspike

import android.app.Activity
import android.content.ActivityNotFoundException
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.PowerManager
import android.provider.Settings
import android.text.TextUtils
import android.view.View
import android.view.WindowInsets
import java.util.Locale

/** Small helpers shared by the plain-View screens. */
object Ui {
    private const val ACTION_ACCESSIBILITY_DETAILS = "android.settings.ACCESSIBILITY_DETAILS_SETTINGS"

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

    /**
     * Opens this app's system settings page (Battery -> Unrestricted, and Autostart on HyperOS/MIUI)
     * without requesting the Play-restricted REQUEST_IGNORE_BATTERY_OPTIMIZATIONS permission.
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
}
