package app.filterspike

import android.app.PendingIntent
import android.content.Intent
import android.os.Build
import android.service.quicksettings.Tile
import android.service.quicksettings.TileService
import android.text.format.DateFormat
import java.util.Date

/**
 * The quick-settings button (user, 26 Dec 2026): a tap pauses the filter for [PAUSE_MS] and it comes back by itself; another tap brings it back now.
 * Turned off in the settings, the filter cannot be turned on from here (Android lets only the user do that): the tap opens the home screen, which knows
 * what to do next. No permission is needed. Android asks for the state each time the panel opens, so nothing runs in between.
 */
class FilterTile : TileService() {

    override fun onStartListening() = draw()

    override fun onTileAdded() { Prefs(this).tileAdded = true }

    override fun onTileRemoved() { Prefs(this).tileAdded = false }

    override fun onClick() {
        if (isLocked) unlockAndRun { press() } else press()
    }

    private fun press() {
        val filter = FilterService.instance
        when {
            filter?.isFiltering != true -> return openHome()
            filter.pausedTill != 0L -> filter.resumeNow()
            else -> filter.pauseFor(PAUSE_MS)
        }
        draw()
    }

    private fun draw() {
        val tile = qsTile ?: return
        val filter = FilterService.instance
        val till = filter?.pausedTill ?: 0L
        val (label, sub) = when {
            filter?.isFiltering != true -> getString(R.string.tile_off) to getString(R.string.tile_off_sub)
            till != 0L -> getString(R.string.tile_paused, hour(this, till)) to getString(R.string.tile_paused_sub)
            else -> getString(R.string.tile_label) to getString(R.string.tile_on)
        }
        tile.label = label
        tile.subtitle = sub
        tile.contentDescription = "$label, $sub"
        tile.state = if (filter?.isFiltering == true && till == 0L) Tile.STATE_ACTIVE else Tile.STATE_INACTIVE
        tile.updateTile()
    }

    private fun openHome() {
        val home = Intent(this, HomeActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        if (Build.VERSION.SDK_INT >= 34) {
            startActivityAndCollapse(PendingIntent.getActivity(this, 0, home, PendingIntent.FLAG_IMMUTABLE))
        } else {
            @Suppress("DEPRECATION", "StartActivityAndCollapseDeprecated")
            startActivityAndCollapse(home)
        }
    }

    companion object {
        const val PAUSE_MS = 15 * 60_000L

        /** "14:30", in the phone's own way of writing the hour. */
        fun hour(c: android.content.Context, at: Long): String = DateFormat.getTimeFormat(c).format(Date(at))
    }
}
