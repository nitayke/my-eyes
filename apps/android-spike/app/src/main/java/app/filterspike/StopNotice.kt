package app.filterspike

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.BroadcastReceiver
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log

/**
 * One quiet notification when the filter stopped and did not come back by itself (user, 26 Dec 2026): without it the covers just end, and nobody notices.
 *
 * Nothing waits for it in the background. When the service ends, after an update of the app and every [EVERY_MS], Android wakes [StopCheck] for one short
 * look. After a restart of the phone nobody looks until the service is back or the app is opened (that would take one more permission). Not verified yet: a
 * Xiaomi phone with "Autostart" off may not wake us at all, so the last step of the setup guide stays important.
 */
object StopNotice {
    /** The notification opens the home screen with this, and it goes on to the guide that turns the filter on again. */
    const val EXTRA_TURN_ON = "turnOn"

    private const val CHANNEL = "filter_state"
    private const val NOTICE = 4101
    private const val JOB_SOON = 4101
    private const val JOB_REGULAR = 4102
    /** A stopped service gets the time to come back ([HomeStatus.RETURN_MS]) and a little more. */
    private const val LOOK_AFTER_MS = HomeStatus.RETURN_MS + 15_000L
    private const val LOOK_BEFORE_MS = 10 * 60_000L
    private const val EVERY_MS = 6 * 60 * 60_000L
    /** Our own "turn off" was pressed this long ago or less: whoever turned it off knows. */
    private const val TURN_OFF_MS = 10 * 60_000L

    /** Said once for every stop, only to somebody who agreed to the filter and for whom it worked before. Pure (JVM tests). */
    fun isDue(consented: Boolean, ranBefore: Boolean, running: Boolean, told: Boolean): Boolean = consented && ranBefore && !running && !told

    /** The switch was turned off by the user, on the way from our own button. Pure (JVM tests). */
    fun userKnows(turnOffAt: Long, now: Long, switchedOn: Boolean): Boolean = !switchedOn && turnOffAt != 0L && now - turnOffAt in 0..TURN_OFF_MS

    /** Android 13+ asks the user first; before that notifications are allowed. */
    fun mayNotify(c: Context): Boolean =
        Build.VERSION.SDK_INT < 33 || c.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED

    /** The service runs (again): the next stop is a new one. */
    fun onConnected(c: Context) {
        Prefs(c).stopTold = false
        runCatching {
            c.getSystemService(NotificationManager::class.java)?.cancel(NOTICE)
            val jobs = c.getSystemService(JobScheduler::class.java) ?: return
            jobs.cancel(JOB_SOON)
            if (jobs.getPendingJob(JOB_REGULAR) == null) jobs.schedule(job(c, JOB_REGULAR).setPeriodic(EVERY_MS).setPersisted(true).build())
        }
    }

    /** The service ended: turned off, stopped by the phone, or the app is being updated. */
    fun onStopped(c: Context) {
        val prefs = Prefs(c)
        if (userKnows(prefs.turnOffAt, System.currentTimeMillis(), Ui.isServiceEnabled(c))) prefs.stopTold = true
        lookSoon(c)
    }

    fun lookSoon(c: Context) {
        runCatching {
            c.getSystemService(JobScheduler::class.java)
                ?.schedule(job(c, JOB_SOON).setMinimumLatency(LOOK_AFTER_MS).setOverrideDeadline(LOOK_BEFORE_MS).build())
        }
    }

    private fun job(c: Context, id: Int) = JobInfo.Builder(id, ComponentName(c, StopCheck::class.java))

    fun check(c: Context) {
        val prefs = Prefs(c)
        if (!isDue(prefs.consented, Stats.everActive(c), FilterService.instance != null, prefs.stopTold) || !mayNotify(c)) return
        prefs.stopTold = true
        Log.i("FilterSpike", "the filter is off: telling the user once")
        show(c)
    }

    private fun show(c: Context) {
        val nm = c.getSystemService(NotificationManager::class.java) ?: return
        // LOW: no sound and no pop-up.
        nm.createNotificationChannel(NotificationChannel(CHANNEL, c.getString(R.string.stop_channel), NotificationManager.IMPORTANCE_LOW))
        val open = Intent(c, HomeActivity::class.java).putExtra(EXTRA_TURN_ON, true)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        val text = c.getString(R.string.stop_text)
        nm.notify(NOTICE, Notification.Builder(c, CHANNEL)
            .setSmallIcon(R.drawable.ic_eye_off)
            .setContentTitle(c.getString(R.string.stop_title))
            .setContentText(text)
            .setStyle(Notification.BigTextStyle().bigText(text))
            .setContentIntent(PendingIntent.getActivity(c, NOTICE, open, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT))
            .setVisibility(Notification.VISIBILITY_SECRET)   // nobody else's business: not on the lock screen
            .setLocalOnly(true)
            .setAutoCancel(true)
            .build())
    }
}

/** One look, a few milliseconds: is the filter running? */
class StopCheck : JobService() {
    override fun onStartJob(p: JobParameters?): Boolean { StopNotice.check(this); return false }
    override fun onStopJob(p: JobParameters?) = false
}

/** The app was updated or the phone booted: Android stops the service and should start it again. */
class UpdateReceiver : BroadcastReceiver() {
    override fun onReceive(c: Context, i: Intent) {
        if (i.action == Intent.ACTION_MY_PACKAGE_REPLACED || i.action == Intent.ACTION_BOOT_COMPLETED) StopNotice.lookSoon(c)
    }
}
