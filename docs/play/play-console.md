# טיוטות ל-Play Console (closed testing)

כל מה שמדביקים ב-Play Console לבטא הסגורה. הרקע וההחלטות ב-[spec 8.4](../spec.md). מה שרק
המפתח יכול לעשות: [checklist.md](checklist.md).

עקרונות לכל הטקסטים:
- אותו ניסוח על שירות הנגישות בכל מקום: מסך הגילוי באפליקציה (`disclosure_*` ב-
  `apps/android-spike/app/src/main/res/values/strings.xml`), דף החנות, מדיניות הפרטיות וטופס ההצהרה.
- בלי שום תוכן או תמונה מינית בדף החנות ובצילומי המסך. מנסחים כ"סינון ושמירת עיניים".
- השם: "עיניי", בלי "(בטא)" (המשתמש, 24 בדצמבר 2026; spec 8.1). שם האפליקציה ב-Play אפשר לשנות בכל עדכון, את ה-package
  (`app.enay`) לא.

---

## 1. פרטי האפליקציה (Create app)

| שדה | ערך |
|---|---|
| App name | עיניי |
| Default language | Hebrew – iw-IL |
| App or game | App |
| Free or paid | Free (**שימו לב:** אפליקציה שסומנה Free לא יכולה להפוך ל-Paid, ואם יוחלט לגבות על הסינון זה יהיה מנוי בתוך האפליקציה. עוד לא הוחלט, spec 1.4.1) |
| Category | Tools (או Productivity) |
| Contact email | enay.app@gmail.com |
| Package | `app.enay` (נקבע בהעלאה הראשונה, לתמיד) |

## 2. דף החנות

**שם (עד 30 תווים):** עיניי

**תיאור קצר (עד 80 תווים):**
> מכסה תמונות לא צנועות על המסך. הכול רץ על הטלפון, ושום תמונה לא יוצאת ממנו.

**תיאור מלא:**
> עיניי עוזרת לשמור על העיניים בלי לוותר על הטלפון. האפליקציה בודקת את התמונות שמופיעות
> על המסך, ומכסה את מה שבחרתם לא לראות. אינסטגרם, כרום ווואטסאפ ממשיכים לעבוד כרגיל, ורק
> התמונה הבעייתית מכוסה.
>
> ✓ הכול על הטלפון: מודל בינה מלאכותית שרץ על המכשיר עצמו. בלי VPN, בלי תעודת הצפנה ובלי שרת שהגלישה עוברת דרכו.
> ✓ פרטיות מלאה: שום צילום מסך, תמונה או טקסט מהמסך לא נשמרים ולא יוצאים מהטלפון מעצמם. רק אם תבחרו לדווח על כיסוי מיותר אחרי שחשפתם תמונה, התמונה הזו בלבד תצורף לטיוטת מייל באפליקציית המייל שלכם. בנוסף, רק אם תסכימו, נשלחים פעם ביום נתונים מצטברים בלי שום מזהה, כדי לשפר את הדיוק (אפשר להתחרט בכל רגע ולראות בהגדרות בדיוק מה נשלח).
> ✓ שלוש רמות סינון, מעירום בלבד ועד סינון מורחב, ובורר רגישות.
> ✓ בלי כיסויים בבנקים: באפליקציות בנקים, תשלומים, קופות חולים ושירותי ממשלה לא מוצג שום כיסוי.
> ✓ בשליטה שלכם: אפשר לכבות את הסינון בכל רגע בהגדרות הנגישות, ולהסיר את האפליקציה כרגיל.
>
> **שימוש בשירות הנגישות (AccessibilityService API):**
> כדי לראות מה מוצג על המסך ולכסות תמונות בזמן אמת, האפליקציה משתמשת ב-API של שירותי הנגישות
> של אנדרואיד. השירות מצלם את האפליקציה הפתוחה כשהמסך משתנה, וקורא את רשימת החלונות ואת מבנה
> החלון (איפה יש תמונות). הצילום נבדק על הטלפון ונמחק מיד. שום צילום מסך, תמונה או טקסט
> מהמסך לא נשמרים ולא נשלחים מעצמם (החריג היחיד הוא ביוזמתכם: כפתור דיווח על תמונה שכבר חשפתם מצרף אותה בלבד לטיוטת מייל באפליקציית המייל שלכם).
> רק אם תסכימו, נאספים דרך השירות ונשלחים אלינו פעם ביום: אפליקציות מותקנות (עד 6, מתוך רשימה קבועה של אפליקציות
> נפוצות, המובילות במספר הכיסויים), נתוני אבחון, נתוני ביצועים, ופעולות באפליקציה כמו מספר הכיסויים והלחיצות. המטרה: למדוד
> כיסויים מיותרים, לשפר את הדיוק ולמצוא תקלות.
> לפני ההפעלה מוצג באפליקציה הסבר מלא, והשירות לא פועל בלי אישור שלכם.
>
> המודל ממשיך להשתפר דרך עדכוני האפליקציה. לפעמים יהיה כיסוי מיותר, ולפעמים תמונה תתפספס.
> נשמח למשוב: enay.app@gmail.com

**גרפיקה (חובה):**
- אייקון 512×512 PNG: `graphics/icon-512.png` (העין מאייקון האפליקציה, בלי טקסט ובלי שם).
- Feature graphic 1024×500: `graphics/feature-1024x500.png` (אותה עין על שחור, בלי טקסט, כי השם עוד לא סופי).
- חמש תמונות לטלפון, 1080×1920, ב-`screenshots/` (24 בדצמבר 2026), לפי הסדר: כיסוי בתוך פיד, שאלות נפוצות, עוד שאלות, בחירת הרמה,
  פרטיות. נבנות מ-`screenshots/src/shots.html` עם `screenshots/src/render.py`. מסך ההגדרות הוא צילום אמיתי של 0.6.0 (`src/settings_phone.png`).
  הפיד מאויר. בלי דמויות ובלי מחיר (גוגל לא מאשרת מחיר בתמונות). תשובה שמשתנה ב-`faq.md` מעדכנים גם שם.

## 3. App content (הצהרות)

### 3.1 Privacy policy
`https://nitayke.github.io/enay-app/privacy.html` (פורסם 15 בדצמבר 2026 בריפו הציבורי `nitayke/enay-app`, GitHub Pages). לעדכון: `make_privacy_html.py`, להעתיק את ה-HTML ל-`index.html` ול-`privacy.html` שם, ולדחוף.

### 3.2 App access
"All functionality is available without special access" אין התחברות. כדאי בכל זאת להוסיף הוראות
לבודק (Other instructions), באנגלית:
> No account or login. Open the app, tap "הפעלת הסינון" (Enable filtering), read the disclosure
> and tap "אני מסכים/ה" (I agree). Android opens Settings > Accessibility: enable "עיניי"
> (Enay). Then open any app with photos, e.g. a public Wikipedia article about swimwear in
> Chrome, and scroll: photos that match the chosen level are covered with a matte box. Level 2 is
> the default. The service can be turned off at any time in Settings > Accessibility.
> Optional statistics: a separate consent page after the disclosure. Nothing is shared unless the user taps "אני מסכים/ה לשתף" (I agree
> to share); "לא, תודה" (No, thanks) continues without it. In the app, Settings > "נתונים סטטיסטיים" (Statistics) has a switch and "מה נשלח בפעם האחרונה"
> (What was sent last time), which shows the exact report.

### 3.3 Ads
No.

### 3.4 Content rating
שאלון IARC. קטגוריה: Utility / Productivity / Communication / Other. התשובות: אין אלימות, אין מין
או עירום *מוצגים על ידי האפליקציה*, אין הימורים, אין תוכן של משתמשים שמשותף, אין רכישות דיגיטליות
בבטא, אין שיתוף מיקום. האפליקציה מכסה תוכן ולא מציגה אותו.

### 3.5 Target audience and content
- גיל יעד: **18 ומעלה בלבד.** לא לסמן גילאים צעירים: זה מכניס לדרישות Families, ובקרת הורים
  נדחית ל-2.0 (spec 8.4.2 סעיף 7).
- "Appeals to children": No.

### 3.6 Data safety
> ✅ **הוגש במסוף (15 בדצמבר 2026)** כמו בטבלה, עם Purpose = Analytics בלבד לכל ארבעת הסוגים (המדדים לא מפעילים שום תכונה). שאר הטפסים של App content מולאו באותו יום: מדיניות פרטיות, Sign-in details = אין, Ads = No, 18+, Government/Financial/Health = No, Advertising ID = No, דירוג תוכן (All other app types, הכול No: ESRB Everyone, PEGI 3).
> 🆕 **15 בדצמבר 2026:** עודכן למדדים המצטברים בהסכמה (spec 6.2.8, [metrics.md](../metrics.md)). הגרסה הראשונה
> שעולה ל-Play כבר כוללת אותם, ולכן "No data collected" כבר לא נכון.

| שאלה | תשובה |
|---|---|
| Does your app collect or share any of the required user data types? | **Yes** |
| Is all of the user data collected by your app encrypted in transit? | **Yes** (HTTPS בלבד) |
| Do you provide a way for users to request that their data is deleted? | **No**, עם ההסבר: אין חשבון ואין מזהה, ולכן אי אפשר למצוא את הדיווחים של אדם מסוים. אפשר לכבות את השליחה בכל רגע, והדיווחים נמחקים אחרי 12 חודשים. (לבדוק מה הטופס מאפשר; אם הוא דורש Yes, לכתוב שבקשה במייל תטופל, ולהסביר שאין דרך לזהות דיווחים) |

**סוגי המידע (כל אחד: Collected, לא Shared, Optional, לא Processed ephemerally):**

| קטגוריה → סוג | למה | Purpose |
|---|---|---|
| App activity → **App interactions** | הקשות על "הצג את התמונה", לחיצות ארוכות, "כסה שוב", מספר כיסויים | Analytics |
| App activity → **Installed apps** (שמרני) | עד 6 האפליקציות המובילות של היום, מתוך רשימה סגורה של כ-30 (metrics.md סעיף 4), מגלות באילו מהן השתמשו הכי הרבה באותו יום. סימון שמרני: עדיף לסמן מאשר להיתפס בהסתרה | Analytics |
| App info and performance → **Diagnostics** | ניתוקים ועליות מחדש של השירות, סריקות שנזרקו | Analytics |
| App info and performance → **Other app performance data** | זמני סריקה וזמני מודל (חציון ו-p90); 🆕 סכמה 2: שניות מעבד של האפליקציה, דקות מסך דלוק בזמן הסינון, סריקות בזמן התחממות | Analytics |

- **לא לסמן:** Device or other IDs (אין שום מזהה; דגם הטלפון וגרסת אנדרואיד אינם מזהים), Personal info,
  Location, Web browsing, Messages, Photos and videos, Files.
- **"Is this data collected, shared, or both?"** Collected בלבד. Supabase הוא ספק שירות שמעבד בשמנו, וזה לא
  נחשב Shared לפי הגדרות Play.
- **"Is this data processed ephemerally?"** No (נשמר עד 12 חודשים).
- **"Is collection required or optional?"** Optional: כבוי עד שהמשתמש לוחץ "אני מסכים/ה לשתף" בדף ההסכמה שאחרי מסך הגילוי (המשתמש, 29 בדצמבר 2026), ואפשר לכבות במתג בהגדרות.
- 🆕 **סכמה 2 (17 בדצמבר 2026) לא דורשת שינוי בטופס:** שלושת השדות החדשים נכנסים ל-Other app performance data, שכבר מסומן, ו-Optional עדיין נכון. עדכון דרך ה-API (`applications.dataSafety`) מחליף את כל ההצהרה בקובץ CSV, ולכן הבסיס הוא ה-CSV שיוצא מהמסוף ב-17 בדצמבר: [data_safety.csv](data_safety.csv). לחשבון השירות ניתנה באותו יום ההרשאה Manage policy declarations. שינוי: עורכים את ה-CSV ומריצים `apps/android-spike/tools/play_data_safety.py --commit`.
- **לפני כל שינוי** ברשימת השדות: לעדכן את הטבלה הזו, את מדיניות הפרטיות ואת `docs/metrics.md` **לפני** העדכון.
- הרשאת `INTERNET` היא ההרשאה היחידה במניפסט הממוזג של `playRelease` (נבדק 15 בדצמבר 2026); 🆕 מהגרסה שתכלול את שינויי 26 בדצמבר נוספת `POST_NOTIFICATIONS`, להתראה אחת כשהסינון נעצר. היא לא משנה את טופס ה-Data safety.

### 3.7 Government apps / Financial features / Health / News
None / No.

### 3.8 Advertising ID
No (אין שימוש). אם Play שואל על `AD_ID`: האפליקציה לא מצהירה על ההרשאה.

### 3.9 Sensitive permissions and APIs → Accessibility API
טופס ההצהרה (Permissions declaration). טיוטת תשובות באנגלית:

**Is your app an accessibility tool (isAccessibilityTool)?** No. The flag is set to `false`.

**Describe your app's core functionality that uses the AccessibilityService API:**
> The app is a self-chosen, on-device image filter for adults who want to avoid seeing immodest
> images (a "guard your eyes" tool for religious users). The AccessibilityService is the core
> feature: it takes a screenshot of the foreground app window (takeScreenshotOfWindow /
> takeScreenshot) when the screen changes, runs an on-device image classifier on the photo regions,
> and draws opaque cover overlays (TYPE_ACCESSIBILITY_OVERLAY) over images that match the filter
> level the user chose. The window list and the foreground package name are used only to capture
> the right window and to show no overlay at all in banking, payment, health and government apps.
> Screenshots are processed in memory and discarded immediately. Screenshots and screen content are never stored in the background,
> transmitted automatically or shared. The sole exception is user-initiated: after the user reveals a falsely covered photo, a mail-report button appears next to "cover again"; tapping it captures and crops only that photo to a single temporary cache file and opens a draft in the user's own email app (sent only if the user taps Send). Only if the user agrees (a separate consent page), aggregated daily data is
> sent once a day: numbers of covers, taps that reveal or re-cover an image, scan times, CPU seconds used by the app, screen-on minutes while filtering,
> scans made while the phone was thermally throttled, app and Android version,
> phone model, filter level and days since install. Covers, reveals and re-covers are counted separately for up to six
> apps per day: the day's top apps by covers, chosen only from a fixed allowlist of about 30 common photo-heavy apps
> (social networks, browsers, news and shopping apps such as Instagram, YouTube, Chrome, ynet and AliExpress). So a
> report shows which of these listed apps were used most that day; every other app is counted as "other", without its
> name, and an app outside the allowlist is never named. Reports contain no images, screen text, URLs,
> names, exact times or identifiers of any kind (no account, no install ID), and the app shows the exact last report
> to the user. The service does not read typed text and never plans or takes actions on its own. It does two fixed
> things, both only on the user's own choice: (1) "Skip a short video" (off by default): when a short video the
> user is watching is covered, it scrolls to the next one; (2) on a screen that is protected from screenshots the app asks the user
> whether to show it, and "Back" performs the system Back action (the user may ask to remember that answer).
> It never prevents the user from disabling the service or
> uninstalling the app.

**Why can't a narrower API (MediaProjection) do this?** (אם נשאל, או בתיאור)
> MediaProjection requires a fresh consent dialog on every start (Android 14+) and shows a
> persistent recording indicator, so a filter that must run all day is not usable. Its capture
> includes our own cover overlays, so content under a cover can never be re-checked. Non-
> accessibility overlays above 80% opacity block touches on Android 12+, so covers that hide an
> image would break normal phone use. Only the AccessibilityService provides window capture that
> excludes our overlays and trusted overlays that let touches through.

**שאלות הטופס (נבדק מול answer/10964491 ב-24 בדצמבר 2026):**
- "Why does your app need to use the Accessibility Services API?" → **App functionality** ו-**Analytics** (המספרים לפי אפליקציה מגיעים מהשירות).
- "Do you collect and/or share personal or sensitive data using the accessibility capabilities?" → **Yes**, כמו ב-Data safety:
  App interactions, Installed apps, Diagnostics, Other app performance data. לא Photos ולא Messages: הם נבדקים בטלפון ולא יוצאים ממנו.
- קישור לסרטון: חובה.
- **מולא ונשמר במסוף ב-24 בדצמבר 2026** עם התשובות האלה. בטופס אין שדה לתיאור חופשי, ולכן הטקסטים שלמעלה לא נשלחו; הם מוכנים לתשובה אם גוגל תשאל. הביקורת מתחילה רק כששולחים גרסה בבדיקה סגורה או ב-Production.

**Prominent disclosure:** in-app, shown before the user is sent to accessibility settings; the
service stays idle until the user taps "I agree" (`DisclosureActivity`). It stands alone: Google does not allow it to be combined
with other data disclosures, so the consent to send the statistics is a page of its own after it (24 Dec 2026). **Rejected on 29 Dec 2026 (0.6.3):** the disclosure
did not name Diagnostics, Other app performance data and Installed apps. Since 0.6.7 it names all four declared types and their purpose, and
sharing is off until the user agrees. Consent can be withdrawn
in the app.

**Video link:** https://www.youtube.com/watch?v=ujbXlwuiXEw (unlisted, 29 Dec 2026, filmed on 0.6.7 with the new disclosure and consent pages).

> נבדק במסמכי Google (15 בדצמבר 2026): ההצהרה נדרשת לכל אפליקציה שמכוונת ל-API 31 ומעלה עם AccessibilityService, ולא לפי מסלול. "Permission requests are evaluated during the release process" (answer/9859455). אין במסמכים פטור מפורש לבדיקה פנימית ואין זמני ביקורת להצהרה. לכן מניחים שגם הבדיקה הפנימית מחכה לאישור ההצהרה.

## 4. תסריט לסרטון ההדגמה (30–90 שניות)
מקליטים את מסך הטלפון (מקליט המסך המובנה), מעלים ל-YouTube כ-**Unlisted**, ומדביקים את הקישור
בטופס. בלי תוכן מיני, גם לא מתחת לכיסוי. לא מצלמים פיד אישי.
1. פתיחת האפליקציה ממגירת האפליקציות (התקנה חדשה). מסך הפתיחה, ולחיצה על "בואו נתחיל".
2. נפתח מסך הגילוי. **גוללים לאט על כולו**, בלי לקפוץ.
2א. **קודם "לא עכשיו":** מגיעים למסך הבית, "הסינון כבוי", ומראים שהשירות נשאר כבוי ושאין כיסויים. Google דורשת שהסרטון יראה גם את הזרימה בלי הסכמה (answer/10964491, 15 בדצמבר 2026). אחר כך "הפעלת הסינון", שפותח שוב את מסך הגילוי.
3. "אני מסכים/ה". נפתח דף ההסכמה לשיתוף נתונים: גוללים לאט על כולו, ואז "אני מסכים/ה לשתף" והמדריך. אחר כך, בסוף הסרטון, מראים שאפשר לכבות את השיתוף בהגדרות. אנדרואיד פותח את הגדרות הנגישות. הפעלת השירות ואישור.
4. חזרה לאפליקציה: "הסינון פעיל". מראים את רמות הסינון.
5. כרום → הערך Beach volleyball בוויקיפדיה האנגלית: התמונה הראשית מכוסה, הטקסט סביבה ניטרלי. גוללים מעט הלוך ושוב. לא לרדת
   עד הסמל האולימפי: הוא כוסה בטעות בזמן גלילה (24 בדצמבר 2026).
6. הגדרות → נגישות → כיבוי השירות ואישור "עצירה". חזרה לאפליקציה: הסינון כבוי.

בלי אפליקציית בנק: גוגל לא דורשת את זה, ופתיחה שלה חושפת מידע אישי. כתוביות באנגלית בפס מעל המסך, כדי שלא יסתירו את הגילוי.

## 5. הזמנה לבודקים (טיוטה לבדיקה פתוחה בקבוצות)
> היי! בניתי אפליקציית אנדרואיד חדשה לשמירת עיניים בשם **עיניי**: היא מכסה אוטומטית תמונות לא צנועות על המסך — באינסטגרם, בוואטסאפ, בכרום ובשאר האפליקציות — בזמן ששאר המסך עובד כרגיל.
>
> ✓ הכול רץ על הטלפון עצמו (AI מקומי) — בלי VPN, בלי האטה, ואף תמונה לא יוצאת מהמכשיר.
> ✓ שלוש רמות סינון לבחירה, בלי נעילות ובלי הפרעה בבנקים.
> ✓ חינם בתקופת ההשקה.
>
> האפליקציה עלתה עכשיו לבדיקה פתוחה ב-Google Play (לאנדרואיד 11 ומעלה), ואשמח מאוד שתנסו ותכתבו לי איך זה עובד אצלכם (אפשר ישירות מכפתור "לכתוב לנו" באפליקציה):
> [קישור ההצטרפות מ-Google Play]
