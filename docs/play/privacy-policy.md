# מדיניות פרטיות – עיניי

> טיוטה לפרסום. צריך להעלות אותה לכתובת ציבורית (ראו [checklist.md](checklist.md)), למלא את
> הפרטים בסוגריים המרובעים, ולהדביק את הכתובת ב-Play Console ובקבוע `PRIVACY_POLICY_URL`
> ב-`HomeActivity.kt`. השם "עיניי" בלי "(בטא)" מ-24 בדצמבר 2026 (spec 8.1). כשמשנים שם, מעדכנים גם כאן.

**עדכון אחרון:** 3 בינואר 2027 · **מפתח:** נתאי קסנר · **יצירת קשר:** enay.app@gmail.com

## בקצרה
האפליקציה מכסה תמונות לא צנועות על המסך. כל הבדיקה נעשית על הטלפון עצמו. **שום צילום מסך,
תמונה או טקסט מהמסך לא נשמר ולא יוצא מהטלפון מעצמו.** החריג היחיד הוא דיווח יזום על טעות: אם חשפתם תמונה שכוסתה בטעות ולחצתם על כפתור הדיווח שלידה, האפליקציה מצלמת וחותכת את התמונה הזו בלבד לקובץ זמני ומצרפת אותה לטיוטת מייל באפליקציית המייל שלכם, שנשלחת רק אם אתם לוחצים על שליחה. הרשאת האינטרנט של האפליקציה משמשת לדבר אחד
בלבד: רק אם הסכמת לכך, פעם ביום נשלחים נתונים מצטברים על השימוש באפליקציה, בלי
שום מזהה (ראו "נתונים סטטיסטיים בהסכמה").

## השימוש בשירות הנגישות (AccessibilityService API)
האפליקציה משתמשת ב-API של שירותי הנגישות של אנדרואיד. זו הדרך היחידה לראות מה מוצג על המסך
ולכסות תמונות בזמן אמת בכל אפליקציה. לפני ההפעלה מוצג בתוך האפליקציה מסך הסבר, והשירות לא
פועל עד שמאשרים אותו.

**מה השירות ניגש אליו:**
- צילומי מסך של האפליקציה הפתוחה, בכל פעם שהמסך משתנה (גלילה, מעבר בין מסכים).
- רשימת החלונות שעל המסך ושם החבילה של האפליקציה הפתוחה, כדי לצלם רק אותה ולדעת באילו
  אפליקציות לא להציג כיסוי.
- מבנה החלון (איפה יש תמונות וסרטונים), כדי לדעת מתי המסך עמוס בתמונות.

**מה נעשה עם זה:** מודל בינה מלאכותית שרץ על הטלפון בודק את אזורי התמונה ומכסה תמונות לפי
רמת הסינון שבחרת. צילום המסך מוחזק בזיכרון רק לזמן הבדיקה (שבריר שנייה) ונמחק מיד אחריה.

**מידע שנאסף דרך שירות הנגישות ונשלח, רק אם הסכמת:** אפליקציות מותקנות (Installed apps, עד 6 ביום מתוך רשימה
קבועה), נתוני אבחון (Diagnostics), נתוני ביצועים (Other app performance data) ופעולות באפליקציה (App interactions).
המטרה: מדידת כיסויים מיותרים, שיפור הדיוק ואיתור תקלות ואיטיות. הפירוט המלא בפרק "נתונים סטטיסטיים בהסכמה".

**מה לא נעשה:**
- אין שמירה של צילומי מסך או תמונות ברקע, לא בטלפון ולא בשרת. החריג היחיד הוא לפי בקשה מפורשת שלך: כשלוחצים על כפתור הדיווח שליד תמונה שכבר חשפת, נשמר זמנית קובץ אחד של התמונה החתוכה בלבד כדי לצרף אותו לטיוטת מייל באפליקציית המייל שלך, והוא נמחק בניקוי הבא או בהפעלה מחדש של השירות.
- שום תמונה או טקסט שהשירות רואה לא נשלחים מהטלפון מעצמם, ואין שיתוף עם צד שלישי. הדבר היחיד שהאפליקציה עצמה שולחת הוא הנתונים המצטברים שמתוארים בהמשך, ורק אם בחרת בזה.
- השירות לא קורא את מה שמקלידים ולא משנה הגדרות; הוא לא מבצע פעולות בשם המשתמש, מלבד שתי פעולות קבועות ורק לפי בחירת המשתמש: דילוג אוטומטי על סרטון קצר שכוסה (כבוי כברירת מחדל), וחזרה ממסך מוגן מצילום כשהמשתמש בוחר "חזרה".
- באפליקציות של בנקים, תשלומים, קופות חולים ושירותי ממשלה לא מוצג שום כיסוי.

## מידע שנשמר על הטלפון
ההגדרות שבחרת (רמת סינון, כיסוי בגלילה), ההסכמות שלך, ומונים של היום (כמה תמונות כוסו, כמה
חשיפות, זמני סריקה, זמן מעבד, זמן מסך דלוק וסריקות בזמן התחממות, לפי האפליקציות שבהמשך). הם נמחקים כשמוחקים את נתוני האפליקציה או מסירים
אותה.

## נתונים סטטיסטיים בהסכמה
כדי לדעת כמה כיסויים מיותרים יש אצל משתמשים אמיתיים, אפשר לבחור לשתף נתונים סטטיסטיים. הבחירה
מופיעה בדף נפרד מיד אחרי מסך ההסבר, עם כפתור להסכמה וכפתור לסירוב. השיתוף כבוי עד שמסכימים, ואפשר לכבות אותו בהגדרות בכל רגע. מי שהתקין גרסה קודמת, שבה השיתוף היה דלוק מראש, נשאל שוב. בלי הסכמה לא נשלח
כלום והאפליקציה עובדת בדיוק אותו דבר.

**מה נשלח, פעם ביום, על היום הקודם בלבד:**
- התאריך של היום המדווח (בלי שעה).
- גרסת האפליקציה, גרסת המודל, גרסת אנדרואיד ודגם הטלפון (יצרן ודגם).
- רמת הסינון, והאם השירות מופעל.
- כמה ימים עברו מאז ההתקנה, ובכמה מתוך 7 הימים האחרונים הסינון פעל.
- מוני היום: כמה מסכים נסרקו, כמה תמונות חדשות נבדקו, כמה תמונות כוסו, כמה כוסו בלי שנבדקו
  (כי לא היה זמן), כמה פעמים לחצת "הצג את התמונה", כמה לחיצות ארוכות על עירום ודאי, וכמה פעמים
  לחצת "כסה שוב".
- ביצועים: חציון ו-90% של זמן הסריקה ושל זמן הבדיקה במודל, כמה סריקות נדחו או נזרקו, וכמה פעמים
  השירות עלה מחדש.
- סוללה וחום: כמה שניות מעבד האפליקציה צרכה באותו יום, כמה דקות המסך היה דלוק בזמן שהסינון פעל, וכמה
  סריקות היו בזמן שהטלפון דיווח שהוא חם ומאט את עצמו.
- כיסויים, חשיפות, לחיצות ארוכות ו"כסה שוב" בנפרד לעד 6 אפליקציות: אלה שכוסו בהן הכי הרבה תמונות באותו
  יום, ורק מתוך רשימה קבועה של כ-30 אפליקציות נפוצות עם הרבה תמונות (רשתות חברתיות, דפדפנים, אתרי חדשות
  וקניות; למשל אינסטגרם, יוטיוב, כרום, ynet ועליאקספרס). **לכן הדיווח מגלה באילו מהאפליקציות האלה השתמשת
  הכי הרבה באותו יום.** כל שאר האפליקציות נספרות יחד תחת "אחר", בלי שמן, ואפליקציה שאינה ברשימה (למשל
  גלריית התמונות) אף פעם לא נשלחת בשמה. הרשימה המלאה: אינסטגרם, פייסבוק, טיקטוק, יוטיוב, כרום, וואטסאפ, טלגרם, הדפדפן של סמסונג, פיירפוקס, אדג', אופרה, בריייב, פינטרסט, סנאפצ'ט, איקס (טוויטר), רדיט, ת'רדס, אפליקציית גוגל, מסנג'ר, לינקדאין, יד2, ynet, וואלה, 12+ (N12), כאן, הארץ ו-TheMarker, כיכר השבת, בחדרי חרדים, סרוגים, עליאקספרס, טמו, שיין ואמזון.

**מה לעולם לא נשלח:** תמונות, צילומי מסך, וקטורים, טקסט מהמסך, כתובות אתרים, שמות של אנשים או
צ'אטים, שמות של אפליקציות אחרות, שעות מדויקות, מיקום, מזהה פרסום, חשבון, מספר טלפון או כל מזהה
אחר. אין מזהה התקנה, ולכן אי אפשר לחבר שני דיווחים לאותו טלפון או לאדם.

**איך ואיפה:** הדיווח נשלח מוצפן (HTTPS) לשרת שלנו ב-Supabase (באיחוד האירופי). השרת בודק שהדיווח
מכיל רק את השדות שלמעלה ושומר רק אותם, בלי כתובת IP ובלי שעת קבלה (רק תאריך הקבלה). ספק השרת
שומר לוגים טכניים של בקשות, שיכולים לכלול כתובת IP, לזמן קצר (בערך יום); אנחנו לא משתמשים בהם.
הדיווחים נמחקים אחרי 12 חודשים. הם משמשים רק לשיפור המודל ולמדידת אמינות האפליקציה, לא לפרסום,
ולא מועברים לאף אחד.

**שקיפות:** בהגדרות > נתונים סטטיסטיים > "מה נשלח בפעם האחרונה" רואים את הדיווח המדויק שיצא
מהטלפון, ואת הדיווח של היום עד עכשיו.

## איסוף ושיתוף מידע
מלבד הנתונים הסטטיסטיים בהסכמה שלמעלה, האפליקציה לא אוספת מידע, לא משתמשת בפרסומות, ולא
משתמשת בכלי אנליטיקה או דיווח קריסות של צד שלישי. אם תשלחו לנו משוב או דיווח על כיסוי מיותר במייל (כולל תמונה שבחרתם לצרף),
נשתמש בו רק כדי לשפר את הדיוק של האפליקציה ולא נעביר אותו לצד שלישי.

## כיבוי והסרה
אפשר לכבות את השירות בכל רגע בהגדרות > נגישות, לבטל את ההסכמה בתוך האפליקציה, ולהסיר את
האפליקציה כרגיל. האפליקציה לא מונעת כיבוי או הסרה.

## ילדים
האפליקציה מיועדת למבוגרים (18+) שבוחרים סינון לעצמם, ואינה מיועדת לילדים.

## שינויים במדיניות
אם בעתיד תתווסף יכולת ששולחת מידע נוסף מהטלפון, או שדה חדש בנתונים הסטטיסטיים, היא תופעל רק
בהסכמה מפורשת, והמדיניות הזו תעודכן לפני כן.

---

# Privacy Policy – Enay

**Last updated:** 3 January 2027 · **Developer:** נתאי קסנר · **Contact:** enay.app@gmail.com

**Summary.** The app covers immodest images on the screen. All analysis happens on the device.
**No screenshot, image or on-screen text is stored or leaves the device on its own.** The sole exception is a user-initiated false-cover report: if the user reveals a covered photo and taps the mail-report button next to it, the app captures and crops only that photo to a single temporary cache file and attaches it to a draft in the user's own email app, which is sent only if the user chooses to send it. The app's internet
permission is used for one thing only: only if the user agrees, aggregated daily
data is sent once a day, with no identifier (see "Optional statistics").

**Accessibility Service API.** The app uses Android's AccessibilityService API, the only way to
see what is on screen and cover images in real time in any app. An in-app disclosure is shown
first, and the service does nothing until the user accepts it.
- *Accessed:* screenshots of the foreground app whenever the screen changes; the list of windows
  and the foreground app's package name (to capture only that app and to skip excluded apps);
  the window structure (where images and videos are).
- *Used for:* an on-device AI model checks the image regions and covers images according to the
  filter level the user chose. A screenshot is held in memory only for the check and then
  discarded.
- *Collected through the service and sent, only if the user agrees:* installed apps (up to 6 a day, from a fixed list),
  diagnostics, other app performance data and app interactions. Purpose: measuring needless covers, improving accuracy and
  finding faults and slowness. Full details are under "Optional statistics".
- *Not done:* screenshots and images are never stored in the background or transmitted automatically; the sole exception is when the user reveals a falsely covered photo and taps the mail-report button next to it, in which case only that cropped photo is saved to one temporary cache file and handed to the user's email app to review and send. No image or text the service
  sees is sent automatically or shared with third parties; the service does not read typed text or change settings, and does not perform
  actions for the user except two fixed actions, both only on the user's choice: optional auto-skip on covered short
  videos (off by default), and the system Back action when the user chooses "Back" on a screenshot-protected screen; no overlay is shown in banking, payment, health-fund and government apps.

**Stored on the device:** the user's settings, their consents, and today's counters (covers,
reveals, scan times, CPU time, screen-on time and scans while the phone was hot, per app as below).

**Optional statistics.** Offered on a separate page right after the disclosure, with a button to agree and a button to decline. Sharing is
off until the user agrees, and can be turned off in Settings at any time. Users of an earlier version, where it was on in advance, are asked again. Without consent nothing is sent and the app works the
same. Once a day, about the previous day only, the app sends: the date (no time); app, model and
Android versions and the phone's manufacturer and model; filter level, whether the service is enabled; days since install and active days in the last 7; the day's
counts of scans, newly checked images, covers, covers left unchecked, "show image" taps, long
presses on sure nudity and "cover again" taps; median and 90th-percentile scan and inference times,
throttled/discarded scans and service restarts; CPU seconds used by the app, screen-on minutes
while filtering, and scans made while the phone reported thermal throttling; and covers, reveals, long presses and "cover
again" separately for up to 6 apps: the ones with the most covers that day, chosen only from a
fixed list of about 30 common photo-heavy apps (Instagram, Facebook, TikTok, YouTube, Chrome, WhatsApp, Telegram, Samsung Internet, Firefox, Edge, Opera, Brave, Pinterest, Snapchat, X (Twitter), Reddit, Threads, the Google app, Messenger, LinkedIn, Yad2, ynet, Walla, 12+ (N12), Kan, Haaretz and TheMarker, Kikar HaShabbat, Behadrei Haredim, Srugim, AliExpress, Temu, SHEIN and Amazon), **so a report
shows which of these listed apps were used most that day**; all other apps, and listed apps outside
the top 6, are counted together as "other", without their names, and an app outside the list (for
example the photo gallery) is never named. *Never sent:* images, screenshots, embeddings, screen text, URLs,
names of people or chats, names of other apps, exact times, location, advertising ID, account,
phone number or any other identifier. There is no install ID, so two reports cannot be linked to
the same phone or person. Reports are sent over HTTPS to our server on Supabase (EU), which checks
that only the fields above are present and stores only them, without the IP address or time of
receipt (only the date). The hosting provider keeps short-lived technical request logs that may
include the IP address (about a day); we do not use them. Reports are deleted after 12 months, are
used only to improve the model and measure reliability, never for advertising, and are not shared.
Settings > Statistics > "What was sent last time" shows the exact last report.

**Collection and sharing:** apart from the optional statistics above, no data is collected; no
ads, analytics or third-party crash reporting.

**Turning it off:** the service can be switched off at any time in Settings > Accessibility,
consent can be withdrawn in the app, and the app can be uninstalled normally. The app never
blocks this.

**Children:** the app is meant for adults (18+) who choose filtering for themselves.

**Changes:** any future feature that sends more data off the device, or any new statistics field,
will be opt-in, and this policy will be updated first.
