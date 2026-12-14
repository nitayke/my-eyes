# מדיניות פרטיות – מסנן תמונות (בטא)

> טיוטה לפרסום. צריך להעלות אותה לכתובת ציבורית (ראו [checklist.md](checklist.md)), למלא את
> הפרטים בסוגריים המרובעים, ולהדביק את הכתובת ב-Play Console ובקבוע `PRIVACY_POLICY_URL`
> ב-`HomeActivity.kt`. השם "מסנן תמונות" הוא שם עבודה (spec 8.1). כשמשנים שם, מעדכנים גם כאן.

**עדכון אחרון:** [תאריך הפרסום] · **מפתח:** [שם המפתח כפי שמופיע ב-Play Console] · **יצירת קשר:** [כתובת מייל ייעודית לאפליקציה]

## בקצרה
האפליקציה מכסה תמונות לא צנועות על המסך. כל הבדיקה נעשית על הטלפון עצמו. **שום צילום מסך,
תמונה, טקסט או מידע על השימוש שלך לא נשמר ולא יוצא מהטלפון.** לאפליקציה אין הרשאת אינטרנט,
ולכן היא לא יכולה לשלוח מידע לשום מקום.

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

**מה לא נעשה:**
- אין שמירה של צילומי מסך או תמונות, לא בטלפון ולא בשום מקום אחר.
- אין שליחה של שום מידע מהטלפון, ואין שיתוף עם צד שלישי.
- השירות לא קורא את מה שמקלידים ולא משנה הגדרות; הוא לא מבצע פעולות בשם המשתמש אלא אם המשתמש הפעיל במפורש דילוג אוטומטי על סרטון קצר שכוסה.
- באפליקציות של בנקים, תשלומים, קופות חולים ושירותי ממשלה לא מוצג שום כיסוי.

## מידע שנשמר על הטלפון
רק ההגדרות שבחרת (רמת סינון, כיסוי בגלילה) והסכמתך למסך ההסבר. הם נמחקים כשמוחקים את נתוני
האפליקציה או מסירים אותה.

## איסוף ושיתוף מידע
האפליקציה לא אוספת מידע אישי, לא משתמשת בפרסומות, ולא משתמשת בכלי אנליטיקה או דיווח קריסות
של צד שלישי. אם תשלחו לנו משוב במייל או בקבוצת הבודקים, נשתמש בו רק כדי לשפר את האפליקציה.

## כיבוי והסרה
אפשר לכבות את השירות בכל רגע בהגדרות > נגישות, לבטל את ההסכמה בתוך האפליקציה, ולהסיר את
האפליקציה כרגיל. האפליקציה לא מונעת כיבוי או הסרה.

## ילדים
האפליקציה מיועדת למבוגרים (18+) שבוחרים סינון לעצמם, ואינה מיועדת לילדים.

## שינויים במדיניות
אם בעתיד תתווסף יכולת ששולחת מידע מהטלפון (למשל דיווח טעויות ששולחים ידנית, או חשבון
משתמש), היא תופעל רק בהסכמה מפורשת, והמדיניות הזו תעודכן לפני כן.

---

# Privacy Policy – Image Filter (beta)

**Last updated:** [date] · **Developer:** [developer name] · **Contact:** [email]

**Summary.** The app covers immodest images on the screen. All analysis happens on the device.
**No screenshot, image, text or usage data is stored or leaves the device.** The app has no
internet permission, so it cannot send data anywhere.

**Accessibility Service API.** The app uses Android's AccessibilityService API, the only way to
see what is on screen and cover images in real time in any app. An in-app disclosure is shown
first, and the service does nothing until the user accepts it.
- *Accessed:* screenshots of the foreground app whenever the screen changes; the list of windows
  and the foreground app's package name (to capture only that app and to skip excluded apps);
  the window structure (where images and videos are).
- *Used for:* an on-device AI model checks the image regions and covers images according to the
  filter level the user chose. A screenshot is held in memory only for the check and then
  discarded.
- *Not done:* screenshots and images are never stored or transmitted; nothing is shared with
  third parties; the service does not read typed text or change settings, and does not perform
  actions for the user unless the user explicitly enables optional auto-skip on covered short
  videos; no overlay is shown in banking, payment, health-fund and government apps.

**Stored on the device:** only the user's settings and their consent to the disclosure.

**Collection and sharing:** no personal data is collected; no ads, analytics or third-party crash
reporting.

**Turning it off:** the service can be switched off at any time in Settings > Accessibility,
consent can be withdrawn in the app, and the app can be uninstalled normally. The app never
blocks this.

**Children:** the app is meant for adults (18+) who choose filtering for themselves.

**Changes:** any future feature that sends data off the device will be opt-in, and this policy
will be updated first.
