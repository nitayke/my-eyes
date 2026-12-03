# צ'קליסט: הבטא הסגורה ב-Google Play (רק המפתח יכול לעשות את אלה)

המטרה: להתחיל את השעון של Play (12 בודקים, 14 ימים ברציפות) לפני שהמודל סופי. עדכוני מודל
יגיעו אחר כך כעדכוני אפליקציה רגילים במסלול ה-closed testing. רקע: [spec 8.4](../spec.md),
טיוטות לכל הטפסים: [play-console.md](play-console.md).

**מה כבר מוכן בקוד** (`apps/android-spike`, flavor `play`): package `app.imagefilter`, יעד API 36,
בלי NudeNet, בלי הרשאת אינטרנט, מסך גילוי והסכמה לפני ההפעלה, שירות שלא עושה כלום בלי הסכמה,
בלי כלי דיבאג, החרגת בנקים, תשלומים, קופות חולים וממשלה, ממשק בעברית שפתוח לשפות נוספות.

## 1. חשבון מפתחים (פעם אחת, כמה ימים)
- [ ] **להחליט על שם החשבון** לפני הפתיחה. החשבון הוא על שם מי שיקבל את הכסף אחר כך (spec 1.4.5).
      כרגע: חשבון **אישי** על שמך. אפשר להעביר את האפליקציה לחשבון ארגוני בהמשך (App transfer).
- [ ] חשבון Google ייעודי לאפליקציה (מומלץ, לא ה-Gmail האישי).
- [ ] להירשם ב-[play.google.com/console](https://play.google.com/console): סוג **Personal**,
      תשלום חד-פעמי של 25$.
- [ ] **אימות זהות:** שם מלא וכתובת כמו בתעודה, צילום תעודה מזהה, אימות טלפון ומייל. לוקח בדרך כלל
      כמה ימים. גוגל עשויה לבקש גם אימות של מכשיר אנדרואיד אמיתי שמחובר לחשבון.
- [ ] Developer name (מוצג בחנות): נייטרלי, בלי שם המוצר (spec 8.1). אפשר לשנות אחר כך.
- [ ] מייל ליצירת קשר שמוצג בחנות: כתובת ייעודית, לא האישית.

## 2. מפתח החתימה (upload key) – 10 דקות, פעם אחת
Play App Signing מחזיק את מפתח האפליקציה עצמו. אתה מחזיק רק את מפתח ההעלאה. אם הוא אובד, אפשר
לבקש מגוגל איפוס, אבל זה לוקח ימים. לכן: גיבוי.

1. ליצור את ה-keystore **מחוץ לריפו** (keytool ישאל סיסמה, שם ופרטים):
   ```bash
   mkdir -p ~/.keystores
   ```
   ```bash
   "/c/Users/user/.jdks/jdk-17.0.21.1+2/bin/keytool" -genkeypair -v -keystore ~/.keystores/imagefilter-upload.jks -keyalg RSA -keysize 4096 -validity 10000 -alias upload
   ```
2. ליצור את `apps/android-spike/keystore.properties` (ב-gitignore, לעולם לא נכנס ל-git):
   ```properties
   storeFile=C:/Users/user/.keystores/imagefilter-upload.jks
   storePassword=<הסיסמה>
   keyAlias=upload
   keyPassword=<הסיסמה>
   ```
   (או משתני סביבה: `UPLOAD_STORE_FILE`, `UPLOAD_STORE_PASSWORD`, `UPLOAD_KEY_ALIAS`, `UPLOAD_KEY_PASSWORD`.)
3. **גיבוי:** קובץ ה-`.jks` והסיסמה במנהל סיסמאות, ועותק נוסף מחוץ למחשב (למשל Drive פרטי מוצפן
      או דיסק און קי). לא בריפו, לא בצ'אט.

## 3. בניית ה-AAB
```bash
cd apps/android-spike && JAVA_HOME="/c/Users/user/.jdks/jdk-17.0.21.1+2" ./gradlew bundlePlayRelease
```
הקובץ: `apps/android-spike/app/build/outputs/bundle/playRelease/app-play-release.aab`.
לפני כל העלאה: להעלות `versionCode` ב-`app/build.gradle.kts` (כל העלאה צריכה מספר גבוה יותר)
ולעדכן `versionName`. **לפני ההעלאה הראשונה:** להתקין את גרסת ה-play על הטלפון ולעבור על כל הזרימה
(ראו "בדיקה בטלפון" בסוף).

## 4. מדיניות פרטיות בכתובת ציבורית
- [ ] למלא את הסוגריים המרובעים ב-[privacy-policy.md](privacy-policy.md) (שם, מייל, תאריך).
- [ ] לפרסם בכתובת ציבורית ויציבה. הכי פשוט: Google Sites (חינם, מדביקים את הטקסט), או ריפו
      ציבורי קטן עם GitHub Pages. הריפו הזה פרטי, ולכן קישור אליו לא יעבוד.
- [ ] להדביק את הכתובת ב-Play Console, וב-`PRIVACY_POLICY_URL` ב-`HomeActivity.kt` (ואז בנייה מחדש).

## 5. יצירת האפליקציה ב-Console והטפסים
לפי [play-console.md](play-console.md):
- [ ] Create app (שם, עברית, App, **Free**).
- [ ] App content: Privacy policy, App access (עם ההוראות לבודק), Ads = No, Content rating,
      Target audience = **18+ בלבד**, Data safety = **No data collected**, Government/Financial/Health = No.
- [ ] **Sensitive permissions → Accessibility API:** טקסט ההצהרה + קישור לסרטון.
- [ ] Store listing: תיאור קצר ומלא, אייקון 512×512, Feature graphic 1024×500, לפחות 2 צילומי מסך.
      **צריך אייקון** (כרגע אין, האפליקציה משתמשת באייקון ברירת המחדל).

## 6. סרטון ההדגמה
- [ ] להקליט לפי התסריט ב-[play-console.md](play-console.md) סעיף 4 (מקליט המסך של הטלפון,
      30–90 שניות, ויקיפדיה ציבורית, אפליקציית בנק בלי להתחבר, כיבוי השירות).
- [ ] להעלות ל-YouTube כ-**Unlisted** ולהדביק בטופס.

## 7. Closed testing
- [ ] Testing → Closed testing → Create track. רשימת בודקים: רשימת מיילים או Google Group
      (קבוצה נוחה יותר: מוסיפים אנשים בלי לגעת ב-Console).
- [ ] להעלות את ה-AAB, לכתוב Release notes קצרים, Countries: Israel (אפשר להוסיף אחר כך).
- [ ] Send for review. ביקורת ראשונה עם הצהרת נגישות יכולה לקחת כמה ימים עד שבועיים. אם יש שאלות
      מהבודקים, לשמור את התשובות (spec 8.4.2: לומדים מה שואלים).

## 8. גיוס בודקים (השעון)
- [ ] **לפחות 15–20 בודקים**, לא 12 בדיוק: מי שעוזב באמצע עלול לאפס את הספירה של 14 הימים.
- [ ] כל בודק: אנדרואיד 11 ומעלה, Gmail שמחובר ל-Play בטלפון, לוחץ על קישור ההצטרפות ("Become a
      tester") ומתקין מהחנות. טיוטת הזמנה: play-console.md סעיף 5.
- [ ] לבקש מהבודקים להשאיר את האפליקציה מותקנת ולהשתמש בה. גוגל בודקת גם מעורבות, ושואלת בבקשת
      ה-Production על הבדיקה (מה למדת, מה תיקנת). כדאי לרשום משוב ותיקונים לאורך הדרך.
- [ ] אחרי 14 ימים ברציפות עם 12+ בודקים: **Apply for production** בדשבורד. **לא** להשיק ציבורית
      עד שיש מודל בלי NudeNet ומבנה משפטי (spec 1.4.2.1). השעון רק פותח את האפשרות.

## 9. עדכוני מודל במהלך הבטא
- [ ] מודל חדש (v3) → `ml/export_tflite.py` כותב ל-`app/src/main/assets/modesty_320.tflite` →
      להעלות `versionCode` → `bundlePlayRelease` → העלאה לאותו מסלול. אין צורך בביקורת מדיניות
      חדשה כל עוד ההרשאות וה-Data safety לא משתנים.

## בדיקה בטלפון (לפני ההעלאה הראשונה, באישורך)
גרסת ה-play מותקנת **ליד** גרסת ה-spike (package אחר), כך שהיא לא מחליפה את מה שעל הטלפון.
- [ ] מסך הגילוי מופיע לפני ההגדרות, ו"לא עכשיו" משאיר את השירות כבוי בפועל.
- [ ] הפעלת השירות בהגדרות **בלי** לאשר באפליקציה: אין צילום ואין כיסויים.
- [ ] כיסוי באתר ציבורי, אין כיסוי בבנק, כיבוי חופשי, "ביטול ההסכמה" עוצר מיד.
- [ ] בטלפון בשפה אנגלית: הממשק עדיין בעברית ומימין לשמאל.
