# שרת המדדים המצטברים (Supabase)

> מה זה: השרת הקטן שמקבל את המדדים המצטברים בהסכמה (spec 6.2.8). רשימת השדות, שהיא החוזה, נמצאת ב-[docs/metrics.md](../docs/metrics.md).
> בקוד האפליקציה: `DailyMetrics.kt` (צבירה ושליחה) ו-`MetricsReport.kt` (בניית הדיווח).

## מה יש כאן
- `migrations/20261215000000_metrics_daily.sql`: הטבלה `metrics_daily`. רק הוספה, בלי מזהה, בלי IP ובלי שעה. כל שורה מקבלת מזהה אקראי (uuid) ואת התאריך שבו הגיעה. שורות נמחקות אחרי 12 חודשים (pg_cron).
- `migrations/20261217020000_metrics_schema2.sql`: סכמה 2 (17 בדצמבר 2026), שלוש עמודות חדשות (`cpu_sec`, `screen_on_min`, `hot_scans`), ריקות בשורות של סכמה 1. **צריך להריץ אותה (`supabase db push`) ולפרוס מחדש את `metrics` לפני שגרסה עם סכמה 2 יוצאת**, אחרת השרת הישן פוסל את הדיווחים שלה.
- `functions/metrics/`: פונקציית Edge שמקבלת דיווח, בודקת שהוא תואם בדיוק לרשימה (שדה מיותר, חסר או מסוג לא נכון פוסל את כל הדיווח), ושומרת רק את השדות. היא לא קוראת את כתובת ה-IP ולא את הכותרות, ולא כותבת את הדיווח ללוג.
- `functions/metrics/schema_test.ts`: בדיקות לבודק השדות (`deno test supabase/functions/metrics/`). בלי deno: בדיקת היחידה `MetricsReportTest` באפליקציה כותבת דיווח לדוגמה ל-`apps/android-spike/app/build/metrics_report_sample.json`, ו-`schema.ts` נטען גם ב-node 22 עם `--experimental-strip-types` (כך נבדק ב-15 בדצמבר 2026 שהדיווח של האפליקציה עובר את הבודק של השרת).
- `config.toml`: הפונקציה פתוחה בלי מפתח (`verify_jwt = false`). האפליקציה לא שולחת שום מפתח או חשבון.

## ההתקנה (צעדים שלך, פעם אחת)
יצירת חשבון ופרויקט היא צעד שלך. אני לא יוצר חשבונות או מפתחות.

1. **חשבון ופרויקט:** נרשמים ב-supabase.com ויוצרים פרויקט חדש (התוכנית החינמית מספיקה). אזור: Frankfurt (eu-central-1), קרוב לישראל ובתוך האיחוד האירופי. את סיסמת מסד הנתונים שומרים במנהל הסיסמאות.
2. **Supabase CLI:** מתקינים לפי האתר שלהם (ב-Windows למשל `scoop install supabase`), ואז:
   ```powershell
   supabase login
   ```
3. **קישור הריפו לפרויקט** (את ה-project ref רואים בכתובת של הפרויקט בדשבורד):
   ```powershell
   supabase link --project-ref <project-ref>
   ```
4. **הטבלה:**
   ```powershell
   supabase db push
   ```
   אם pg_cron לא מופעל בפרויקט, מפעילים אותו ב-Database > Extensions ומריצים שוב.
5. **הפונקציה:**
   ```powershell
   supabase functions deploy metrics --no-verify-jwt
   ```
6. **כתובת לאפליקציה:** יוצרים את הקובץ `apps/android-spike/metrics.properties` (הוא ב-gitignore) לפי `metrics.properties.example`:
   ```
   metricsUrl=https://<project-ref>.supabase.co/functions/v1/metrics
   ```
   ובונים מחדש. בלי הקובץ האפליקציה סופרת מקומית ומראה את המתג, אבל לא שולחת כלום.

## בדיקה מהמחשב
שליחת דיווח לדוגמה (אחרי שהפונקציה עלתה). התשובה צריכה להיות 204. דיווח עם שדה נוסף מקבל 422:
```powershell
curl.exe -i -X POST https://<project-ref>.supabase.co/functions/v1/metrics -H "Content-Type: application/json" --data-binary "@supabase/sample_report.json"
```
- את הדיווחים קוראים ב-Table Editor או ב-SQL Editor בדשבורד. אין גישה לטבלה דרך ה-API הציבורי: RLS פעיל, בלי מדיניות קריאה.
- לנקות דיווחי בדיקה: `delete from metrics_daily where app_version like '%-spike';` ב-SQL Editor (בגרסת spike הגרסה מסתיימת ב-`-spike`).

## מה צריך לדעת על פרטיות
- **הטבלה לא שומרת IP, שעה או מזהה.** אבל Supabase עצמה שומרת לוגים של בקשות (כולל IP) לזמן קצר, לפי התוכנית: בתוכנית החינמית בערך יום. אנחנו לא קוראים אותם ולא מעתיקים מהם. מדיניות הפרטיות אומרת את זה.
- **כל אחד יכול לשלוח דיווח** (אין מפתח). הבודק פוסל כל מה שלא תואם לרשימה, אז אי אפשר להכניס לטבלה טקסט חופשי, אבל אפשר להכניס מספרים מזויפים. בבטא זה מקובל. אם יהיה צורך: הגבלת קצב או סינון דיווחים חריגים בניתוח.
- **שינוי ברשימת השדות** = גרסת סכמה חדשה: עדכון `docs/metrics.md`, מיגרציה חדשה, `schema.ts`, `MetricsReport.kt`, מדיניות הפרטיות ו-Data safety, באותו commit.

## שרת דיווחי הטעויות ואיסוף המסכים לגרסת הפיתוח (`spike`: `collector-upload`, `routine-upload`)

> קיים **אך ורק** בגרסת הפיתוח `spike` של המפתח (spec 6.2.7, החלטת משתמש 17 בדצמבר 2026). לעולם אינו נכנס לגרסת `play`.

- `migrations/20261217000000_collector_reports.sql`: יוצר Storage Bucket פרטי `collector-reports` לדיווחי `FP/FN`.
- `migrations/20261217010000_routine_screens.sql`: יוצר Storage Bucket פרטי `routine-screens` לצילומי מסך שגרתיים (מתג ידני ב-`spike`).
- `functions/collector-upload/` ו-`functions/routine-upload/`: פונקציות Edge המאמתות `X-Collector-Token` מול `COLLECTOR_TOKEN`, מאמתות מבנה + JPEG, וללא שער עירום מאז 23 בדצמבר 2026 (החלטת המפתח): סינון הקטינים רץ במשיכה למחשב, לפני הכתיבה לדיסק (חוץ מדיווחי "אין אנשים" של המפתח עצמו).
- משיכה ומחיקה אוטומטית מהשרת:
  ```powershell
  ml\.venv\Scripts\python ml/collector_ingest.py --pull --pull-routine
  ```

### פריסה (פעם אחת)

1. מגדירים טוקן אקראי חזק לדיווחים (למשל מחרוזת של 32 תווים):
   ```powershell
   npx supabase secrets set COLLECTOR_TOKEN=<random-secret-token>
   ```
2. מריצים את המיגרציה ליצירת ה-Bucket הפרטי ופורסים את הפונקציה:
   ```powershell
   npx supabase db push
   npx supabase functions deploy collector-upload --no-verify-jwt
   ```
3. יוצרים `apps/android-spike/collector.properties` (ב-gitignore) לפי `collector.properties.example`:
   ```
   collectorUrl=https://<project-ref>.supabase.co/functions/v1/collector-upload
   collectorToken=<random-secret-token>
   ```
4. למשיכת הדיווחים למחשב (ומחיקה אוטומטית מהשרת אחרי הורדה), מגדירים `SUPABASE_URL` ו-`SUPABASE_SERVICE_ROLE_KEY` (או שומרים ב-`ml/out/supabase_collector.env`, ב-gitignore) ומריצים:
   ```powershell
   ml\.venv\Scripts\python ml/collector_ingest.py --pull
   ```

## קריאה לבדיקה היומית (`daily-read`)

הפונקציה נותנת לבדיקה היומית בענן ([docs/daily-check.md](../docs/daily-check.md)) לקרוא בלבד: דיווחי טעויות מהימים האחרונים **בלי תמונות**, בלי מזהה התקנה ובלי שעה, מספר הצילומים השגרתיים, ושורות המדדים המצטברים. היא לא מוחקת ולא כותבת. רשימת השדות: `functions/daily-read/pick.ts`.

דיווח שכבר נמשך למחשב נמחק מהשרת, ולכן לא יופיע כאן.

פריסה (פעם אחת): ליצור בדשבורד סוד `DAILY_READ_TOKEN` (מחרוזת אקראית, לפחות 24 תווים), ואז:
```powershell
npx supabase db push
npx supabase functions deploy daily-read --no-verify-jwt
```
שימו לב: `db push` מריץ גם מיגרציות קודמות שעוד לא נפרסו, ובהן `20261228000000_storage_retention.sql`, שמוחקת דיווחים וצילומים בני יותר מ-14 יום. אם עוד לא רוצים אותה, מריצים ב-SQL Editor רק את השורה של `20261229000000_daily_read.sql`.

בסביבת הענן הסוד נשמר כ-Network secret לכתובת `<project-ref>.supabase.co`, בכותרת `X-Read-Token`.
