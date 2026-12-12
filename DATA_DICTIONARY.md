# Dataset Variable Dictionary (`dataset_empiris_edm_pgsd_25sks_10kelas_ses.csv`)

All predictor variables are strictly bounded to pre-Final Exam (pre-UAS) instructional records across 11 sessions to prevent target leakage (Kaufman et al., 2012). Both standardized English variable identifiers (used in the manuscript) and raw Indonesian CSV column aliases are documented below.

| Standardized Identifier | Raw CSV Column Alias | Data Type | Scale / Unit | Operational Definition |
| :--- | :--- | :--- | :--- | :--- |
| `student_id` | `student_id` / `nim_anon` | String | Categorical | Non-reversible student pseudonym (`MHS_001`–`MHS_435`) |
| `course_id` | `course_id` / `kode_mk` | String | Categorical | Course code (`MK_1` = Educational Research; `MK_2` = Basic Concepts of Elem. Physics; `MK_3` = Educational Communication) |
| `course_name` | `course_name` / `nama_mk` | String | Categorical | Full course title |
| `class_id` | `class_id` / `kelas` | String | Categorical | Parallel class section (`KLS_01`–`KLS_10`) |
| `sks` | `sks` | Integer | Credits | Semester credit weight per class (`3` for `MK_1`; `2` for `MK_2` and `MK_3`; total `25` SKS) |
| `semester` | `semester` | Integer | Cohort | Undergraduate semester cohort (`5` for `MK_1`; `3` for `MK_2`; `1` for `MK_3`) |
| `mid_exam_score` | `uts_score` / `mid_exam_score` | Float | 0–100 | Raw Mid-Term Exam (UTS) score; standardized fold-wise into `mid_exam_z` |
| `assignment_avg` | `tugas_avg` / `assignment_avg` | Float | 0–100 | Mean pre-final assignment score; standardized fold-wise into `assignment_z` |
| `quiz_avg` | `quiz_avg` | Float | 0–100 | Mean pre-final formative quiz score; standardized fold-wise into `quiz_z` |
| `student_engagement_score` | `student_engagement_score` | Float | 0–100% | Composite Edlink Student Engagement Score (SES) across 11 sessions (`0.30 * Interaction + 0.30 * Feedback + 0.40 * Attendance`) |
| `ses_interaction_pct` | `ses_interaction_pct` | Float | 0–100% | Edlink synchronous and forum interaction responsiveness sub-score (30% weight) |
| `ses_feedback_pct` | `ses_feedback_pct` | Float | 0–100% | Edlink structured academic feedback participation sub-score (30% weight) |
| `ses_attendance_pct` | `ses_attendance_pct` | Float | 0–100% | Edlink verified session attendance sub-score (40% weight) |
| `access_interval_std_days` | `access_interval_std_days` | Float | Days ($\ge 0$) | Standard deviation of inter-access intervals in days between consecutive LMS learning sessions |
| `avg_hours_before_deadline` | `avg_hours_before_deadline` | Float | Hours | Mean assignment submission lead time in hours prior to deadline (negative values indicate late submissions) |
| `on_time_submission_ratio` | `on_time_submission_ratio` | Float | 0.0–1.0 | Proportion of pre-final assignments submitted on or before the scheduled deadline |
| `lms_login_freq` | `lms_login_freq` | Integer | Count | Total pre-final LMS login sessions |
| `lms_total_clicks` | `lms_total_clicks` | Integer | Count | Total pre-final LMS activity click events |
| `final_exam_score` | `uas_score` / `final_exam_score` | Float | 0–100 | Pure Final Exam (UAS) score (primary algebraically uncoupled continuous outcome) |
| `final_grade` | `nilai_akhir` / `final_grade` | Float | 0–100 | Institutional weighted Final Grade (`0.20*assignment_avg + 0.15*quiz_avg + 0.30*mid_exam_score + 0.35*final_exam_score`) |
| `final_exam_risk` | `final_exam_risk` | Binary | `{0, 1}` | Primary uncoupled failure risk target (`1` if `final_exam_score < 65.0`, else `0`; cohort prevalence = `54.94%`) |
| `weighted_grade_risk` | `weighted_grade_risk` | Binary | `{0, 1}` | Secondary institutional weighted grade risk (`1` if `final_grade < 65.0`, else `0`; cohort prevalence = `30.80%`) |
