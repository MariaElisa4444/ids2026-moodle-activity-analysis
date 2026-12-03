import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def data_dir():
    for base in (ROOT, Path.cwd()):
        for name in ("tcs_dataset/data", "data", "tcs_dataset", ""):
            path = base / name if name else base
            if (path / "course_runs.csv").exists() and (path / "2019").exists():
                return path.resolve()
    raise FileNotFoundError("dataset not found: expected tcs_dataset/data/<year>/...")


HORIZON_DAYS = 56
HORIZON_WEEKS = 8
ALL_YEARS = list(range(2019, 2027))
SESSION_GAP_MIN = 30.0
TZ = "Europe/Tallinn"

# component buckets
COMPONENT_BUCKET = {
    "Assignment": "assessment", "Quiz": "assessment",
    "File submissions": "assessment", "Online text submissions": "assessment",
    "Submission comments": "assessment",
    "System": "content", "URL": "content", "File": "content",
    "BigBlueButton": "live", "BigBlueButtonBN": "live",
    "User report": "report", "Grader report": "report",
    "Overview report": "report", "Single view": "report",
    "Grade history": "report", "Logs": "report",
    "Forum": "social",
}
BUCKETS = ["assessment", "content", "live", "report", "social", "other"]

# event groups
EVENT_GROUPS = {
    "course_viewed": {"Course viewed"},
    "module_viewed": {"Course module viewed"},
    "quiz_viewed": {"Quiz attempt viewed", "Quiz attempt reviewed",
                    "Quiz attempt summary viewed"},
    "quiz_submitted": {"Quiz attempt submitted", "Quiz submitted automatically"},
    "grade_report_viewed": {"Grade user report viewed", "Course user report viewed",
                            "Grade overview report viewed"},
}
RAW_COUNT_EVENTS = ["course_viewed", "module_viewed", "quiz_submitted"]

def load_runs() -> pd.DataFrame:
    runs = pd.read_csv(data_dir() / "course_runs.csv")
    runs["course_start_date"] = pd.to_datetime(runs["course_start_date"])
    runs["course_end_date"] = pd.to_datetime(runs["course_end_date"])
    return runs.set_index("course_run_id")


def load_year(year: int) -> dict:
    folder = data_dir() / str(year)
    runs = load_runs()
    return {
        "events": pd.read_parquet(folder / "events.parquet"),
        "grades": pd.read_csv(folder / "grades.csv"),
        "calendar": pd.read_csv(folder / "calendar.csv"),
        "start": runs.loc[f"TCS_{year}", "course_start_date"],
        "year": year,
    }


def _student_ids(grades: pd.DataFrame) -> set[str]:
    return set(grades["actor_id"].dropna().astype(str))


def _safe_div(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.zeros(np.broadcast(a, b).shape, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b) & (b != 0)
    np.divide(a, b, out=out, where=mask)
    out[~np.isfinite(a)] = np.nan
    return out


def _gini(counts: np.ndarray) -> float:
    x = np.sort(np.asarray(counts, dtype=float))
    if x.size == 0 or x.sum() <= 0:
        return 0.0
    n = x.size
    idx = np.arange(1, n + 1)
    return float(2.0 * np.sum(idx * x) / (n * x.sum()) - (n + 1.0) / n)


def _entropy(counts: np.ndarray) -> float:
    p = np.asarray(counts, dtype=float)
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum() / np.log(p.size))


_HW_RE = re.compile(r"homework\s*(?:assignment)?\s*_?\s*(\d+)", re.IGNORECASE)


def _hw_index(text) -> float:
    if not isinstance(text, str):
        return np.nan
    m = _HW_RE.search(text)
    return float(m.group(1)) if m else np.nan


def _deadlines(calendar: pd.DataFrame) -> dict[int, pd.Timestamp]:
    hw = calendar[calendar["activity_type"] == "homework"].copy()
    hw["idx"] = hw["activity_name"].map(_hw_index)
    hw["end"] = pd.to_datetime(hw["end_time"], utc=True)
    hw = hw.dropna(subset=["idx", "end"]).sort_values("end")
    return {int(r.idx): r.end.tz_convert(TZ) for r in hw.itertuples()}


def _student_event_frame(raw: dict) -> pd.DataFrame:
    ev = raw["events"].copy()
    students = _student_ids(raw["grades"])
    ev = ev[ev["actor_id"].astype(str).isin(students)].copy()

    start = pd.Timestamp(raw["start"], tz=TZ)
    ev["event_time"] = pd.to_datetime(ev["event_time"]).dt.tz_convert(TZ)
    ev = ev[(ev["event_time"] >= start) &
            (ev["event_time"] < start + pd.Timedelta(days=HORIZON_DAYS))].copy()
    ev = ev.sort_values(["actor_id", "event_time"]).reset_index(drop=True)

    ev["actor_id"] = ev["actor_id"].astype(str)
    ev["day"] = ((ev["event_time"] - start).dt.total_seconds() // 86400).astype(int)
    ev["week"] = (ev["day"] // 7).clip(0, HORIZON_WEEKS - 1)
    ev["hour"] = ev["event_time"].dt.hour
    ev["dow"] = ev["event_time"].dt.dayofweek
    ev["hw"] = ev["event_context"].map(_hw_index)
    ev["bucket"] = ev["component"].map(COMPONENT_BUCKET).fillna("other")
    ev["group"] = "other"
    for name, names in EVENT_GROUPS.items():
        ev.loc[ev["event_name"].isin(names), "group"] = name
    ev["is_notes"] = ev["event_context"].str.contains(
        "notes|lecture|tutorial", case=False, na=False)
    return ev


def _session_stats(ev: pd.DataFrame, students: list[str]) -> pd.DataFrame:
    rows = {}
    for actor, g in ev.groupby("actor_id", sort=False):
        t = g["event_time"].values.astype("datetime64[s]").astype(np.int64)
        gaps = np.diff(t) / 60.0
        new = np.r_[True, gaps > SESSION_GAP_MIN]
        sess = np.cumsum(new) - 1
        n_sess = int(sess[-1]) + 1
        s_events = np.bincount(sess, minlength=n_sess)
        s_start = t[new]
        s_end = t[np.r_[new[1:], True]]
        s_dur = (s_end - s_start) / 60.0
        rows[actor] = (n_sess, s_events.mean(), s_events.max(), s_dur.mean(), s_dur.max())
    cols = ["act_n_sessions", "act_sess_events_mean", "act_sess_events_max",
            "act_sess_dur_mean", "act_sess_dur_max"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).reindex(students)


def _in_class_counts(ev: pd.DataFrame, calendar: pd.DataFrame, students: list[str]) -> pd.DataFrame:
    cal = calendar[calendar["activity_type"].isin(["lecture", "lab"])].copy()
    s = pd.to_datetime(cal["start_time"], utc=True).astype("int64").values
    e = pd.to_datetime(cal["end_time"], utc=True).astype("int64").values
    order = np.argsort(s)
    s, e = s[order], e[order]
    t = ev["event_time"].astype("int64").values
    lo = np.searchsorted(s, t, side="right")
    hi = np.searchsorted(e, t, side="left")
    inside = lo > hi
    d = pd.DataFrame({"actor_id": ev["actor_id"].values, "inside": inside})
    g = d.groupby("actor_id")["inside"]
    out = pd.DataFrame({"act_in_class_n": g.sum(), "act_in_class_frac": g.mean()})
    return out.reindex(students).fillna(0.0)


def activity_features(raw: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = _student_event_frame(raw)
    students = sorted(_student_ids(raw["grades"]))
    daily = pd.DataFrame(0.0, index=students, columns=range(HORIZON_DAYS))
    if ev.empty:
        return pd.DataFrame(index=students), daily

    daily = (ev.groupby(["actor_id", "day"]).size()
             .unstack(fill_value=0)
             .reindex(index=students, columns=range(HORIZON_DAYS), fill_value=0)
             .astype(float))
    weekly = (ev.groupby(["actor_id", "week"]).size()
              .unstack(fill_value=0)
              .reindex(index=students, columns=range(HORIZON_WEEKS), fill_value=0)
              .astype(float))

    g = ev.groupby("actor_id")
    n_events = g.size().reindex(students, fill_value=0).astype(float)
    n_days = g["day"].nunique().reindex(students, fill_value=0).astype(float)
    n_weeks = g["week"].nunique().reindex(students, fill_value=0).astype(float)

    f = pd.DataFrame(index=students)
    f["act_n_events"] = n_events
    f["act_n_days"] = n_days
    f["act_n_weeks"] = n_weeks
    f["act_events_per_active_day"] = _safe_div(n_events, n_days)
    f["act_events_per_week"] = n_events / HORIZON_WEEKS
    f["course_views"] = (ev[ev["event_name"] == "Course viewed"].groupby("actor_id")
                         .size().reindex(students, fill_value=0).astype(float))
    f["course_module_views"] = (ev[ev["event_name"] == "Course module viewed"].groupby("actor_id")
                                .size().reindex(students, fill_value=0).astype(float))

    # daily shape
    d = daily.values
    f["act_daily_mean"] = d.mean(axis=1)
    f["act_daily_std"] = d.std(axis=1)
    f["act_daily_max"] = d.max(axis=1)
    f["act_zero_day_frac"] = (d == 0).mean(axis=1)
    f["act_daily_gini"] = np.array([_gini(r) for r in d])
    f["act_daily_entropy"] = np.array([_entropy(r) for r in d])
    f["act_daily_cv"] = _safe_div(f["act_daily_std"], f["act_daily_mean"])

    # weekly shape
    w = weekly.values
    for i in range(HORIZON_WEEKS):
        f[f"act_w{i + 1}"] = w[:, i]
    t = np.arange(HORIZON_WEEKS)
    tc = t - t.mean()
    f["act_week_slope"] = (w * tc).sum(axis=1) / (tc ** 2).sum() / (w.mean(axis=1) + 1e-9)
    f["act_week_cv"] = _safe_div(w.std(axis=1), w.mean(axis=1))
    f["act_week_entropy"] = np.array([_entropy(r) for r in w])
    f["act_w_first4"] = w[:, :4].mean(axis=1)
    f["act_w_last4"] = w[:, 4:].mean(axis=1)
    f["act_w_ratio_last4_first4"] = _safe_div(f["act_w_last4"], f["act_w_first4"])
    f["act_w_max_pos"] = w.argmax(axis=1) / (HORIZON_WEEKS - 1)

    # timing
    first_day = g["day"].min().reindex(students)
    last_day = g["day"].max().reindex(students)
    f["act_first_active_day"] = first_day
    f["act_last_active_day"] = last_day
    f["act_span_days"] = last_day - first_day
    f["act_weekend_frac"] = (ev["dow"] >= 5).groupby(ev["actor_id"]).mean().reindex(students, fill_value=0)
    f["act_night_frac"] = ((ev["hour"] >= 22) | (ev["hour"] < 6)).groupby(
        ev["actor_id"]).mean().reindex(students, fill_value=0)
    f["act_evening_frac"] = ((ev["hour"] >= 18) & (ev["hour"] < 22)).groupby(
        ev["actor_id"]).mean().reindex(students, fill_value=0)
    f["act_daytime_frac"] = ((ev["hour"] >= 8) & (ev["hour"] < 18)).groupby(
        ev["actor_id"]).mean().reindex(students, fill_value=0)

    # gaps
    rows = {}
    for actor, gg in ev.groupby("actor_id", sort=False):
        tt = gg["event_time"].values.astype("datetime64[s]").astype(np.int64) / 60.0
        gaps = np.diff(tt)
        if gaps.size:
            lg = np.log1p(gaps)
            rows[actor] = (np.median(lg), lg.mean(), lg.std(),
                           (gaps.std() - gaps.mean()) / (gaps.std() + gaps.mean() + 1e-9))
        else:
            rows[actor] = (0.0, 0.0, 0.0, 0.0)
    gaps_df = pd.DataFrame(rows, index=["act_gap_median_log", "act_gap_mean_log",
                                        "act_gap_std_log", "act_burstiness"]).T
    f = f.join(gaps_df.reindex(students).fillna(0))

    # diversity
    f["act_n_contexts"] = g["event_context"].nunique().reindex(students, fill_value=0)
    f["act_n_event_names"] = g["event_name"].nunique().reindex(students, fill_value=0)
    ctx = ev.groupby(["actor_id", "event_context"]).size().groupby("actor_id")
    f["act_context_top_share"] = (ctx.max() / ctx.sum()).reindex(students, fill_value=0)
    f["act_context_entropy"] = ctx.apply(lambda s: _entropy(s.values)).reindex(students).fillna(0)

    # component mix
    b = (ev.groupby(["actor_id", "bucket"]).size().unstack(fill_value=0)
         .reindex(index=students, columns=BUCKETS, fill_value=0).astype(float))
    for c in BUCKETS:
        f[f"act_frac_{c}"] = _safe_div(b[c], b.sum(axis=1))
    grp = (ev.groupby(["actor_id", "group"]).size().unstack(fill_value=0)
           .reindex(index=students, fill_value=0).astype(float))
    for c in EVENT_GROUPS:
        f[f"act_frac_{c}"] = _safe_div(grp[c], grp.sum(axis=1))
    for c in RAW_COUNT_EVENTS:
        f[f"act_n_{c}"] = grp[c] if c in grp.columns else 0.0

    # content engagement
    f["act_n_notes_views"] = (ev[ev["is_notes"]].groupby("actor_id").size()
                              .reindex(students, fill_value=0).astype(float))
    f["act_notes_frac"] = _safe_div(f["act_n_notes_views"], f["act_n_events"])

    # homework activity
    hw_ev = ev.dropna(subset=["hw"])
    f["act_hw_contexts"] = hw_ev.groupby("actor_id")["hw"].nunique().reindex(students, fill_value=0)
    f["act_hw_events"] = hw_ev.groupby("actor_id").size().reindex(students, fill_value=0)
    f["act_hw_event_frac"] = _safe_div(f["act_hw_events"], f["act_n_events"])
    for i in range(1, 5):
        f[f"act_hw{i}_events"] = (hw_ev[hw_ev["hw"] == i].groupby("actor_id").size()
                                  .reindex(students, fill_value=0))
    f["act_eng_frac"] = (ev["event_context"].str.contains("English", case=False, na=False)
                         .groupby(ev["actor_id"]).mean().reindex(students))

    deadlines = _deadlines(raw["calendar"])
    if deadlines:
        dl_ns = np.sort(np.array([pd.Timestamp(x).value for x in deadlines.values()]))
        t_ns = ev["event_time"].dt.as_unit("ns").astype("int64").values
        pos = np.searchsorted(dl_ns, t_ns, side="left").clip(0, len(dl_ns) - 1)
        dist = (dl_ns[pos] - t_ns) / 86400e9
        prev_pos = np.searchsorted(dl_ns, t_ns, side="right") - 1
        since = np.where(prev_pos >= 0, (t_ns - dl_ns[np.clip(prev_pos, 0, None)]) / 86400e9, np.nan)
        tmp = pd.DataFrame({"actor_id": ev["actor_id"].values,
                            "n24": (dist >= 0) & (dist <= 1),
                            "n7": (dist >= 0) & (dist <= 7),
                            "post": (since >= 0) & (since <= 1),
                            "since": since})
        gg = tmp.groupby("actor_id")
        f["act_deadline24h_frac"] = gg["n24"].mean().reindex(students, fill_value=0)
        f["act_deadline7d_frac"] = gg["n7"].mean().reindex(students, fill_value=0)
        f["act_postdeadline_frac"] = gg["post"].mean().reindex(students, fill_value=0)
        f["act_since_deadline_med"] = gg["since"].median().reindex(students)

        # first event on each homework
        first = hw_ev[hw_ev["hw"].between(1, 4)].groupby(["actor_id", "hw"])["event_time"].min().reset_index()
        first["dl"] = first["hw"].map(lambda i: deadlines.get(int(i)))
        first = first.dropna(subset=["dl"]).copy()
        first["days_before"] = (first["dl"] - first["event_time"]).dt.total_seconds() / 86400
        agg = first.groupby("actor_id")["days_before"]
        f["act_hw_first_n"] = agg.size().reindex(students, fill_value=0)
        f["act_hw_first_days_med"] = agg.median().reindex(students)
        f["act_hw_first_days_mean"] = agg.mean().reindex(students)
        f["act_hw_first_days_min"] = agg.min().reindex(students)
        f["act_hw_late_frac"] = (first.assign(late=first["days_before"] < 0)
                                 .groupby("actor_id")["late"].mean().reindex(students, fill_value=0))
        f["act_hw_last24h_frac"] = (first.assign(last=first["days_before"].between(0, 1))
                                    .groupby("actor_id")["last"].mean().reindex(students, fill_value=0))

    f = f.join(_session_stats(ev, students))
    f = f.join(_in_class_counts(ev, raw["calendar"], students))
    f["act_events_per_session"] = _safe_div(f["act_n_events"], f["act_n_sessions"])
    f["act_events_per_inclass_hour"] = _safe_div(f["act_n_events"], f["act_in_class_n"] + 1.0)

    f.index.name = "actor_id"
    return f.astype(float), daily


def homework_features(raw: dict) -> pd.DataFrame:
    g = raw["grades"].copy()
    g.index = g["actor_id"].astype(str)
    students = list(g.index)
    out = pd.DataFrame(index=students)
    for i in range(1, 5):
        eng = pd.to_numeric(g.get(f"homework_{i:02d}_eng"), errors="coerce")
        est = pd.to_numeric(g.get(f"homework_{i:02d}_est"), errors="coerce")
        if eng is None and est is None:
            out[f"hw{i}"] = np.nan
        else:
            out[f"hw{i}"] = np.fmax(eng.values, est.values)

    x = out[[f"hw{i}" for i in range(1, 5)]].values
    filled = np.isfinite(x)
    count = filled.sum(axis=1)
    mean = np.where(count > 0, np.nansum(x, axis=1) / np.maximum(count, 1), np.nan)
    out["hw_mean4"] = mean
    out["hw_std4"] = np.where(
        count > 0,
        np.sqrt(np.nansum(np.where(filled, x - mean[:, None], 0.0) ** 2, axis=1) / np.maximum(count, 1)),
        np.nan,
    )
    out["hw_min4"] = np.where(count > 0, np.where(filled, x, np.inf).min(axis=1), np.nan)
    out["hw_max4"] = np.where(count > 0, np.where(filled, x, -np.inf).max(axis=1), np.nan)
    out["hw_n4"] = count.astype(float)
    out["hw_mean4_zero"] = np.nan_to_num(x, nan=0.0).mean(axis=1)
    slopes = []
    for row in x:
        idx = np.where(np.isfinite(row))[0]
        if idx.size >= 2:
            xc = idx - idx.mean()
            slopes.append(float(((row[idx] - row[idx].mean()) * xc).sum() / (xc ** 2).sum()))
        else:
            slopes.append(0.0)
    out["hw_trend4"] = slopes
    s = np.sort(x, axis=1)
    valid = count > 0
    for column, part in (("hw_best2_mean", s[:, -2:]), ("hw_worst2_mean", s[:, :2])):
        finite = np.isfinite(part)
        n = finite.sum(axis=1)
        values = np.full(len(x), np.nan)
        ok = valid & (n > 0)
        values[ok] = np.nansum(part[ok], axis=1) / n[ok]
        out[column] = values

    eng_n = pd.to_numeric(g.get("homework_01_eng"), errors="coerce").notna()
    est_n = pd.to_numeric(g.get("homework_01_est"), errors="coerce").notna()
    out["hw_track_eng"] = np.where(eng_n & ~est_n, 1.0, np.where(est_n & ~eng_n, 0.0, 0.5))
    out.index.name = "actor_id"
    return out.astype(float)


REL_COLUMNS = [
    "act_n_events", "act_n_days", "act_events_per_active_day", "act_week_slope",
    "act_week_cv", "act_daily_std", "act_daily_gini", "act_context_entropy",
    "act_in_class_frac", "act_hw_contexts", "act_hw_first_n",
    "act_hw_first_days_med", "act_gap_median_log", "act_frac_course_viewed",
    "act_frac_quiz_submitted", "act_frac_module_viewed", "act_notes_frac",
    "act_sess_dur_mean", "act_deadline24h_frac",
]
REL_COLUMNS_HW = ["hw_mean4", "hw_mean4_zero", "hw_min4", "hw_std4", "hw_trend4"]


def cohort_relative(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in columns:
        if c not in df.columns:
            continue
        x = df[c].astype(float)
        if x.notna().sum() < 3:
            continue
        mu, sd = x.mean(), x.std()
        out[f"rel_{c}_pct"] = x.rank(pct=True, method="average")
        out[f"rel_{c}_z"] = (x - mu) / sd if sd and sd > 0 else 0.0
    return out.astype(float)


def build(year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_year(year)
    act, daily = activity_features(raw)
    hwx = homework_features(raw)
    df = act.join(hwx, how="left")
    df = df.join(cohort_relative(df, REL_COLUMNS + REL_COLUMNS_HW))

    g = raw["grades"].copy()
    g.index = g["actor_id"].astype(str)
    g = g.reindex(df.index)
    meta = pd.DataFrame({
        "target": pd.to_numeric(g["course_numeric_grade"], errors="coerce"),
        "letter": g["course_letter_grade"],
        "year": year,
        "actor_id": df.index,
    }, index=df.index)
    df = pd.concat([df, meta], axis=1).reset_index(drop=True)
    return df, daily
