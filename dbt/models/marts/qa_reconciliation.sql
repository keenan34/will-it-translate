-- League K% and unintentional BB% from our pitch data vs official MLB Stats API totals.
-- Both sides use PA excluding IBB. Differences are in percentage points.
with ours as (
    select
        level,
        season,
        count(*) filter (where is_pa) as pa,
        count(*) filter (where is_k) as k,
        count(*) filter (where is_bb) as bb
    from {{ ref('stg_pitches') }}
    group by all
)

select
    o.level,
    o.season,
    o.pa as pa_ours,
    t.pa - t.ibb as pa_official,
    round(100.0 * o.k / o.pa, 2) as k_pct_ours,
    round(100.0 * t.so / (t.pa - t.ibb), 2) as k_pct_official,
    round(100.0 * o.bb / o.pa, 2) as ubb_pct_ours,
    round(100.0 * (t.bb - t.ibb) / (t.pa - t.ibb), 2) as ubb_pct_official,
    round(100.0 * o.k / o.pa - 100.0 * t.so / (t.pa - t.ibb), 2) as k_diff_pts,
    round(100.0 * o.bb / o.pa - 100.0 * (t.bb - t.ibb) / (t.pa - t.ibb), 2) as ubb_diff_pts
from ours as o
inner join {{ ref('stg_league_totals') }} as t on o.level = t.level and o.season = t.season
